"""Tables that hold means already: read with their errors and n, drawn as given, never tested."""

from __future__ import annotations

import csv
import io
import math
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from pydantic import ValidationError
from test_figure_layout import figure
from test_research_api import settings, unlock

from labviz_api.engine.fit.lines import fit_line
from labviz_api.engine.stats.summaries import convert_error
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_outputs import chart_caption
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import TableRequest, read_pasted, saved_table
from labviz_api.table_proposal import propose_table


def rows(text: str) -> list[list[str]]:
    return [line.replace("_", " ").split("|") for line in text.split()]


def read(table_type: str, text: str, replicates: str = "mean_sd", **more: Any) -> dict[str, Any]:
    request = {"tableType": table_type, "cells": rows(text), "replicates": replicates, **more}
    return read_pasted(TableRequest.model_validate(request), "p")


def data(table_type: str, text: str, replicates: str = "mean_sd", **more: Any) -> dict[str, Any]:
    found = read(table_type, text, replicates, **more)
    assert found["refusal"] is None, found["refusal"]
    plan = PreparationPlan.model_validate(found["table"]["plan"])
    raw = parse_sources("p", [(found["table"]["name"], found["table"]["text"].encode())])
    return prepare(raw, plan)


def chart(prepared: dict[str, Any], kind: str, **options: Any) -> dict[str, Any]:
    spec = ScientificChartSpec.model_validate({"kind": kind, "title": "", **options})
    return compute_chart(prepared, new_chart_spec(prepared, spec))


def refused(code: str, act: Any) -> None:
    with pytest.raises(PreparationError) as raised:
        act()
    assert raised.value.code == code


CURVE = "Dose|WT|SD|n|KO|SD|n 1|10|1|4|12|2|3 2|20|2|4|25|3|3 4|40|4|5|51||3"
BARS = "Group|Mean|SEM|n Control|10|1|4 Drug|20|2|9"


def test_a_curve_of_means_has_the_bars_of_its_table() -> None:
    result = chart(data("xy", CURVE), "xy")
    assert result["spec"]["summary"] == "mean_sd"
    wt, ko = result["groups"]
    assert [(c["x"], c["summary"], c["error"], c["summaryN"]) for c in wt["xySummaries"]] == [
        (1, 10, 1, 4),
        (2, 20, 2, 4),
        (4, 40, 4, 5),
    ]
    # A mean whose error is left blank has no bar, and keeps its place in the line.
    assert "error" not in ko["xySummaries"][2]
    plan = build_research_plan(result)
    marks = {mark["id"]: mark for mark in plan["panels"][0]["marks"]}
    assert marks["xy-mean:1"]["y"] == [12, 25, 51]
    assert marks["xy-error:1"]["x"] == [1, 2]
    assert not any(mark["kind"] == "points" for mark in plan["panels"][0]["marks"])
    assert "n = 3–5 for each mean" in plan["disclosures"]


def test_means_are_no_problem_of_the_data() -> None:
    found = read("xy", CURVE)
    plan = PreparationPlan.model_validate(found["table"]["plan"])
    raw = parse_sources("p", [(found["table"]["name"], found["table"]["text"].encode())])
    # The page asks for units of every table it saves.
    summary = prepare(raw, plan.model_copy(update={"analysis_unit": "experimental_unit"}))[
        "summary"
    ]
    assert summary["withheldReasons"] == [] and summary["mean"] is None


def test_the_headers_keep_the_words_of_the_table_and_read_the_same_again() -> None:
    header = read("xy", CURVE)["cells"][0]
    assert header == ["Dose", "WT", "WT (SD)", "WT (n)", "KO", "KO (SD)", "KO (n)"]
    again = read("xy", " ".join(["|".join(header).replace(" ", "_"), *CURVE.split()[1:]]))
    assert again["cells"][0] == header
    blank = read("xy", "Dose|WT|||KO|| 1|1|1|3|2|1|3")["cells"][0]
    # Nobody said which error it is, and the table is read alike with another one chosen.
    assert blank == [name.replace("SD", "error") for name in header]
    text = " ".join(["|".join(blank).replace(" ", "_"), "1|1|1|3|2|1|3"])
    assert read("xy", text, "mean_sem")["cells"][0] == blank
    other = read("xy", "Dose|WT|SEM|n 1|10|1|9")["refusal"]
    assert (other["code"], other["params"]) == ("table-given-kind", {"column": "SEM"})
    named = read("xy", "Dose|WT_mean|WT_SD|KO_mean|KO_SD 1|1|1|3|2")
    assert named["cells"][0] == ["Dose", "WT mean", "WT SD", "KO mean", "KO SD"]
    step = named["table"]["plan"]["steps"][0]
    assert [block["label"] for block in step["blocks"]] == ["WT", "KO"]


@pytest.mark.parametrize(
    ("kind", "error"),
    # Standard errors by hand: 1 of 4 values, 2 of 9 values; t(0.975) of 3 and 8 df from R's qt.
    [
        ("mean_sem", [1, 2]),
        ("mean_sd", [2, 6]),
        ("mean_ci95", [3.182446305283708, 2 * 2.306004135204166]),
    ],
)
def test_another_error_follows_from_the_given_one_and_n(kind: str, error: list[float]) -> None:
    result = chart(data("grouped", BARS, "mean_sem"), "factor_bar", summary=kind)
    cells = {cell["label"]: cell for cell in result["groups"][0]["cells"]}
    assert [cells[name]["error"] for name in ("Control", "Drug")] == pytest.approx(error, rel=1e-9)
    for given in ("mean_sd", "mean_sem", "mean_ci95"):
        there = convert_error(1.7, given, kind, 6)
        assert convert_error(there, kind, given, 6) == pytest.approx(1.7, rel=1e-12)


def test_the_words_under_the_chart_say_where_the_errors_come_from() -> None:
    prepared = data("grouped", BARS, "mean_sem")
    given = build_research_plan(chart(prepared, "factor_bar"))
    assert "Mean ± SEM; means and errors as given in the data" in given["disclosures"]
    result = chart(prepared, "factor_bar", summary="mean_sd", locale="zh")
    assert any(
        "由数据给出的均值、标准误和 n 算出" in line
        for line in build_research_plan(result)["disclosures"]
    )
    saved = {"kind": "factor_bar", "title": "", "unit": "unspecified", "scientific": result}
    caption = chart_caption(saved, "en")
    assert "n = 4–9 for each mean" in caption and "readings" not in caption
    assert "calculated from the given mean, SEM and n" in caption


def test_without_n_none_is_told_and_no_other_error_is_drawn() -> None:
    prepared = data("grouped", "Group|Mean|SD Control|10|1 Drug|20|2")
    result = chart(prepared, "factor_bar")
    assert {cell["summaryN"] for cell in result["groups"][0]["cells"]} == {None}
    plan = build_research_plan(result)
    assert not any("n =" in line or "reading" in line for line in plan["disclosures"])
    assert "n =" not in str([tick["label"] for tick in plan["panels"][0]["axes"]["x"]["ticks"]])
    refused("given-n-missing", lambda: chart(prepared, "factor_bar", summary="mean_sem"))
    # Without any error the mean alone needs no n.
    assert chart(prepared, "factor_bar", summary="mean")["groups"][0]["cells"][0]["summary"] == 10


def test_one_row_of_means_is_a_chart_of_bars() -> None:
    result = chart(data("column", "WT|SD|n|KO|SD|n 10|1|3|14|2|5"), "bar_points")
    assert [(g["summary"], g["error"], g["summaryN"]) for g in result["groups"]] == [
        (10, 1, 3),
        (14, 2, 5),
    ]
    labels = [
        tick["label"] for tick in build_research_plan(result)["panels"][0]["axes"]["x"]["ticks"]
    ]
    assert labels == ["WT\nn = 3", "KO\nn = 5"]


def test_means_are_no_values_for_a_test_or_a_distribution() -> None:
    prepared = data("column", "WT|SD|n|KO|SD|n 10|1|3|14|2|5")
    test = {"method": "welch_t", "groups": ["WT", "KO"], "unit": "observation"}
    refused("given-mean-test", lambda: chart(prepared, "bar_points", test=test))
    for kind in ("violin", "box_points", "frequency"):
        refused("given-mean-kind", lambda kind=kind: chart(prepared, kind))
    refused("given-mean-median", lambda: chart(prepared, "bar_points", summary="median"))
    twice = data("column", "WT|SD|KO|SD 10|1|14|2 11|1|15|2")
    refused("given-mean-several", lambda: chart(twice, "bar_points"))


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Dose|WT|SD|n 1|10|-1|3 2|11|1|3", "given-error-negative"),
        ("Dose|WT|SD|n 1|10|1|2.5 2|11|1|3", "given-n-value"),
        ("Dose|WT|SD|n 1|10|1|0 2|11|1|3", "given-n-value"),
        ("Dose|WT|SD|n 1||1|3 2|11|1|3", "table-given-mean"),
    ],
)
def test_a_value_that_is_no_error_or_no_n_is_named(text: str, code: str) -> None:
    refused(code, lambda: data("xy", text))


@pytest.mark.parametrize(
    "header", ["Dose|WT|n|SD", "Dose|WT|SD|SD", "Dose|WT|SD|n|n", "Dose|WT|KO"]
)
def test_columns_in_another_order_are_refused(header: str) -> None:
    line = "|".join("1" * (header.count("|") + 1))
    found = read("xy", f"{header} {line}")
    if found["refusal"] is None:
        refused("table-given-columns", lambda: data("xy", f"{header} {line}"))
    else:
        assert found["refusal"]["code"] == "table-given-columns"


def test_a_control_scales_the_errors_with_the_means() -> None:
    prepared = data("grouped", "Group|Control|SD|Drug|SD a|10|1|30|6 b|10|2|20|4")
    normalise = {"control": "Control", "scale": "percent"}
    result = chart(prepared, "factor_bar", normalise=normalise)
    drug = result["groups"][1]["cells"]
    assert [(cell["summary"], cell["error"]) for cell in drug] == [(300, 60), (200, 40)]


def test_a_mean_is_left_out_with_its_error() -> None:
    out = [{"row": 2, "column": 1, "reason": "spilt"}, {"row": 3, "column": 2, "reason": "?"}]
    found = read("xy", CURVE, excluded=out)
    assert len(found["table"]["plan"]["exclusions"]) == 1
    assert found["exclusionNotice"]["cells"] == [[3, 2]]
    result = chart(data("xy", CURVE, excluded=out), "xy")
    assert [cell["x"] for cell in result["groups"][0]["xySummaries"]] == [1, 4]


def test_a_curve_is_fitted_through_the_means() -> None:
    result = chart(data("xy", CURVE), "xy", fit={"model": "linear"})
    slope = result["fits"]["curves"][0]["parameters"][0]
    assert slope["estimate"] == pytest.approx(10) and math.isfinite(slope["se"])


DOSES = "Dose|WT|SD|n 1|2.0|0.2|4 2|3.9|0.6|9 4|8.3|0.5|4 8|15.6|1.6|16"


def test_a_fit_weighs_each_mean_by_its_standard_error() -> None:
    fit = {"model": "linear", "weights": "error", "band": "mean"}
    fits = chart(data("xy", DOSES), "xy", fit=fit)["fits"]
    x, y = [1.0, 2, 4, 8], [2.0, 3.9, 8.3, 15.6]
    errors = [0.2 / 2, 0.6 / 3, 0.5 / 2, 1.6 / 4]
    expected = fit_line("linear", x, y, 0.95, "mean", errors)
    assert (fits["weights"], fits["weightedBy"]) == ("error", "mean_sem")
    assert fits["curves"][0]["parameters"] == expected.parameters
    assert fits["curves"][0]["rss"] == pytest.approx(expected.rss)
    # Without n the errors weigh as they are given.
    plain = " ".join(line.rpartition("|")[0] for line in DOSES.split())
    fits = chart(data("xy", plain), "xy", fit=fit)["fits"]
    expected = fit_line("linear", x, y, 0.95, "mean", [0.2, 0.6, 0.5, 1.6])
    assert fits["weightedBy"] == "mean_sd"
    assert fits["curves"][0]["parameters"] == expected.parameters


@pytest.mark.parametrize(
    ("locale", "text"),
    [("en", "weighted by 1/error² (SEM)"), ("zh", "按 1/误差² 加权，误差为标准误")],
)
def test_the_weights_are_told_under_the_chart_and_in_the_caption(locale: str, text: str) -> None:
    result = chart(
        data("xy", DOSES), "xy", fit={"model": "linear", "weights": "error"}, locale=locale
    )
    told = build_research_plan(result)["disclosures"]
    assert sum(text in line for line in told) == 1
    saved = {"kind": "xy", "title": "", "unit": "unspecified", "scientific": result}
    assert text in chart_caption(saved, locale)
    assert "weightedBy" not in chart(data("xy", DOSES), "xy", fit={"model": "linear"})["fits"]


@pytest.mark.parametrize("error", ["", "0"])
def test_weights_need_an_error_of_every_mean(error: str) -> None:
    given = data("xy", DOSES.replace("0.6", error))
    fit = {"model": "linear", "weights": "error"}
    refused("fit-weight-error", lambda: chart(given, "xy", fit=fit))
    assert chart(given, "xy", fit={"model": "linear"})["fits"]["curves"][0]["n"] == 4


def test_single_values_have_no_weights() -> None:
    given = data("xy", "Dose|WT 1|2 2|4 3|7", "experimental_units")
    fit = {"model": "linear", "weights": "error"}
    refused("fit-weights-none", lambda: chart(given, "xy", fit=fit))


@pytest.mark.parametrize(
    "fit", [{"model": "one_phase_decay"}, {"model": "linear", "band": "prediction"}]
)
def test_weights_belong_to_a_line_without_a_band_for_new_values(fit: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScientificChartSpec.model_validate({"kind": "xy", "fit": {**fit, "weights": "error"}})


def test_the_table_comes_back_as_it_was_typed() -> None:
    found = read("xy", CURVE)
    raw = parse_sources("p", [(found["table"]["name"], found["table"]["text"].encode())])
    again = saved_table(raw, found["table"]["plan"])
    assert again is not None
    assert again["replicates"] == "mean_sd" and again["cells"] == found["cells"]


@pytest.mark.parametrize(
    ("text", "proposal"),
    [
        (CURVE, ("xy", "xy", "mean_sd")),
        (BARS, ("grouped", "factor_bar", "mean_sem")),
        ("WT|SD|n|KO|SD|n 10|1|3|14|2|5", ("column", "bar_points", "mean_sd")),
        ("时间|对照|标准误|例数 1|10|1|4 2|12|1|4", ("xy", "xy", "mean_sem")),
        ("Time|WT_mean|WT_95%_CI|KO_mean|KO_95%_CI 0|1|1|2|1 1|3|1|4|1", ("xy", "xy", "mean_ci95")),
        # Two kinds of error say nothing of all of them.
        ("Dose|WT|SD|KO|SEM 1|1|1|2|1 2|3|1|4|1", ("xy", "xy", None)),
        # A gene and a patient by such a name are no error.
        ("Time|SD|WT 0|1|1 1|3|1 2|3|1", ("xy", "xy", None)),
        # Nor is a series beside others that have none, or a standard.
        ("Time|Blank|Std|Sample 0|0.05|1.2|0.4 1|0.06|1.3|0.5", ("xy", "xy", None)),
        ("Time|Control|CI|Drug 0|1|1.2|2 1|1.1|1.3|3", ("xy", "xy", None)),
        ("Time|Blank|Std 0|0.05|1.2 1|0.06|1.3", ("xy", "xy", None)),
        ("Group|Mean|Std_Dev|Count A|10|1|3 B|20|2|4", ("grouped", "factor_bar", "mean_sd")),
    ],
)
def test_headers_that_say_so_propose_a_table_of_means(text: str, proposal: tuple[Any, ...]) -> None:
    assert propose_table(rows(text)) == proposal


def test_other_data_carry_nothing_of_it() -> None:
    prepared = data("xy", "Dose|WT|WT 1|10|11 2|20|22", "experimental_units")
    assert not {"error", "errorKind", "n"} & prepared["observations"][0].keys()
    assert not {"error", "errorKind", "n"} & prepared["plan"]["mapping"].keys()


def test_a_mean_of_one_value_has_no_other_error() -> None:
    prepared = data("grouped", "Group|Mean|SD|n Control|10|1|4 Drug|20|2|1")
    cells = chart(prepared, "factor_bar", summary="mean_sem")["groups"][0]["cells"]
    assert [cell.get("error") for cell in cells] == [0.5, None]
    assert [cell["error"] for cell in chart(prepared, "factor_bar")["groups"][0]["cells"]] == [1, 2]


@pytest.mark.parametrize("n", ["99999999999999999999", "1e300", "0", "2.5"])
def test_an_n_nobody_counted_is_named_by_its_column(n: str) -> None:
    with pytest.raises(PreparationError) as raised:
        data("grouped", f"Group|Mean|SD|n Control|10|1|{n}")
    assert raised.value.code == "given-n-value"
    assert raised.value.params["field"] == "Mean (n)"


def test_what_the_figure_says_of_means() -> None:
    prepared = data("grouped", "Group|A|SD|n|B|SD|n x|10|1|3|20|2| y|11|1|3|21|2|4")

    def said(kind: str, **options: Any) -> str:
        return "\n".join(build_research_plan(chart(prepared, kind, **options))["disclosures"])

    # Only some of them say of how many values they are.
    assert "Each cell is a mean given in the data" in said("heat_grid")
    assert "one value" not in said("heat_grid") and "n =" not in said("heat_grid")
    assert "Means as given in the data" in said("factor_strip", summary="none")
    scaled = said("factor_bar", normalise={"control": "A", "scale": "percent"})
    assert "scaled to the control, whose own error is not included" in scaled
    bare = data("grouped", "Group|A|SD|B|SD x|10||20|")
    lines = build_research_plan(chart(bare, "factor_bar"))["disclosures"]
    assert "Mean; means as given in the data" in lines


def test_means_called_repeats_of_a_sample_are_not_averaged() -> None:
    table = "g,s,r,x,v,e\n" + "\n".join(
        f"A,s{x},{r},{x},{x + r / 10},0.1" for x in (1, 2, 3, 4) for r in (1, 2)
    )
    mapping = {"value": "v", "group": "g", "x": "x", "sample": "s", "experimentalUnit": "s"}
    mapping |= {"technicalRepeat": "r", "error": "e", "errorKind": "mean_sd"}
    plan = PreparationPlan.model_validate({"mapping": mapping})
    prepared = prepare(parse_sources("p", [("t.csv", table.encode())]), plan)
    for weights in ({}, {"weights": "error"}):
        fit = {"model": "linear", **weights}
        refused(
            "given-mean-several", lambda fit=fit: chart(prepared, "xy", summary="none", fit=fit)
        )


def test_a_line_that_misses_its_points_has_no_r_squared_of_one() -> None:
    near = data("xy", "Dose|WT|SD 1|10|1 2|20|1 3|30|1 4|40.01|1")
    fit = {"model": "linear", "equation": True}
    (panel,) = build_research_plan(chart(near, "xy", fit=fit))["panels"]
    assert "R² > 0.9999" in str(panel["legend"])


def test_a_table_of_means_goes_through_the_program(tmp_path: Path) -> None:
    """Saved, drawn, checked and frozen, once without n and once with it."""
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        for text, counted in (
            ("Group|Mean|SD Control|10|1 Drug|20|2", ["", ""]),
            (BARS.replace("SEM", "SD"), ["4", "9"]),
        ):
            body = {
                "locale": "en",
                "title": "Means",
                "table": {"tableType": "grouped", "cells": rows(text), "replicates": "mean_sd"},
            }
            made = client.post("/api/v1/projects/table", json=body)
            assert made.status_code == 201, made.text
            base = f"/api/v1/projects/{made.json()['projectId']}/research"
            revision = client.get(base).json()["revisionId"]
            saved = client.post(
                f"{base}/charts", json={"revisionId": revision, "spec": {"kind": "factor_bar"}}
            )
            assert saved.is_success, saved.text
            report = client.get(f"{base}/charts/{saved.json()['id']}/preflight")
            assert report.status_code == 200, report.text
            assert "bar-small-n-no-points" not in {f["code"] for f in report.json()["findings"]}
            board = client.post(f"{base}/figure-boards", json=figure([saved.json()["id"]], "A"))
            assert board.is_success, board.text
            checked = client.get(f"{base}/figure-boards/{board.json()['id']}/preflight")
            assert checked.status_code == 200, checked.text
            drafted = client.post(
                f"{base}/outputs/preview?dpi=300", json={"boardId": board.json()["id"]}
            ).json()
            answer = {"token": drafted["token"], "notes": drafted["notes"]}
            kept = client.post(f"{base}/outputs", json=answer | {"reviewedIncludedData": True})
            assert kept.is_success, kept.text
            package = client.get(f"{base}/outputs/{kept.json()['id']}/download")
            with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
                source = archive.read("panels/A-source.csv").decode("utf-8-sig")
                book = load_workbook(io.BytesIO(archive.read("Source Data.xlsx")), read_only=True)
                assert next(iter(book["A"].values))[0] == "Source means"
            lines = list(csv.DictReader(io.StringIO(source)))
            assert [(row["error"], row["errorKind"]) for row in lines] == [
                ("1.0", "mean_sd"),
                ("2.0", "mean_sd"),
            ]
            assert [row["n"] for row in lines] == counted
