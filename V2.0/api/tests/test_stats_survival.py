"""Survival table entry and results against R's survfit and survdiff."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scipy.stats import CensoredData, logrank
from test_research_api import project, settings, unlock

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.survival import MAX_LOG_RANK_GROUPS
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, plan_hash
from labviz_api.research_contract import ResearchContractV1
from labviz_api.research_survival_chart import SurvivalChartRequest, median_notes, survival_chart
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.research_tests import TestSpec as ChartTestSpec
from labviz_api.research_tests import check_kind
from labviz_api.table_charts import survival_method
from scripts.export_capabilities import capabilities

KEY = Path(__file__).parent / "fixtures/answer_keys/survival.json"
CASES = json.loads(KEY.read_text(encoding="utf-8"))["cases"]
GRAPH = Path(__file__).resolve().parents[2] / "contracts/fixtures/v23/research.valid.json"
R16 = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25/R16_survival.csv"
HEADER = ["time", "event", "group"]
# Python canonicalizes computed statistics to ten significant digits. Times and counts are exact.
REL_TOLERANCE = 1e-9
ABS_TOLERANCE = 1e-12


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_survival_matches_r(case: dict[str, Any]) -> None:
    rows = tuple((time, event, group) for time, event, group in case["rows"])
    inputs = Inputs([], survival=rows, confidence=case["confidence"])
    km = METHODS["kaplan_meier"].compute(inputs)
    assert km["confidence"] == case["confidence"]
    assert_r_curves(km["curves"], case["curves"])
    assert_r_log_rank(METHODS["log_rank"].compute(inputs), case)


def assert_r_curves(curves: list[dict[str, Any]], reference_curves: list[dict[str, Any]]) -> None:
    for curve, expected in zip(curves, reference_curves, strict=True):
        for key in ("group", "time", "atRisk", "events", "censored", "median", "censorTimes"):
            assert curve[key] == expected[key]
        for key in ("survival", "lower", "upper"):
            for value, reference in zip(curve[key], expected[key], strict=True):
                if reference is None:
                    assert value is None
                else:
                    assert value == pytest.approx(reference, rel=REL_TOLERANCE, abs=ABS_TOLERANCE)


def assert_r_log_rank(log_rank: dict[str, Any], case: dict[str, Any]) -> None:
    assert log_rank["statistic"]["name"] == "X-squared"
    assert log_rank["statistic"]["value"] == pytest.approx(
        case["statistic"], rel=REL_TOLERANCE, abs=ABS_TOLERANCE
    )
    assert log_rank["df"] == case["df"]
    assert log_rank["p"] == pytest.approx(case["p"], rel=REL_TOLERANCE, abs=ABS_TOLERANCE)


def r16_cells() -> list[list[str]]:
    with R16.open(encoding="utf-8", newline="") as source:
        return [
            HEADER,
            *([row["time_days"], row["event"], row["arm"]] for row in csv.DictReader(source)),
        ]


def test_r16_preview_and_exports_share_the_r_verified_plan(tmp_path: Path) -> None:
    (reference,) = json.loads(KEY.with_name("survival_r16.json").read_text(encoding="utf-8"))[
        "cases"
    ]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/table/chart"
        cells = r16_cells()
        body = {"tableType": "survival", "cells": cells, "confidence": reference["confidence"]}
        preview = client.post(url, json=body)
        assert preview.status_code == 200, preview.text
        chart = preview.json()
        plan = chart["plan"]
        assert RenderPlan.model_validate_json(json.dumps(plan)).plan_hash == plan_hash(plan)
        assert plan["source"]["kind"] == "survival"
        assert chart["analysis"]["method"] == "kaplan_meier"
        assert chart["logRank"]["method"] == "log_rank"
        assert_r_curves(chart["analysis"]["curves"], reference["curves"])
        assert_r_log_rank(chart["logRank"], reference)

        (panel,) = plan["panels"]
        ticks = panel["axes"]["x"]["ticks"]
        risk = panel["riskTable"]
        bands, lines, censors = (
            [mark for mark in panel["marks"] if mark["kind"] == kind]
            for kind in ("band", "polyline", "points")
        )
        assert [mark["kind"] for mark in panel["marks"]] == ["band"] * 3 + ["polyline"] * 3 + [
            "points"
        ] * 3
        for curve, band, line, censor, row in zip(
            reference["curves"], bands, lines, censors, risk["rows"], strict=True
        ):
            group = curve["group"]
            assert band["group"] == line["group"] == censor["group"] == row["group"] == group
            assert band["color"] == line["color"] == censor["color"] == row["color"]
            assert line["x"] == [0, *(time for time in curve["time"] for _ in range(2))]
            assert line["y"][1::2] == line["y"][::2][:-1]
            assert line["y"][2::2] == pytest.approx(curve["survival"], rel=REL_TOLERANCE)
            assert band["x"] == line["x"][: len(band["x"])]
            for bound in ("lower", "upper"):
                finite = [value for value in curve[bound] if value is not None]
                assert band[bound][2::2] == pytest.approx(finite, rel=REL_TOLERANCE)
            assert censor["marker"] == "|"
            assert censor["x"] == sorted(set(curve["censorTimes"]))
            assert censor["y"] == pytest.approx(
                [curve["survival"][curve["time"].index(time)] for time in censor["x"]],
                rel=REL_TOLERANCE,
            )
            assert row["counts"] == [
                sum(arm == group and float(time) >= tick["value"] for time, _, arm in cells[1:])
                for tick in ticks
            ]

        for format, media, signature in (
            ("png", "image/png", b"\x89PNG\r\n\x1a\n"),
            ("svg", "image/svg+xml", b"<?xml"),
            ("pdf", "application/pdf", b"%PDF"),
        ):
            export = client.post(url, params={"format": format}, json=body)
            assert export.status_code == 200, export.text
            assert export.headers["content-type"] == media
            assert (
                export.headers["content-disposition"]
                == f'attachment; filename="survival-chart.{format}"'
            )
            assert export.headers["X-LabViz-Plan-Hash"] == plan["planHash"]
            assert export.content.startswith(signature)
            if format == "svg":
                document = ElementTree.fromstring(export.content)
                table = document.find(".//*[@id='survival-risk-table']")
                assert table is not None
                assert [text.text for text in table.findall(".//{*}text")] == [
                    risk["title"],
                    *(
                        value
                        for row in risk["rows"]
                        for value in [row["group"], *map(str, row["counts"])]
                    ),
                ]


def test_survival_plan_band_toggle_and_undefined_log_rank() -> None:
    request = SurvivalChartRequest(
        table_type="survival", cells=[HEADER, ["0", "1", "A"], ["0", "1", "B"]]
    )
    preview = survival_chart(request)
    plan = preview["plan"]
    assert preview["logRank"] is None
    assert preview["logRankRefusal"]["code"] == "survival-no-overlap"
    assert plan["panels"][0]["axes"]["x"]["domain"][1] > 0
    assert any(mark["kind"] == "band" for mark in plan["panels"][0]["marks"])
    without_band = survival_chart(request.model_copy(update={"confidence_band": False}))["plan"]
    assert without_band["source"] == plan["source"]
    assert without_band["planHash"] != plan["planHash"]
    assert all(mark["kind"] != "band" for mark in without_band["panels"][0]["marks"])
    assert without_band["panels"][0]["riskTable"] == plan["panels"][0]["riskTable"]


def test_survival_grid_route_preserves_zero_time_and_censoring(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/table"
        cells = [
            [" Group ", "Time", "EVENT", ""],
            [" A ", "0", "1"],
            ["A", "2.5", "0"],
            ["", "", ""],
        ]
        response = client.post(url, json={"tableType": "survival", "cells": cells})
        assert response.status_code == 200, response.text
        preview = response.json()
        source = preview.pop("source")
        assert preview == {
            "cells": [["group", "time", "event"], *cells[1:3]],
            "table": {"rows": [[0.0, 1, "A"], [2.5, 0, "A"]]},
            "refusal": None,
        }
        assert source["plan"]["steps"][0]["headers"] == preview["cells"][0]
        (curve,) = METHODS["kaplan_meier"].compute(
            Inputs([], survival=tuple(tuple(row) for row in preview["table"]["rows"]))
        )["curves"]
        assert curve["atRisk"] == [2, 1]
        assert curve["censorTimes"] == [2.5]


@pytest.mark.parametrize(
    ("row", "code", "params"),
    [
        (["-1", "1", "B"], "survival-time", {"row": 3}),
        (["Infinity", "1", "B"], "survival-time", {"row": 3}),
        (["1", "2", "B"], "survival-event", {"row": 3}),
        (["1", "1.0000000000000001", "B"], "survival-event", {"row": 3}),
        (["1", "1", " "], "survival-empty-group", {"row": 3}),
        (["1_5", "1", "B"], "survival-time", {"row": 3}),
        (["1", "0_1", "B"], "survival-event", {"row": 3}),
    ],
)
def test_grid_refusals(row: list[str], code: str, params: dict[str, str | int]) -> None:
    cells = [HEADER, ["1", "1", "A"], row]
    preview = read_pasted(TableRequest(table_type="survival", cells=cells))
    assert preview["table"] is None
    assert preview["cells"] == cells
    assert preview["refusal"]["code"] == code
    assert preview["refusal"]["params"] == params


def test_survival_grid_requires_named_columns_and_data() -> None:
    for cells, code in [([HEADER], "empty-input"), ([["time", "event"]], "survival-columns")]:
        preview = read_pasted(TableRequest(table_type="survival", cells=cells))
        assert preview["refusal"]["code"] == code


def test_survival_group_without_events_stays_at_one_and_contributes_to_log_rank() -> None:
    cells = [
        HEADER,
        ["2", "0", "A"],
        ["4", "0", "A"],
        ["6", "0", "A"],
        ["1", "1", "B"],
        ["3", "1", "B"],
        ["5", "0", "B"],
    ]
    preview = read_pasted(TableRequest(table_type="survival", cells=cells))
    assert preview["refusal"] is None
    chart_result = survival_chart(SurvivalChartRequest(table_type="survival", cells=cells))
    curves = METHODS["kaplan_meier"].compute(Inputs([], survival=preview["table"]["rows"]))[
        "curves"
    ]
    censored = curves[0]
    assert censored["survival"] == censored["lower"] == censored["upper"] == [1.0] * 3
    assert censored["atRisk"] == [3, 2, 1] and censored["censorTimes"] == [2.0, 4.0, 6.0]
    assert censored["median"] == {"value": None, "lower": None, "upper": None}
    expected = logrank(CensoredData(right=[2, 4, 6]), CensoredData([1, 3], right=[5]))
    assert chart_result["logRank"]["p"] == pytest.approx(expected.pvalue, rel=1e-9)
    assert chart_result["logRank"]["statistic"]["value"] == pytest.approx(expected.statistic**2)


def test_a_median_in_a_stretch_at_half_names_its_rule() -> None:
    # Four subjects each: A is at 50 % from day 2 to day 6, B passes 50 % at day 3, and C stays at
    # 50 % until the last follow-up.
    ends = {
        "A": ((1, 1), (2, 1), (6, 1), (7, 1)),
        "B": ((1, 1), (3, 1), (3, 1), (8, 1)),
        "C": ((1, 1), (2, 1), (5, 0), (9, 0)),
    }
    cells = [HEADER, *([str(t), str(e), g] for g, rows in ends.items() for t, e in rows)]
    texts = {
        "en": "Survival in A is exactly 50% from 2 to 6; its median is the middle of that stretch.",
        "zh": "A 的生存率在 2 至 6 之间恰为 50%，中位生存时间取这一段的中点。",
    }
    for locale, text in texts.items():
        request = SurvivalChartRequest.model_validate(
            {"tableType": "survival", "cells": cells, "locale": locale}
        )
        chart = survival_chart(request.new())
        curves = chart["analysis"]["curves"]
        assert [curve["median"]["value"] for curve in curves] == [4.0, 3.0, 5.5]
        assert [curve.get("medianStretch") for curve in curves] == [[2.0, 6.0], None, [2.0, 9.0]]
        notes = chart["plan"]["disclosures"]
        assert text in notes and sum("50%" in note for note in notes) == 2
        assert text in survival_method({**chart, "request": request.model_dump()}, locale)
        # A chart of an earlier version has no such field, and reads as before.
        for curve in curves:
            curve.pop("medianStretch", None)
        assert "50%" not in survival_method({**chart, "request": request.model_dump()}, locale)


def test_the_ends_of_a_stretch_at_half_can_be_told_apart() -> None:
    curve = {"group": "A", "medianStretch": [10001.0, 10003.5]}
    assert "from 10001 to 10003.5;" in median_notes({"curves": [curve]})[0].en


def test_survival_refuses_when_every_group_has_no_events() -> None:
    cells = [HEADER, ["1", "0", "A"], ["2", "0", "B"]]
    result = read_pasted(TableRequest(table_type="survival", cells=cells))
    assert result["refusal"] == {
        "code": "survival-no-events",
        "params": {},
        "message": "At least one group must have an observed event.",
    }


@pytest.mark.parametrize("groups", [2, 3])
def test_log_rank_refuses_zero_variance(groups: int) -> None:
    rows = tuple((1.0, 1, str(group)) for group in range(groups))
    with pytest.raises(PreparationError) as refusal:
        METHODS["log_rank"].compute(Inputs([], survival=rows))
    assert refusal.value.code == "survival-no-overlap"


def test_log_rank_requires_a_group_comparison() -> None:
    for groups, code in [
        (1, "stats-choose-groups"),
        (MAX_LOG_RANK_GROUPS + 1, "survival-too-many-groups"),
    ]:
        rows = tuple((float(group), 1, str(group)) for group in range(groups))
        with pytest.raises(PreparationError) as refusal:
            METHODS["log_rank"].compute(Inputs([], survival=rows))
        assert refusal.value.code == code


@pytest.mark.parametrize("method", ["kaplan_meier", "log_rank"])
def test_survival_methods_publish_censoring_support_and_require_survival_data(method: str) -> None:
    entry = METHODS[method]
    published = capabilities()["methods"][method]
    assert entry.family == published["family"] == "survival"
    assert entry.version == published["version"] == "1"
    assert entry.supports_right_censoring and published["supportsRightCensoring"] is True
    with pytest.raises(PreparationError) as refusal:
        check_kind(ChartTestSpec(method=method), "grouped_strip")
    assert refusal.value.code == "survival-table"


@pytest.mark.parametrize(
    ("method", "state", "allowed"),
    [
        ("kaplan_meier", "right_censored", True),
        ("log_rank", "right_censored", True),
        ("welch_t", "right_censored", False),
        ("unregistered_method", "right_censored", False),
        ("kaplan_meier", "missing", False),
        ("log_rank", "below_detection", False),
    ],
)
def test_analysis_only_allows_right_censoring_if_declared(
    method: str, state: str, allowed: bool
) -> None:
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    analysis = graph["analyses"][0]
    analysis["method"] = method
    observation = next(
        item for item in graph["observations"] if item["id"] == analysis["inputObservationIds"][0]
    )
    observation["state"] = state
    if state == "missing":
        observation["value"] = None
    if state == "below_detection":
        observation["limit"] = 1.0
    if allowed:
        assert ResearchContractV1.model_validate(graph).analyses[0].method == method
    else:
        with pytest.raises(ValidationError, match="unsupported_measurement_state"):
            ResearchContractV1.model_validate(graph)
