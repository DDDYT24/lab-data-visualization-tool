"""The chart of peaks: what it draws, states and refuses, and where its result goes on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_figure_layout import figure
from test_peaks import spectrum
from test_reproduction_bundle import same, saved_bundle
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_template_difference import Lab, checked, lab, rows_of

from labviz_api.engine.layers.peaks import labels, method, place_label, stated
from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.plan_notes import marked_plan
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_render import render_board
from labviz_api.research_outputs import chart_caption
from labviz_api.result_difference import difference, result_facts

__all__ = ["lab"]

FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v28-peaks-plan.json"
X = np.linspace(0, 40, 81)
ROWS = [(50.0, 12.0, 4.0, 0.0), (80.0, 26.0, 5.0, 0.0)]


def table(noise: float = 0.8, group: str = "", rows: Any = ROWS, seed: int = 1) -> str:
    y = spectrum(X, rows, noise, seed) + 10 + 0.2 * X
    lines = [f"{a:g},{b:.2f}{group}" for a, b in zip(X, y, strict=True)]
    return "\n".join(["shift,v" + (",g" if group else ""), *lines])


GAUSSIAN = {"shape": "gaussian", "baseline": "line"}


def chart(body: str | None = None, mapping: Any = None, **options: Any) -> dict[str, Any]:
    prepared = prepared_csv(body or table(), x="shift", **(mapping or {}))
    spec = {"kind": "peaks", "peakFit": GAUSSIAN, **options}
    return compute_chart(prepared, new_chart_spec(prepared, ScientificChartSpec(**spec)))


def close(ours: Any, theirs: Any) -> bool:
    """Equal but for the last digits of numbers that a fit ended at on another processor."""
    if isinstance(theirs, dict):
        return ours.keys() == theirs.keys() and all(
            name in {"planHash", "resultSha256"} or close(ours[name], value)
            for name, value in theirs.items()
        )
    if isinstance(theirs, list):
        return len(ours) == len(theirs) and all(map(close, ours, theirs))
    if isinstance(theirs, float):
        return bool(ours == pytest.approx(theirs, rel=1e-6, abs=1e-6))
    return bool(ours == theirs)


def test_the_plan_is_the_one_that_the_preview_is_tested_with() -> None:
    plan = marked_plan(chart())
    assert RenderPlan.model_validate_json(json.dumps(plan)).plan_hash == plan["planHash"]
    assert close(plan, json.loads(FIXTURE.read_text("utf-8")))


def test_the_plan_draws_what_the_result_states() -> None:
    result = chart()
    fitted = result["peakFit"]
    (panel,) = marked_plan(result)["panels"]
    marks = {mark["id"]: mark for mark in panel["marks"]}
    assert [peak["centre"]["estimate"] for peak in fitted["components"]] == pytest.approx(
        [12, 26], abs=0.1
    )
    assert sum(peak["share"] for peak in fitted["components"]) == pytest.approx(1)
    for index in (0, 1):
        band = marks[f"peak:{index}"]
        assert max(np.subtract(band["upper"], band["lower"])) == pytest.approx(
            fitted["components"][index]["height"]["estimate"], rel=1e-3
        )
    total = np.sum([fitted["baselineCurve"], *fitted["curves"]], axis=0)
    assert marks["fit:total"]["y"] == pytest.approx(total)
    # The residuals keep their scale and lie under everything else that is drawn.
    residuals, zero = marks["fit:residuals"], marks["fit:zero"]["y"][0]
    assert np.subtract(residuals["y"], zero) == pytest.approx(fitted["residuals"]["y"])
    assert max(residuals["y"]) < min(point["y"] for point in result["points"])
    low, high = panel["axes"]["y"]["domain"]
    assert low < min(residuals["y"]) and high > max(note["y"] for note in panel["notes"])
    assert [note["text"] for note in panel["notes"]] == ["12.00", "26.00"]
    assert len(panel["parameterTables"][0]["rows"]) == 2


def test_a_range_gives_the_numbers_of_the_data_in_it_alone() -> None:
    head, *lines = table().split("\n")
    part = [line for line in lines if 5 <= float(line.split(",")[0]) <= 20]
    alone = chart("\n".join([head, *part]))["peakFit"]
    ranged = chart(peakFit={**GAUSSIAN, "low": 5, "high": 20})
    fitted = dict(ranged["peakFit"])
    assert fitted.pop("range") == {"low": 5, "high": 20}
    assert fitted == alone and len(fitted["components"]) == 1
    # Everything is drawn, the curves only over the part that was fitted.
    plan = marked_plan(ranged)
    (panel,) = plan["panels"]
    marks = {mark["id"]: mark for mark in panel["marks"]}
    assert len(ranged["points"]) == 81 and panel["axes"]["x"]["domain"] == [-2, 42]
    for name in ("fit:total", "fit:baseline", "fit:residuals", "fit:zero"):
        assert (marks[name]["x"][0], marks[name]["x"][-1]) == (5, 20)
    assert "to the 31 readings with X from 5 to 20." in " ".join(plan["disclosures"])
    assert "31 个读数" in chart_caption(source_of(ranged), "zh")


@pytest.mark.parametrize(
    ("limits", "n", "words"), [({"low": 18}, 45, "from 18 on"), ({"high": 18}, 37, "up to 18")]
)
def test_a_range_may_have_one_end(limits: dict[str, float], n: int, words: str) -> None:
    fitted = chart(peakFit={**GAUSSIAN, **limits})["peakFit"]
    assert (fitted["n"], len(fitted["components"])) == (n, 1)
    assert method(fitted, False).endswith(f"to the {n} readings with X {words}")


def test_a_range_without_enough_data_or_a_peak_outside_it_is_refused() -> None:
    for request, code in (
        ({"low": 50}, "fit-too-few"),
        ({"low": 1, "high": 2}, "fit-too-few"),
        ({"low": 5, "high": 20, "positions": [26.0]}, "peaks-outside"),
    ):
        with pytest.raises(PreparationError) as error:
            chart(peakFit={**GAUSSIAN, **request})
        assert error.value.code == code
    with pytest.raises(ValueError, match="begins before it ends"):
        chart(peakFit={**GAUSSIAN, "low": 20, "high": 5})
    assert "low" not in ScientificChartSpec(kind="peaks").model_dump(mode="json")["peakFit"]


def test_a_chart_says_what_was_fitted_and_when_it_does_not_suit_the_data() -> None:
    good = marked_plan(chart())["disclosures"]
    assert any("Gaussian peaks and a straight baseline" in line for line in good)
    assert not any("pattern" in line for line in good)
    poor = marked_plan(chart(peakFit={"shape": "gaussian", "baseline": "constant"}))
    assert any("The residuals have a pattern" in line for line in poor["disclosures"])


def test_the_default_is_written_into_the_spec_and_stays_out_of_other_charts() -> None:
    spec = ScientificChartSpec(kind="peaks")
    assert spec.model_dump(mode="json")["peakFit"] == {"shape": "pseudo_voigt", "baseline": "curve"}
    assert "peakFit" not in ScientificChartSpec(kind="xy").model_dump(mode="json")
    with pytest.raises(ValueError, match="compares no groups"):
        ScientificChartSpec.model_validate({"kind": "peaks", "test": {"method": "pearson"}})
    with pytest.raises(ValueError, match="peakFit does not apply"):
        ScientificChartSpec.model_validate({"kind": "xy", "peakFit": GAUSSIAN})


def test_given_positions_are_fitted_and_no_others() -> None:
    (peak,) = chart(peakFit={**GAUSSIAN, "positions": [25.0]})["peakFit"]["components"]
    assert peak["position"] == 25 and peak["centre"]["estimate"] == pytest.approx(26, abs=0.5)
    none = chart(peakFit={**GAUSSIAN, "positions": []})
    assert none["peakFit"]["components"] == []
    (panel,) = marked_plan(none)["panels"]
    assert not panel.get("notes") and not panel.get("parameterTables")


@pytest.mark.parametrize(
    ("options", "code"),
    [
        ({"body": table(group=",A") + "\n5,3,B", "mapping": {"group": "g"}}, "peaks-one-curve"),
        ({"peakFit": {**GAUSSIAN, "positions": [41.0]}}, "peaks-outside"),
        ({"peakFit": {**GAUSSIAN, "positions": [12.0, 26.0, 36.0]}}, "peaks-indistinct"),
    ],
)
def test_what_cannot_be_fitted_is_refused(options: dict[str, Any], code: str) -> None:
    with pytest.raises(PreparationError) as raised:
        chart(**options)
    assert raised.value.code == code


@pytest.mark.parametrize(
    ("value", "se", "expected"),
    [
        (1350.027, 0.283, ("1350.03", "0.28")),
        (10123.4, 634.2, ("10120", "630")),
        (0.0123456, 0.00034, ("0.01235", "0.00034")),
        (3.2e-9, 4.1e-11, ("3.200e-09", "4.1e-11")),
        (5.0, 0.0, ("5", "0")),
    ],
)
def test_a_value_is_stated_as_far_as_its_error_allows(
    value: float, se: float, expected: tuple[str, str]
) -> None:
    assert stated({"estimate": value, "se": se}) == expected


def test_labels_are_as_exact_as_the_axis_and_do_not_lie_over_each_other() -> None:
    assert place_label({"estimate": 11.00045, "se": 0.0006}, 30) == "11.00"
    assert place_label({"estimate": 1501.01, "se": 400.0}, 600) == "1500"
    first, second, third = labels([10.0, 10.4, 25.0], [80.0, 78.0, 40.0], 30, 100)
    assert first == 86 and second >= first + 7 and third == 46


def source_of(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "revisionId": "revision",
        "kind": "peaks",
        "title": "",
        "unit": "a.u.",
        "scientific": result,
        "rows": [point["observation"] for point in result["points"]],
        "marks": [],
        "sampled": False,
        "resultSha256": result["resultSha256"],
        "xSignature": ["numeric"],
        "ySignature": ["numeric"],
    }


def test_a_figure_holds_the_chart_and_its_caption_names_the_fit() -> None:
    result = chart()
    source = source_of(result)
    spec = figure(["a", "b"], "AB", layout={"rows": 1, "cols": 2})
    spec["canvas"] = {"sizePreset": "journal_183"}
    artifacts, _ = render_board([source, source], FigureSpec.model_validate(spec))
    assert artifacts["png"][:4] == b"\x89PNG"
    assert "Gaussian peaks and a straight baseline" in chart_caption(source, "en")
    assert "高斯峰与直线基线" in chart_caption(source, "zh")
    # The readings along a curve are no experimental units, whatever the table says of them.
    assert "(n = 81), counted as observations" in chart_caption(source, "en")
    assert method({"shape": "pseudo_voigt", "degree": 3}, True).startswith(
        "伪 Voigt 峰与 3 次多项式基线"
    )
    # A curve was asked for, and the data show a line: both are said, and results stored without
    # the mark keep their words.
    straight = {"shape": "gaussian", "degree": 1}
    assert "a straight baseline" in method(straight, False)
    assert "a curved baseline, which these data show to be straight" in method(
        {**straight, "straightCurve": True}, False
    )
    assert draw_plan(marked_plan(result), formats=("svg",))["svg"]


def labels_of(result: dict[str, Any], **panel: Any) -> list[tuple[float, float, str]]:
    spec = figure(["a"], "A", layout={"rows": 1, "cols": 1})
    spec["panels"][0] |= panel
    artifacts, _ = render_board([source_of(result)], FigureSpec.model_validate(spec))
    notes = json.loads(artifacts["plan:A"])["panels"][0]["notes"]
    return [(note["x"], note["y"], note["text"]) for note in notes]


def test_the_labels_of_a_figure_stay_over_their_peaks() -> None:
    result = chart()
    alone = marked_plan(result)["panels"][0]["notes"]
    first, second = [(note["x"], note["y"], note["text"]) for note in alone]
    note = {"kind": "text", "x": 5.0, "y": 60.0, "text": "here"}
    assert labels_of(result, annotations=[note]) == [first, second, (5.0, 60.0, "here")]
    assert labels_of(result, axes={"x": {"domain": [5, 20]}}) == [first]
    # Where the axis ends below a peak its label stands at the top, still over it.
    [cut, lower] = labels_of(result, axes={"y": {"domain": [0, 50]}})
    assert (cut[0], lower[0]) == (first[0], second[0])
    assert 45 < cut[1] <= 50 and 45 < lower[1] <= 50
    # On a long axis the two stand close together, and there not on one height.
    [cut, lower] = labels_of(result, axes={"x": {"domain": [0, 400]}, "y": {"domain": [0, 50]}})
    assert cut[1] - lower[1] == pytest.approx(3)


def test_a_caption_says_when_the_errors_are_too_small() -> None:
    poor = source_of(chart(peakFit={"shape": "gaussian", "baseline": "constant"}))
    assert "errors are larger than stated." in chart_caption(poor, "en")
    assert "实际误差更大。" in chart_caption(poor, "zh")


def test_a_figure_keeps_the_axis_of_the_residuals_linear() -> None:
    for scale in ("log10", "symlog"):
        with pytest.raises(PreparationError) as error:
            labels_of(chart(), axes={"y": {"scale": scale}})
        assert error.value.code == "axis-residuals-linear"


@pytest.mark.parametrize(
    ("peaks", "changed"),
    [
        ([(15.0, 4.0, 2.5, 0.0), *ROWS], [("new", 4), ("kept", 12), ("kept", 26)]),
        (ROWS[1:], [("kept", 26), ("gone", 12)]),
    ],
)
def test_new_data_are_compared_peak_by_peak_and_not_by_number(
    peaks: list[tuple[float, ...]], changed: list[tuple[str, float]]
) -> None:
    before = result_facts(chart())
    rows = difference(before, result_facts(chart(table(rows=peaks, seed=4))))["rows"]
    states = {(True, True): "kept", (True, False): "gone", (False, True): "new"}
    centres = [row for row in rows if row["name"] == "centre"]
    assert [
        (states[bool(row["before"]), bool(row["after"])], round(row["level"])) for row in centres
    ] == changed
    for row in rows:
        if row["name"] == "area" and row["change"] is not None:
            assert abs(row["change"]) < 0.05 * row["before"]["value"]


def test_what_new_data_changed_names_each_peak() -> None:
    facts = [fact for fact in result_facts(chart()).facts if fact.kind == "fit"]
    assert [(fact.level, fact.name) for fact in facts] == [
        (index, name) for index in (1, 2) for name in ("centre", "width", "area")
    ]


def test_the_methods_of_an_output_name_the_fit_of_each_layer(lab: Lab) -> None:
    revision = applied(
        lab.client, lab.project, table().encode(), {"mapping": {"value": "v", "x": "shift"}}
    )
    good, poor = (
        lab.post(
            "/charts",
            {
                "revisionId": revision,
                "spec": {"kind": "peaks", "peakFit": {"shape": "gaussian", "baseline": baseline}},
            },
        )
        for baseline in ("line", "constant")
    )
    prepared = lab.post("/outputs/preview", {"boardId": lab.board([good, poor])})
    first, second = prepared["notes"]["methodsEn"].split("\n\n")[:2]
    assert "Gaussian peaks and a straight baseline, fitted together by least squares." in first
    assert "pattern" not in first and "The residuals have a pattern" in second
    assert "高斯峰与直线基线" in prepared["notes"]["methodsZh"]


def test_a_saved_chart_comes_back_as_it_was(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        key = project(client)
        base = f"/api/v1/projects/{key}/research"
        revision = applied(client, key, table().encode(), {"mapping": {"value": "v", "x": "shift"}})
        spec = {"kind": "peaks", "peakFit": {**GAUSSIAN, "positions": [12.0, 26.0]}}
        response = client.post(base + "/charts", json={"revisionId": revision, "spec": spec})
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["spec"]["peakFit"] == spec["peakFit"]
        plan = client.get(f"{base}/charts/{saved['id']}/plan").json()
        assert plan["source"]["kind"] == "peaks"
        stored = client.get(f"{base}/charts/{saved['id']}/artifact/json").json()["result"]
        assert len(stored["peakFit"]["components"]) == 2


def test_a_figure_of_peaks_is_computed_again_and_drawn_from_new_data(
    lab: Lab, tmp_path: Path
) -> None:
    def data(seed: int) -> bytes:
        y = spectrum(X, ROWS, 0.8, seed) + 10 + 0.2 * X
        return "\n".join(
            ["shift,v", *(f"{a:g},{b:.2f}" for a, b in zip(X, y, strict=True))]
        ).encode()

    revision = applied(lab.client, lab.project, data(1), {"mapping": {"value": "v", "x": "shift"}})
    spec = {"kind": "peaks", "peakFit": GAUSSIAN}
    board = lab.board([lab.post("/charts", {"revisionId": revision, "spec": spec})])
    assert [item.name for item in same(saved_bundle(lab, board, tmp_path))] == [
        "result of panel A (peaks)",
        "drawing of panel A",
    ]
    check = checked(lab.preview(lab.template(board)["id"], [data(2)]))
    (report,) = check["panels"]
    rows = rows_of(report["difference"], "fit", "centre")
    assert [row["level"] for row in rows] == [row["after"]["value"] for row in rows]
    assert [round(row["level"]) for row in rows] == [12, 26] and all(row["change"] for row in rows)
    assert lab.apply(check)
