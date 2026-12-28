"""The histogram: its bins and counts against R, what it draws and states, and where it goes on."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from test_research_charts import prepared_csv

from labviz_api.engine.layers import LAYERS
from labviz_api.engine.layers.frequency import chosen_width, class_width, limits, outline
from labviz_api.plan_axes import apply_axis_controls
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, build_research_plan, merge_axis
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_outputs import chart_caption

KEY = Path(__file__).parent / "fixtures/answer_keys/frequency.json"
FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v29-frequency-plan.json"
CASES: list[dict[str, Any]] = json.loads(KEY.read_text(encoding="utf-8"))["cases"]


def chart(groups: dict[str, list[float]], locale: str = "en", **bins: Any) -> dict[str, Any]:
    rows = [f"{value!r},{name}" for name, values in groups.items() for value in values]
    prepared = prepared_csv("\n".join(["v,g", *rows]), group="g")
    spec = ScientificChartSpec.model_validate({"kind": "frequency", "locale": locale, "bins": bins})
    return compute_chart(prepared, new_chart_spec(prepared, spec))


@pytest.mark.parametrize("case", CASES, ids=[case["case"] for case in CASES])
def test_the_counts_are_those_of_r(case: dict[str, Any]) -> None:
    groups = {group["group"]: group["values"] for group in case["groups"]}
    result = chart(groups, width=case["width"], height="percent")
    counted = result["bins"]
    assert counted["edges"] == pytest.approx(case["edges"], abs=1e-12)
    for ours, theirs in zip(counted["series"], case["groups"], strict=True):
        assert (ours["group"], ours["counts"]) == (theirs["group"], theirs["counts"])
        assert sum(ours["counts"]) == ours["n"] == len(theirs["values"])
        assert class_width(theirs["values"]) == pytest.approx(theirs["classWidth"], rel=1e-12)
    drawn = build_research_plan(result)["panels"][0]["marks"]
    bars = [mark for mark in drawn if mark["kind"] == "rects"]
    for mark, theirs in zip(bars, case["groups"], strict=True):
        assert mark["y1"] == pytest.approx(theirs["percent"], rel=1e-9)


def test_the_plan_is_the_one_that_the_preview_is_tested_with() -> None:
    petals = {group["group"]: group["values"] for group in CASES[2]["groups"]}
    assert build_research_plan(chart(petals)) == json.loads(FIXTURE.read_text("utf-8"))


def test_the_outline_leaves_out_bins_without_a_value() -> None:
    told = outline([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 0.0, 1.0])
    assert told == {
        "x": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
        "y": [0.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        "breaks": [4],
    }
    assert "breaks" not in outline([0.0, 1.0, 2.0], [1.0, 3.0])


def test_the_width_is_a_round_number_for_values_of_any_size() -> None:
    values = [float(v) for v in CASES[0]["groups"][0]["values"]]
    assert chosen_width([values]) == 5
    for scale in (1e-12, 1e-3, 1e9):
        assert chosen_width([[(v + 0.5) * scale for v in values]]) == pytest.approx(5 * scale)
    # Whole numbers never fall into bins that hold none of them.
    assert chosen_width([[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0]]) == 1
    # Groups far apart keep bins that show each of them.
    apart = [[v / 10 for v in range(100, 120)], [v / 10 for v in range(900, 920)]]
    assert chosen_width(apart) <= 1
    # One value far away does not make a million bins.
    assert len(limits([*values, 1e7], chosen_width([[*values, 1e7]]))) <= 202
    assert chosen_width([[3.2, 3.2]]) > 0 and chosen_width([[0.0]]) > 0


def test_a_value_at_a_limit_counts_above_it_also_where_the_limit_is_no_binary_number() -> None:
    result = chart({"A": [0.1, 0.2, 0.3, 0.6, 0.7]}, width=0.1)
    assert result["bins"]["edges"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    assert result["bins"]["series"][0]["counts"] == [1, 1, 1, 0, 0, 1, 1]


def test_the_plan_counts_from_zero_in_whole_steps_and_says_how() -> None:
    result = chart({"A": [1.5, 1.6, 2.5], "B": [2.6, 3.5]})
    plan = build_research_plan(result)
    assert RenderPlan.model_validate_json(json.dumps(plan)).plan_hash == plan["planHash"]
    draw_plan(plan)
    panel = plan["panels"][0]
    y = panel["axes"]["y"]
    assert y["domain"][0] == 0 and y["title"] == "Count"
    assert [tick["label"] for tick in y["ticks"]] == ["0", "1", "2"]
    assert panel["axes"]["x"]["title"] == "v"
    assert [mark["kind"] for mark in panel["marks"]] == ["rects", "rects", "polyline", "polyline"]
    assert max(panel["marks"][2]["y"]) == max(panel["marks"][0]["y1"])
    assert [entry["label"] for entry in panel["legend"]] == ["A", "B"]
    assert plan["geometry"]["histogram"] == "shared-1-2-5-width-v1"
    width = f"{result['bins']['width']:g}"
    said = f"Readings counted in bins {width} wide"
    assert any(said in line for line in plan["disclosures"])
    source = scientific_source(result, "r")
    assert said in chart_caption(source, "en")
    assert f"按 {width} 宽的区间" in chart_caption(source, "zh")
    assert source["ySignature"] == ["count"] and source["marks"] == []


def test_shares_are_of_each_group() -> None:
    result = chart({"A": [1.0, 1.0, 2.0, 2.0], "B": [2.0]}, locale="zh", height="percent")
    panel = build_research_plan(result)["panels"][0]
    assert [sum(mark["y1"]) for mark in panel["marks"][:2]] == [100, 100]
    assert panel["axes"]["y"]["title"] == "占本组的百分比"


@pytest.mark.parametrize(
    ("values", "width", "code"),
    [([0.0, 1000.0], 0.1, "histogram-many-bins"), ([1e15, 1e15 + 2], 0.5, "chart-axis-range")],
)
def test_bins_that_cannot_be_drawn_are_refused(
    values: list[float], width: float, code: str
) -> None:
    with pytest.raises(PreparationError) as caught:
        chart({"A": values}, width=width)
    assert caught.value.code == code


def test_the_default_is_written_into_the_spec_and_stays_out_of_other_charts() -> None:
    spec = ScientificChartSpec(kind="frequency").model_dump(by_alias=True)
    assert spec["bins"] == {"height": "count"} and spec["showPoints"] is False
    assert ScientificChartSpec.model_validate(spec).model_dump(by_alias=True) == spec
    assert "bins" not in ScientificChartSpec(kind="violin").model_dump(by_alias=True)
    with pytest.raises(ValueError, match="does not apply"):
        ScientificChartSpec.model_validate({"kind": "violin", "bins": {"height": "count"}})


def test_a_log_count_axis_carries_bars_and_outlines_alike() -> None:
    plan = build_research_plan(chart({"A": [1.0] * 40 + [3.0], "B": [2.0, 3.0]}, width=1))
    logged = apply_axis_controls(plan, [{"y": {"scale": "log10"}}])
    draw_plan(logged)
    panel = logged["panels"][0]
    floor = panel["axes"]["y"]["domain"][0]
    bars, _, line, _ = panel["marks"]
    assert floor > 0 and bars["y1"] == [40, floor, 1]
    assert line["y"] == [floor, 40, 40, floor, floor, 1, 1, floor]


def test_an_axis_of_counts_has_no_halves_after_a_change_of_its_ends() -> None:
    plan = build_research_plan(chart({"a": [1, 1, 2, 2, 2, 3]}))
    assert plan["panels"][0]["axes"]["y"]["whole"] is True
    shared = merge_axis(copy.deepcopy(plan), "y", 0.0, 4.0)
    assert [tick["label"] for tick in shared["ticks"]] == ["0", "1", "2", "3", "4"]
    chosen = apply_axis_controls(plan, [{"y": {"domain": [0, 3]}}])["panels"][0]["axes"]["y"]
    assert [tick["label"] for tick in chosen["ticks"]] == ["0", "1", "2", "3"]
    shares = build_research_plan(chart({"a": [1, 1, 2, 2, 2, 3]}, height="percent"))
    assert "whole" not in shares["panels"][0]["axes"]["y"]


def test_a_percentage_of_a_group_shares_no_axis_with_one_of_all() -> None:
    signature = LAYERS["frequency"].y_signature
    one = chart({"a": [1, 2, 3]}, height="percent")
    two = chart({"a": [1, 2], "b": [2, 3]}, height="percent")
    assert signature(one) != signature(two)
