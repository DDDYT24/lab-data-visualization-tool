"""Board palette and refusal regressions for comparison charts."""

from __future__ import annotations

import json

import pytest
from test_bound_brackets import bracket
from test_research_charts import prepared_csv
from test_research_tests import chart

from labviz_api.figure_spec import FigureBoardSpec, upgrade_board
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import MAX_GROUPS, ScientificChartSpec, compute_chart
from labviz_api.research_figure_render import adjusted, render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_styles import COLORS


@pytest.mark.parametrize("kind", ["factor_strip", "factor_bar"])
def test_factor_levels_share_the_board_colour_palette(kind: str) -> None:
    spec = ScientificChartSpec(kind=kind, summary="mean", summary_unit="observation")
    left = compute_chart(prepared_csv("g,b,v\nB,B,1\nB,C,2\n", group="g", factorB="b"), spec)
    right = compute_chart(prepared_csv("g,b,v\nC,C,3\nC,G,4\n", group="g", factorB="b"), spec)
    standalone = [build_research_plan(result)["panels"][0] for result in (left, right)]
    assert standalone[0]["legend"][1]["color"] != standalone[1]["legend"][0]["color"]

    artifacts, _ = render_board(
        [scientific_source(left, "left"), scientific_source(right, "right")],
        FigureBoardSpec(panel_chart_ids=["left", "right"], palette="blue_teal"),
    )
    first, second = (json.loads(artifacts[f"plan:{key}"])["panels"][0] for key in "AB")
    assert first["legend"][1] == second["legend"][0]
    assert {entry["color"] for entry in first["legend"] + second["legend"]} == set(COLORS[:3])
    for panel in (first, second):
        expected = [entry["color"] for entry in panel["legend"]]
        assert [mark["color"] for mark in panel["marks"] if mark["kind"] == "points"] == expected
        if kind == "factor_bar":
            assert [mark["color"] for mark in panel["marks"] if mark["kind"] == "rects"] == expected


@pytest.mark.parametrize("kind", ["factor_strip", "factor_bar"])
def test_factor_level_overflow_has_its_own_refusal(kind: str) -> None:
    levels = "".join(f"{i},1\n" for i in range(MAX_GROUPS + 1))
    data = prepared_csv("b,v\n" + levels, factorB="b")
    spec = ScientificChartSpec(kind=kind, summary="mean", summary_unit="observation")

    with pytest.raises(PreparationError) as refused:
        compute_chart(data, spec)
    assert refused.value.code == "chart-many-levels"
    assert refused.value.params == {"limit": MAX_GROUPS}


@pytest.mark.parametrize(
    ("p", "label_style"),
    [
        (float("nan"), "decimal"),
        (float("nan"), "stars"),
        (float("inf"), "stars"),
        (float("-inf"), "stars"),
    ],
)
def test_bound_bracket_refuses_a_nonfinite_comparison_p(p: float, label_style: str) -> None:
    data = prepared_csv("g,v\nA,1\nA,2\nA,3\nB,2\nB,3\nB,4\nC,3\nC,4\nC,5\n", group="g")
    result = chart(
        data, test={"method": "one_way_anova", "unit": "observation", "comparisons": "tukey"}
    )
    plan = build_research_plan(result)
    row = result["analysis"]["result"]["comparisons"]["rows"][0]
    row["p"] = p
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    panel.annotations = [
        bracket(
            method="one_way_anova",
            comparisonMethod="tukey",
            pair=row["groups"],
            labelStyle=label_style,
        )
    ]
    with pytest.raises(PreparationError) as refused:
        adjusted(plan, panel, {"chart": result})
    assert refused.value.code == "bracket-nonfinite-p"
