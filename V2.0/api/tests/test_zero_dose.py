"""A dose of 0 in a dose-response curve: the fit against R, its place on the axis, the controls."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from labviz_api.figure_spec import FigureBoardSpec, FigureSpec
from labviz_api.plan_axes import apply_axis_controls
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan, check_stored_plan, merge_layers, plan_bytes
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_figure_board import interaction
from labviz_api.research_figure_render import render_board, shared_zero
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_outputs import PLOT_COLUMNS, plot_rows
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

# `ryegrass` of the R package drc: root length (cm) under ferulic acid (mM).
RYEGRASS = {
    0: [7.58, 8, 8.3285714, 7.25, 7.375, 7.9625],
    0.94: [8.3555556, 6.9142857, 7.75],
    1.88: [6.8714286, 6.45, 5.9222222],
    3.75: [1.925, 2.8857143, 4.2333333],
    7.5: [1.1875, 0.8571429, 1.0571429],
    15: [0.6875, 0.525, 0.825],
    30: [0.25, 0.22, 0.44],
}


def chart(doses: dict[float, list[float]], **spec: Any) -> dict[str, Any]:
    rows = "".join(f"{dose},{value}\n" for dose, values in doses.items() for value in values)
    raw = parse_sources("project", [("a.csv", ("conc,rootl\n" + rows).encode())])
    plan = PreparationPlan.model_validate({"mapping": {"value": "rootl", "x": "conc"}})
    asked = {"kind": "xy", "fit": {"model": "four_parameter_logistic"}, **spec}
    return compute_chart(prepare(raw, plan), ScientificChartSpec.model_validate(asked))


def x_axis(plan: dict[str, Any]) -> dict[str, Any]:
    axis: dict[str, Any] = plan["panels"][0]["axes"]["x"]
    return axis


def test_the_fit_agrees_with_drc() -> None:
    """drm(rootl ~ conc, data = ryegrass, fct = LL.4()): summary(), as drc's documentation has it.

    Its standard errors come from the observed Hessian; these come from J'J, as in R's nls and in
    every other curve here. On these data they differ by at most 1.6 %; those of
    nls(rootl ~ c + (d - c) / (1 + exp(b * (log(conc) - le)))) are the same (R 4.6.2).
    """
    (curve,) = chart(RYEGRASS)["fits"]["curves"]
    rows = {row["name"]: row for row in curve["parameters"]}
    for name, estimate, se, nls in (
        ("Hill", 2.9822192, 0.46506, 0.458428813),
        ("Bottom", 0.4814132, 0.21219, 0.209506045),
        ("Top", 7.7929608, 0.18857, 0.189733260),
        ("EC50", 3.0579552, 0.18573, 0.1858289),
    ):
        assert rows[name]["estimate"] == pytest.approx(estimate, rel=2e-5)
        assert rows[name]["se"] == pytest.approx(se, rel=0.016)
        assert rows[name]["se"] == pytest.approx(nls, rel=1e-5)
    assert (curve["rss"] / curve["df"]) ** 0.5 == pytest.approx(0.5196256, rel=1e-6)
    assert (curve["n"], curve["df"], min(curve["x"])) == (24, 20, 0.94)


def test_a_rising_curve_takes_the_zero_as_its_bottom() -> None:
    rising = {dose: [9 - value for value in values] for dose, values in RYEGRASS.items()}
    falls, rises = (
        {row["name"]: row["estimate"] for row in chart(data)["fits"]["curves"][0]["parameters"]}
        for data in (RYEGRASS, rising)
    )
    assert rises["EC50"] == pytest.approx(falls["EC50"], rel=1e-6)
    assert rises["Bottom"] == pytest.approx(9 - falls["Top"], rel=1e-6)
    assert rises["Hill"] == pytest.approx(-falls["Hill"], rel=1e-6)


def test_the_zero_stands_left_of_a_break() -> None:
    result = chart(RYEGRASS, summary="mean", summaryUnit="observation")
    plan = build_research_plan(result)
    check_stored_plan(plan_bytes(plan))
    axis, marks = x_axis(plan), plan["panels"][0]["marks"]
    at, break_at = axis["zero"]["at"], axis["zero"]["breakAt"]
    assert axis["domain"][0] < at < break_at < 0.94
    assert axis["ticks"][0] == {"value": at, "label": "0"}
    assert [tick["label"] for tick in axis["ticks"][1:]] == ["1", "10"]
    points = next(mark for mark in marks if mark["kind"] == "points")
    assert points["x"].count(at) == 6 and min(points["x"]) == at
    fit = next(mark for mark in marks if mark["id"].startswith("xy-fit"))
    means = next(mark for mark in marks if mark["id"].startswith("xy-mean"))
    assert min(fit["x"]) == 0.94 and means["breaks"] == [1]
    assert any("dose of 0 enters the fit" in line for line in plan["disclosures"])
    # The numbers of an export, and the result, say 0.
    told = [row[4 + PLOT_COLUMNS.index("x")] for row in plot_rows([points], {"x": axis, "y": {}})]
    assert told.count(0) == 6 == sum(point["x"] == 0 for point in result["points"])


def test_without_a_zero_nothing_changes() -> None:
    plan = build_research_plan(chart({d: v for d, v in RYEGRASS.items() if d}))
    assert "zero" not in x_axis(plan)
    assert not any("breaks" in mark for mark in plan["panels"][0]["marks"])
    assert any("every included dose to be positive" in line for line in plan["disclosures"])


def test_controls_leave_the_zero_in_sight() -> None:
    plan = build_research_plan(chart(RYEGRASS, summary="mean", summaryUnit="observation"))

    def controlled(**control: Any) -> dict[str, Any]:
        return apply_axis_controls(plan, [{"x": control}], saved=True)

    wide = x_axis(controlled(domain=[0.1, 1000]))
    assert [tick["label"] for tick in wide["ticks"]] == ["0", "1", "10", "100", "1000"]
    chosen = x_axis(controlled(ticks=[0, 1, 3, 30]))
    assert [tick["label"] for tick in chosen["ticks"]] == ["0", "1", "3", "30"]
    for control in (
        {"domain": [0.5, 100]},
        {"domain": [0, 100]},
        {"ticks": [0.2, 1, 10]},
        {"domain": [0.01, 0.1]},
    ):
        with pytest.raises(PreparationError) as refused:
            controlled(**control)
        assert refused.value.code == "axis-zero-dose"
        assert refused.value.params == {"at": "0.188", "breakAt": "0.421"}
    for scale in ("linear", "symlog"):
        even = apply_axis_controls(plan, [{"x": {"scale": scale}}])
        axis = x_axis(even)
        points = next(m for m in even["panels"][0]["marks"] if m["kind"] == "points")
        assert "zero" not in axis and min(points["x"]) == 0
        assert not any("breaks" in mark for mark in even["panels"][0]["marks"])
        assert axis["domain"][0] <= 0 and "0" in [tick["label"] for tick in axis["ticks"]]


@pytest.mark.parametrize("lowest", [1.5678, 0.0457, 1 / 3, 0.137, 2e-9, 4.0e5])
def test_the_places_told_by_the_refusal_are_taken(lowest: float) -> None:
    doses = {
        lowest * factor: [value] for factor, value in ((1, 9.0), (3, 7.0), (9, 4.0), (27, 2.0))
    }
    plan = build_research_plan(chart({0: [10, 9], **doses}))
    high = lowest * 100
    with pytest.raises(PreparationError) as refused:
        apply_axis_controls(plan, [{"x": {"domain": [lowest, high]}}])
    low, tick = (
        float(str(refused.value.params[key]).replace("\u2212", "-")) for key in ("at", "breakAt")
    )
    control = {"domain": [low, high], "ticks": [tick, high]}
    assert x_axis(apply_axis_controls(plan, [{"x": control}]))["ticks"][0]["label"] == "0"


def test_the_curve_alone_keeps_the_place_of_the_zero() -> None:
    plan = build_research_plan(chart(RYEGRASS, showPoints=False))
    changed = x_axis(apply_axis_controls(plan, [{"x": {"scale": "log10"}}]))
    assert changed["ticks"] == x_axis(plan)["ticks"]


def test_a_line_of_correlation_does_not_cross_the_break() -> None:
    test = {"method": "pearson", "unit": "observation"}
    for doses, drawn in ((RYEGRASS, 0), ({d: v for d, v in RYEGRASS.items() if d}, 1)):
        marks = build_research_plan(chart(doses, test=test))["panels"][0]["marks"]
        assert sum(mark["id"] == "xy-regression" for mark in marks) == drawn


def test_panels_that_share_x_have_one_place_for_the_zero() -> None:
    def panel(doses: dict[float, list[float]]) -> dict[str, Any]:
        drawn: dict[str, Any] = build_research_plan(chart(doses))["panels"][0]
        return drawn

    dosed = {dose: values for dose, values in RYEGRASS.items() if dose}
    lower = {dose / 10: values for dose, values in RYEGRASS.items()}
    fewer = {dose: values for dose, values in RYEGRASS.items() if dose != 30}
    zero = panel(RYEGRASS)["axes"]["x"]["zero"]
    assert shared_zero([panel(RYEGRASS), panel(fewer), panel(dosed)]) == zero
    assert shared_zero([panel(dosed), panel({d: v for d, v in lower.items() if d})]) is None
    for other in (lower, {dose: values for dose, values in lower.items() if dose}):
        with pytest.raises(PreparationError) as refused:
            shared_zero([panel(RYEGRASS), panel(other)])
        assert refused.value.code == "figure-zero-dose"


def test_layers_keep_the_zero() -> None:
    plans = [
        build_research_plan(chart(RYEGRASS, summary=name, summaryUnit="observation"))
        for name in ("none", "mean")
    ]
    merged = merge_layers(plans)
    assert x_axis(merged)["ticks"][0]["label"] == "0"
    dosed = build_research_plan(chart({d: v for d, v in RYEGRASS.items() if d}))
    with pytest.raises(PreparationError) as refused:
        merge_layers([dosed, plans[0]])
    assert refused.value.code == "figure-layer-axis"


def test_a_panel_without_a_zero_shows_the_axis_it_shares() -> None:
    dosed = {dose: values for dose, values in RYEGRASS.items() if dose}
    panels = [
        scientific_source(chart(doses), name) for name, doses in (("a", RYEGRASS), ("b", dosed))
    ]
    board = FigureBoardSpec(panel_chart_ids=["a", "b"], axis_mode="shared_x")
    artifacts, _ = render_board(panels, board)
    axes = [x_axis(json.loads(artifacts["plan:" + label])) for label in "AB"]
    assert axes[0] == axes[1] and axes[1]["ticks"][0]["label"] == "0"


def test_every_point_of_a_figure_can_be_asked_for_its_source() -> None:
    """A dose of 0 and a value without a place on a log axis gave targets at NaN, which no
    browser reads (trial of 2.9, T2)."""
    means = {"summary": "mean", "summaryUnit": "observation"}
    dosed = chart(RYEGRASS, **means)
    below = chart({1: [-1, 4], 2: [-1, 6], 3: [5, 7]}, fit=None, showPoints=False, **means)
    sources = [scientific_source(result, f"r{at}") for at, result in enumerate((dosed, below))]
    panels = [
        {
            "id": name,
            "label": name,
            "layers": [{"kind": "chart", "chartId": f"r{at}"}],
            "axes": axes,
        }
        for at, (name, axes) in enumerate((("A", {}), ("B", {"y": {"scale": "log10"}})))
    ]
    spec = FigureSpec.model_validate({"layout": {"rows": 1, "cols": 2}, "panels": panels})
    _, scene = render_board(sources, spec)
    json.dumps(scene, allow_nan=False)
    at = {
        dose: {mark["cx"] for mark in scene["marks"] if mark["panel"] == "A" and mark["x"] == dose}
        for dose in RYEGRASS
    }
    # All stand where they are drawn: the doses in their order, and 0 left of them by the factor
    # of 5 that the axis keeps.
    places = [place for (place,) in at.values()]
    assert places == sorted(places) and len(set(places)) == len(places)
    decade = (places[5] - places[1]) / math.log10(15 / 0.94)
    assert places[1] - places[0] == pytest.approx(decade * math.log10(5))
    assert sum(mark["kind"] == "point" and mark["x"] == 0 for mark in scene["marks"]) == 6
    # The values below 0 are not drawn, so there is nothing of them to point at.
    assert all(mark["y"] > 0 for mark in scene["marks"] if mark["panel"] == "B")
    # Saved with such a point, a figure answers for its others.
    scene["marks"][0]["cx"] = math.nan
    answer = interaction(scene, scene["marks"][1]["id"], None, 0, "", False)
    json.dumps(answer, allow_nan=False)
    assert len(answer["marks"]) == len(scene["marks"]) - 1 and answer["selectedInputs"] == 1
