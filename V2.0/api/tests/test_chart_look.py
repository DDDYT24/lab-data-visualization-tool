"""The place of the legend, the width of the lines and the size of the points of a new chart."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from test_clear_boards import chart, figure, found
from test_clear_layout import CHARTS, collisions, drawn_figure, marks_under

from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec
from labviz_api.research_figure_render import render_board

NAMED = ("factor", "fitted")


def panel(name: str, **look: Any) -> dict[str, Any]:
    found: dict[str, Any] = build_research_plan(CHARTS[name](**look))["panels"][0]
    return found


def test_a_chart_that_says_nothing_of_its_look_keeps_its_form() -> None:
    spec = CHARTS["factor"]()["spec"]
    assert not {"legend", "lineScale", "markerScale"} & spec.keys()
    assert "legendAt" not in panel("factor")


@pytest.mark.parametrize("name", CHARTS)
def test_lines_and_points_change_their_size_and_nothing_else(name: str) -> None:
    usual, bold = panel(name), panel(name, lineScale=2, markerScale=1.5)
    changed = {"width": 2, "size": 1.5, "markerSize": 1.5}
    for before, after in zip(usual["marks"], bold["marks"], strict=True):
        for key, value in before.items():
            expected = value * changed[key] if key in changed else value
            assert after[key] == expected, key
    assert {**usual, "marks": []} == {**bold, "marks": []}


def test_a_hidden_legend_leaves_the_numbers_as_they_are() -> None:
    usual, bare = panel("fitted"), panel("fitted", legend="none")
    assert usual["legend"] and bare == {**usual, "legend": []}


@pytest.mark.parametrize("wording", ["plain", None])
@pytest.mark.parametrize("orientation", [None, "horizontal"])
@pytest.mark.parametrize("name", NAMED)
def test_a_legend_at_the_side_stands_clear_of_the_plot(
    monkeypatch: pytest.MonkeyPatch, name: str, orientation: str | None, wording: str | None
) -> None:
    lying = {"orientation": orientation} if orientation and name != "fitted" else {}
    result = CHARTS[name](legend="right", title="Tumour volume", wording=wording, **lying)
    plan = build_research_plan(result)
    assert plan["panels"][0]["legendAt"] == "right"

    def look(drawn: Any, renderer: Any) -> None:
        ax = drawn.axes[0]
        box = ax.get_legend().get_window_extent(renderer)
        assert box.x0 > ax.bbox.x1 and box.x1 <= drawn.bbox.x1
        assert box.width <= 0.31 * drawn.bbox.width
        assert ax.bbox.y0 < box.y1 <= ax.bbox.y1 + 1
        assert ax.bbox.width > 0.5 * drawn.bbox.width
        assert collisions(drawn, renderer) == []

    drawn_figure(monkeypatch, lambda: draw_plan(plan, formats=("png",)), look)


@pytest.mark.parametrize(("count", "width"), [(1, 89), (2, 183), (3, 183)])
def test_a_figure_makes_room_for_legends_at_the_side(
    monkeypatch: pytest.MonkeyPatch, count: int, width: int
) -> None:
    sources = [chart("factor", legend="right"), chart("fitted", legend="right"), chart("two")]
    sources, spec = sources[:count], figure(count, width, fitTable="none")

    def look(drawn: Any, renderer: Any) -> None:
        assert collisions(drawn, renderer) == []
        for ax in drawn.axes:
            if (legend := ax.get_legend()) is not None:
                box = legend.get_window_extent(renderer)
                assert box.x0 > ax.bbox.x1
                assert [m for other in drawn.axes for m in marks_under(other, box, renderer)] == []

    drawn_figure(monkeypatch, lambda: render_board(sources, spec), look)
    monkeypatch.undo()
    assert found(sources, spec) == {}


@pytest.mark.parametrize("look", [{"lineScale": 0}, {"markerScale": 9}, {"legend": "below"}])
def test_a_look_outside_its_limits_is_refused(look: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScientificChartSpec.model_validate({"kind": "xy", **look})
