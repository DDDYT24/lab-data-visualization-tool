"""New figures keep the texts, legends and marks of their panels apart, or the check says so."""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_clear_layout import (
    CELLS,
    CHARTS,
    LONG,
    TUKEY,
    collisions,
    drawn_figure,
    marks_under,
    table,
)
from test_group_order import new_chart

from labviz_api.figure_spec import FigureSpec, as_figure
from labviz_api.preflight import inspect_figure
from labviz_api.research_count_chart import CountChartRequest, count_source
from labviz_api.research_figure_render import drawn_inches, render_board
from labviz_api.research_figure_sources import scientific_source

SUBSCRIPTS = [name.replace("compound A", "CO_{2} + H_{2}O") for name in LONG]


def counts(alive: int, dead: int) -> dict[str, Any]:
    cells = [CELLS[0], ["Alive", str(alive), "20"], ["Dead", str(dead), "10"]]
    return count_source(CountChartRequest(cells=cells).new())


def chart(name: str, **spec: Any) -> dict[str, Any]:
    return scientific_source(CHARTS[name](**spec), "r1")


def stars() -> dict[str, Any]:
    names = ["Vehicle", "Drug 1", "Drug 10"]
    marked = new_chart(table(names), kind="bar_points", test=TUKEY, marks={"label": "stars"})
    return scientific_source(marked, "r1")


def figure(count: int, width: int, **spec: Any) -> FigureSpec:
    cols, letters = spec.pop("cols", count), spec.pop("letters", "upper")
    title = {"title": spec.pop("panel_title")} if "panel_title" in spec else {}
    return FigureSpec.model_validate(
        {
            "schemaVersion": 2,
            "canvas": {"sizePreset": f"journal_{width}"},
            **spec,
            "layout": {
                "rows": -(-count // cols),
                "cols": cols,
                "labelStyle": letters,
            },
            "panels": [
                {
                    "id": f"p{i}",
                    "label": "ABCDEF"[i],
                    "layers": [{"kind": "chart", "chartId": f"c{i}"}],
                    **title,
                }
                for i in range(count)
            ],
        }
    )


SMALL = {"sizePreset": "custom", "unit": "mm", "width": 60, "height": 40}
BOARDS: dict[str, Any] = {
    "one at 89 mm": lambda: ([chart("three")], figure(1, 89)),
    "title at 40 mm": lambda: (
        [chart("two")],
        figure(
            1,
            89,
            canvas=SMALL,
            title="Tumour volume after three weeks of treatment",
            panel_title="All of the animals in both of the cohorts",
        ),
    ),
    "two at 40 mm": lambda: (
        [chart("factor"), chart("two")],
        figure(2, 89, canvas=SMALL | {"width": 89}, title="Growth", letters="journal"),
    ),
    "three fit tables": lambda: ([chart("fitted")] * 3, figure(3, 183, fitTable="below")),
    "EC50 beside letters": lambda: (
        [chart("fitted")] * 2,
        figure(2, 183, fitTable="none", letters="journal"),
    ),
    "stars": lambda: ([stars()] * 2, figure(2, 183)),
    "conditions": lambda: ([chart("two"), chart("conditions")], figure(2, 183)),
    "low counts": lambda: ([counts(12, 18)] * 3, figure(3, 183)),
    "counts on one scale": lambda: (
        [counts(12, 18), counts(120, 180)],
        figure(2, 183, axisMode="shared_y"),
    ),
    "long names": lambda: ([chart("long"), chart("paired")], figure(2, 183, cols=1)),
    "provenance": lambda: (
        [chart("three"), chart("fitted")],
        figure(2, 183, provenanceOnFigure=True),
    ),
}


def found(sources: list[dict[str, Any]], spec: FigureSpec) -> dict[str, list[Any]]:
    """What the check before export finds of texts, by code."""
    artifacts, _ = render_board(sources, spec)
    placed = as_figure(spec)
    labels = [panel.label for panel in placed.panels]
    plans = {label: json.loads(artifacts["plan:" + label]) for label in labels}
    report = inspect_figure(
        native=drawn_inches(placed, [plans[label] for label in labels]),
        labels=labels,
        plans=plans,
        sources={},
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
        provenance=placed.provenance_on_figure,
        width_mm=None,
        tiff_dpi=600,
    )
    layout = {"font-too-small", "text-outside-page", "risk-table-crowds-plot"}
    codes: dict[str, list[Any]] = {}
    for item in report.findings:
        if item.code in layout or item.code.endswith("overlap"):
            codes.setdefault(item.code, []).append(item.measured.get("text"))
    return codes


@pytest.mark.parametrize("name", BOARDS)
def test_a_new_figure_keeps_its_parts_apart(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    sources, spec = BOARDS[name]()

    def look(drawn: Any, renderer: Any) -> None:
        assert collisions(drawn, renderer) == []
        for ax in drawn.axes:
            if (legend := ax.get_legend()) is not None:
                box = legend.get_window_extent(renderer)
                assert [m for other in drawn.axes for m in marks_under(other, box, renderer)] == []
            if ax.get_subplotspec() is not None:
                assert ax.bbox.height > 0.12 * drawn.bbox.height

    drawn_figure(monkeypatch, lambda: render_board(sources, spec), look)
    monkeypatch.undo()
    assert found(sources, spec) == {}


def test_what_has_no_room_is_reported() -> None:
    """Four brackets above each other in each of three groups, in a third of 183 mm."""
    crowded = found([chart("repeated")] * 3, figure(3, 183))
    assert set(crowded) == {"text-overlap"}


def test_a_name_with_subscripts_does_not_overlap_itself() -> None:
    named = scientific_source(new_chart(table(SUBSCRIPTS), kind="bar_points"), "r1")
    assert found([named], figure(1, 183)) == {}
    before = new_chart(table(["CO_{2}", "H_{2}O"]), kind="bar_points", wording=None)
    assert "category-text-overlap" not in found([scientific_source(before, "r1")], figure(1, 183))


def test_the_layout_of_a_figure_follows_its_charts() -> None:
    """One new chart makes a figure a new one; with charts saved before it stays as it was."""
    old = chart("two", wording=None)

    def rules(sources: list[dict[str, Any]]) -> list[str | None]:
        artifacts, _ = render_board(sources, figure(2, 183))
        plans = [json.loads(artifacts["plan:" + label]) for label in "AB"]
        return [plan["geometry"].get("layout") for plan in plans]

    assert rules([old, old]) == [None, None]
    assert rules([old, chart("three")]) == ["clear-text-v1"] * 2


def test_the_edge_between_two_panels_can_be_hit_on_a_phone() -> None:
    """There the figure is 325 px wide, and every part is a target of at least 24 px."""
    spec = figure(2, 183, canvas={"sizePreset": "double_column"})
    _, scene = render_board([chart("three"), chart("factor")], spec, draft=True)
    scale = 325 / scene["width"]

    def middle(kind: str, panel: str | None, side: int) -> float:
        (box,) = [
            part["box"]
            for part in scene["elements"]
            if (part["kind"], part["panel"]) == (kind, panel)
        ]
        return float((box[side] + box[side + 2] / 2) * (scene["width"], scene["height"])[side])

    edge = middle("yAxis", "B", 0) - middle("columnEdge", None, 0)
    assert edge * scale > 12
