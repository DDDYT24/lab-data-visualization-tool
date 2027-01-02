"""New figures keep the texts, legends and marks of their panels apart, or the check says so."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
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
from test_group_order import new_chart, prepared
from test_peaks import spectrum

from labviz_api.figure_spec import FigureSpec, as_figure
from labviz_api.plan_notes import marked_plan
from labviz_api.preflight import drawn_size, inspect_figure
from labviz_api.research_count_chart import CountChartRequest, count_source
from labviz_api.research_figure_render import figure_inches, render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_survival_chart import SurvivalChartRequest, survival_source
from labviz_api.table_charts import table_chart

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


def gaps() -> dict[str, Any]:
    """Three groups, of which some animals were not weighed."""
    chosen = table(["Vehicle", "Drug 1", "Drug 10"])
    for row in chosen["observations"][::5]:
        row |= {"value": None, "exclusionReason": "missing"}
    return scientific_source(new_chart(chosen, kind="grouped_strip"), "r1")


def chromatogram() -> dict[str, Any]:
    minutes = np.arange(150) / 10
    signal = spectrum(minutes, [(60, 5, 0.8, 0.0), (35, 9, 0.9, 0.0)], noise=0.3)
    rows = [f"{x},{y:.3f}" for x, y in zip(minutes, signal, strict=True)]
    read = prepared("\n".join(["min,mAU", *rows]).encode(), {"x": "min", "value": "mAU"})
    return scientific_source(new_chart(read, kind="peaks"), "r1")


def survival() -> dict[str, Any]:
    ends = [[str(6 + 5 * i), str(i % 2), group] for i in range(6) for group in ("Vehicle", "Drug")]
    cells = [["time", "event", "group"], *ends]
    return survival_source(SurvivalChartRequest(table_type="survival", cells=cells).new())


NOTED = {
    "gaps": gaps,
    "peaks": chromatogram,
    "fit": lambda: chart("fitted"),
    "test": lambda: chart("three"),
    "counts": lambda: counts(12, 18),
    "survival": survival,
}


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
    "notes": lambda: (
        [gaps(), chromatogram(), chart("fitted")],
        figure(3, 183, chartNotes=True, fitTable="below"),
    ),
    "notes of older charts": lambda: (
        [chart("three", wording=None), chart("fitted", wording=None)],
        figure(2, 183, chartNotes=True, fitTable="below"),
    ),
    "notes at 89 mm": lambda: ([gaps(), chart("two")], figure(2, 89, chartNotes=True)),
    "notes and tables": lambda: (
        [chart("fitted"), chromatogram(), counts(12, 18), survival()],
        figure(4, 183, cols=2, chartNotes=True, fitTable="below", provenanceOnFigure=True),
    ),
}


def found(sources: list[dict[str, Any]], spec: FigureSpec) -> dict[str, list[Any]]:
    """What the check before export finds of texts, by code."""
    artifacts, _ = render_board(sources, spec)
    placed = as_figure(spec)
    labels = [panel.label for panel in placed.panels]
    plans = {label: json.loads(artifacts["plan:" + label]) for label in labels}
    report = inspect_figure(
        native=drawn_size(artifacts["svg"]),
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

    def rules(sources: list[dict[str, Any]], **spec: Any) -> list[str | None]:
        artifacts, _ = render_board(sources, figure(2, 183, **spec))
        plans = [json.loads(artifacts["plan:" + label]) for label in "AB"]
        return [plan["geometry"].get("layout") for plan in plans]

    assert rules([old, old]) == [None, None]
    assert rules([old, chart("three")]) == ["clear-text-v1"] * 2
    assert rules([old, old], chartNotes=True) == ["clear-text-v1"] * 2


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


def notes_of(source: dict[str, Any]) -> list[str]:
    """What the chart states below itself as a figure of its own."""
    if "scientific" in source:
        return list(marked_plan(source["scientific"])["disclosures"])
    captured = table_chart(source)
    assert captured is not None
    return list(source[captured.key]["plan"]["disclosures"])


@pytest.mark.parametrize("name", NOTED)
def test_what_a_chart_states_below_itself_follows_it_into_a_figure(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    source = NOTED[name]()
    notes = notes_of(source)
    assert notes

    def texts(spec: FigureSpec) -> tuple[str, list[str]]:
        written: list[str] = []

        def look(drawn: Any, renderer: Any) -> None:
            written.extend(text.get_text() for ax in drawn.axes for text in ax.texts)

        artifacts: dict[str, bytes] = {}
        drawn_figure(monkeypatch, lambda: artifacts.update(render_board([source], spec)[0]), look)
        monkeypatch.undo()
        plan = json.loads(artifacts["plan:A"])
        return " ".join(" ".join(written).split()), plan["disclosures"]

    drawn, stored = texts(figure(1, 183, chartNotes=True))
    assert [note for note in notes if note not in drawn] == []
    assert stored[: len(notes)] == notes
    without, before = texts(figure(1, 183))
    assert [note for note in notes if note in without] == []
    # What the plan says of the source and the methods stays.
    assert set(before) <= set(stored)


def test_a_page_of_no_chosen_height_grows_by_its_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = [gaps(), chromatogram()]

    def drawn(**spec: Any) -> tuple[float, float]:
        """The height of the page, and of the first plot, in inches."""
        heights: list[float] = []

        def look(page: Any, renderer: Any) -> None:
            heights.extend([page.bbox.height / page.dpi, page.axes[0].bbox.height / page.dpi])

        drawn_figure(monkeypatch, lambda: render_board(sources, figure(2, 183, **spec)), look)
        monkeypatch.undo()
        return heights[0], heights[1]

    page, plot = drawn()
    taller, same = drawn(chartNotes=True)
    assert taller > page + 0.2
    assert same >= 0.95 * plot
    chosen = {"sizePreset": "custom", "unit": "mm", "width": 183, "height": 90}
    spec = figure(2, 183, canvas=chosen)
    assert drawn(canvas=chosen, chartNotes=True)[0] == pytest.approx(figure_inches(spec)[1])
