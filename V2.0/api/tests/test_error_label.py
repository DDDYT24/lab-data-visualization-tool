"""Figures of new charts name their error bars; those of charts saved before do not change."""

from __future__ import annotations

from typing import Any

import pytest
from test_figure_exports import planned, render, source
from test_figure_layout import figure
from test_research_charts import prepared_csv

from labviz_api.engine.stats import SUMMARIES, error_label
from labviz_api.figure_spec import FigureBoardSpec, FigureSpec, as_figure
from labviz_api.preflight import ERROR_TYPES, SUMMARY_TYPES, drawn_size, inspect_figure
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_render import render_board

ROWS = "\n".join(
    f"{group},{dose},s{group}{dose}{i},{4 + 3 * i + 5 * (group == 'Treated')},mV"
    for group in ("Control", "Treated")
    for dose in ("Low", "High")
    for i in range(4)
)
SD = {"en": "Mean ± SD", "zh": "均值 ± 标准差"}


def chart(kind: str, *, new: bool = True, **options: Any) -> dict[str, Any]:
    """A chart as the workspace makes it, or as one saved before the field existed."""
    roles = {"group": "g", "sample": "s", "experimentalUnit": "s", "unit": "u"}
    if kind.startswith("factor"):
        roles["factorB"] = "d"
    prepared = prepared_csv(f"g,d,s,v,u\n{ROWS}\n", **roles)
    spec = new_chart_spec(
        prepared, ScientificChartSpec.model_validate({"kind": kind, "title": kind, **options})
    )
    if not new:
        spec = spec.model_copy(update={"error_label": None})
    return source(compute_chart(prepared, spec))


def warnings(artifacts: dict[str, bytes], spec: FigureSpec) -> list[str]:
    labels = [panel.label for panel in spec.panels]
    report = inspect_figure(
        native=drawn_size(artifacts["svg"]),
        labels=labels,
        plans={label: planned(artifacts, label) for label in labels},
        sources={},
        provenance=False,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    return [item.code for item in report.findings]


def x_title(artifacts: dict[str, bytes], panel: str = "A") -> str:
    return str(planned(artifacts, panel)["panels"][0]["axes"]["x"]["title"])


def test_only_a_new_chart_asks_for_the_name() -> None:
    assert chart("bar_points")["scientific"]["spec"]["errorLabel"] == "below_axis"
    assert "errorLabel" not in chart("bar_points", new=False)["scientific"]["spec"]
    assert "errorLabel" not in ScientificChartSpec().model_dump(by_alias=True)


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize("preset", ["journal_89", "journal_183"])
@pytest.mark.parametrize("cells", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_a_figure_of_new_default_charts_has_no_warning_and_no_collision(
    locale: str, preset: str, cells: tuple[int, int]
) -> None:
    rows, cols = cells
    labels = "ABCD"[: rows * cols]
    kinds = ["grouped_strip", "factor_bar", "violin", "bar_points"]
    sources = [chart(kind, locale=locale) for kind in kinds[: len(labels)]]
    spec = FigureSpec.model_validate(
        figure(
            ["c"],
            labels,
            layout={"rows": rows, "cols": cols},
            canvas={"sizePreset": preset},
            fontSize=8,
        )
    )
    artifacts = render(sources, spec)
    for label in labels:
        assert x_title(artifacts, label) == SD[locale]
    assert warnings(artifacts, spec) == []
    _, drawn = render_board(sources, spec, draft=True)
    names = [item for item in drawn["elements"] if item["kind"] == "xAxis"]
    assert len(names) == len(labels)
    for name in names:
        left, top, width, height = name["box"]
        assert top + height < 1
        for other in drawn["elements"]:
            if other["panel"] in {name["panel"], None}:
                continue
            x, y, across, down = other["box"]
            apart = x >= left + width or x + across <= left or y >= top + height or y + down <= top
            assert apart, (name["panel"], other["kind"], other["panel"])


@pytest.mark.parametrize("locale", ["en", "zh"])
def test_the_notes_of_a_chart_name_its_error_bars_once(locale: str) -> None:
    kinds = ["grouped_strip", "factor_bar"]
    spec = FigureSpec.model_validate(
        figure(
            ["c"], "AB", layout={"cols": 2}, canvas={"sizePreset": "journal_89"}, chartNotes=True
        )
    )
    artifacts = render([chart(kind, locale=locale) for kind in kinds], spec)
    for label in "AB":
        assert x_title(artifacts, label) == ""
        assert SD[locale] in planned(artifacts, label)["disclosures"]
    assert artifacts["svg"].decode().count(f">{SD[locale]}<") == 2
    assert warnings(artifacts, spec) == []


@pytest.mark.parametrize("key", SUMMARY_TYPES)
@pytest.mark.parametrize("locale", ["en", "zh"])
def test_every_kind_of_error_bar_has_a_short_name(key: str, locale: str) -> None:
    spec = FigureSpec.model_validate(figure(["c"], "A"))
    artifacts = render([chart("grouped_strip", summary=key, locale=locale)], spec)
    assert x_title(artifacts) == error_label(key, locale)
    assert ERROR_TYPES[SUMMARY_TYPES[key]].search(x_title(artifacts))
    assert warnings(artifacts, spec) == []


def test_a_summary_without_error_bars_adds_nothing() -> None:
    assert {key for key in SUMMARIES if error_label(key, "en")} == set(SUMMARY_TYPES)
    spec = FigureSpec.model_validate(figure(["c"], "A"))
    for summary in ("none", "mean"):
        new, old = (
            render([chart("grouped_strip", new=new, summary=summary)], spec)
            for new in (True, False)
        )
        assert x_title(new) == ""
        assert new["png"] == old["png"]


def test_a_chart_saved_before_keeps_its_figure() -> None:
    spec = FigureSpec.model_validate(figure(["c"], "A"))
    artifacts = render([chart("bar_points", new=False)], spec)
    assert x_title(artifacts) == ""
    assert "errorbar-type-undisclosed" in warnings(artifacts, spec)


@pytest.mark.parametrize("count", [1, 4])
def test_a_plain_layout_is_a_v1_board_and_names_them_too(count: int) -> None:
    board = FigureBoardSpec.model_validate({"panelChartIds": ["a", "b", "c", "d"][:count]})
    kinds = ["bar_points", "grouped_strip", "violin", "factor_bar"][:count]
    artifacts, _ = render_board([chart(kind) for kind in kinds], board)
    assert [x_title(artifacts, label) for label in "ABCD"[:count]] == [SD["en"]] * count
    assert warnings(artifacts, as_figure(board)) == []


def test_layers_name_each_kind_once() -> None:
    stacked = figure(["c"], "A")
    stacked["panels"][0]["layers"] = [{"kind": "chart", "chartId": key} for key in "cde"]
    spec = FigureSpec.model_validate(stacked)
    layers = [
        chart("violin"),
        chart("grouped_strip"),
        chart("grouped_strip", summary="mean_sem"),
    ]
    artifacts, _ = render_board([layers[0]], spec, layers=[layers])
    assert x_title(artifacts) == "Mean ± SD\nMean ± SEM"
    assert "errorbar-type-undisclosed" not in warnings(artifacts, spec)


def curve(x: str, *, new: bool = True) -> dict[str, Any]:
    rows = "\n".join(f"{dose},{dose + 2 * i}" for dose in (1, 2, 4) for i in range(4))
    prepared = prepared_csv(f"{x},v\n{rows}\n", x=x)
    options = {"kind": "xy", "summary": "mean_sd"} | ({} if new else {"errorLabel": None})
    spec = new_chart_spec(prepared, ScientificChartSpec.model_validate(options))
    return source(compute_chart(prepared, spec))


@pytest.mark.parametrize("preset", ["journal_89", "journal_183"])
def test_a_numeric_axis_keeps_its_own_title_above_the_name(preset: str) -> None:
    spec = FigureSpec.model_validate(figure(["c"], "A", canvas={"sizePreset": preset}))
    artifacts = render([curve("dose")], spec)
    assert x_title(artifacts) == "dose\nMean ± SD"
    assert warnings(artifacts, spec) == []


def test_an_x_column_called_like_an_error_bar_names_none() -> None:
    spec = FigureSpec.model_validate(figure(["c"], "A"))
    artifacts = render([curve("SD", new=False)], spec)
    assert x_title(artifacts) == "SD"
    assert "errorbar-type-undisclosed" in warnings(artifacts, spec)
