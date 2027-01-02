"""One Figure and frozen inputs for composed artifacts and selection coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
else:
    np = scientific_module("numpy")
    pd = scientific_module("pandas")

import copy
import io
import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, cast

from . import __version__
from .cancellation import CancelToken
from .classic_chart_render import render_chart as legacy_render
from .clear_layout import BoardPanel, height_of_notes, lay_out_board, width_share
from .engine.layers import LAYERS, xy
from .engine.stats import error_label, summary_label
from .figure_spec import (
    DEFAULT_FONT,
    JOURNAL_WIDTH_MM,
    BoundBracket,
    FigureBoardSpec,
    FigurePanel,
    FigureSpec,
    as_figure,
    check_panel_count,
    layer_ids,
    panel_cells,
    panel_heading,
    styled_label,
)
from .label_markup import prepare_label
from .models import ChartSpec
from .panel_texts import (
    CONDITION_NAMES,
    FOOTER_PAD_POINTS,
    RISK_TABLE,
    draw_risk_table,
    drop_footer,
    drop_legend,
    fit_counts,
    fit_parameter_table,
    thin_y_ticks,
    wrap_results,
)
from .plan_axes import apply_axis_controls, mark_values
from .plan_classic import SERIES_KINDS, build_classic_plan
from .plan_names import LAYOUT, runs_em
from .plan_notes import (
    BRACKET_DROP,
    BRACKET_STEP,
    MARK_STEP,
    apply_notes,
    chart_marks,
    check_note,
    comparison,
    inside,
    resolve_brackets,
)
from .plan_ticks import PLAIN_CONTROL, axis_position, axis_value
from .processing import series_rows
from .refusals import PreparationError
from .render_contract import GRAYSCALE_PALETTE
from .render_fonts import RENDER_LOCK, _cjk_font_info, _contains_cjk, cjk_font_properties
from .render_plan import (
    axis_below,
    build_research_plan,
    grayscale,
    merge_axis,
    merge_layers,
    plan_bytes,
    plan_hash,
)
from .render_plan_draw import NOTE, NOTE_LABEL, draw_break, draw_notes, layer_lift
from .research_chart_render import (
    COLORS,
    VECTOR_TEXT,
    cached_pdf_fonts,
    clear_bracket_title,
    draw_parameter_tables,
    draw_plan,
    embed_cached_svg_font,
    fit_legend,
    fit_text_margins,
    layout_fit_panel,
    place_legend,
    rasterize_points,
    table_lines,
    wrap_categories,
)
from .research_figure_moves import edge_elements, movable_parts
from .research_styles import figure_category_styles
from .research_survival_chart import follow_axes
from .research_tiff import check_raster_size, encode_tiff
from .table_charts import COUNTS, SURVIVAL, shows_counts, table_chart
from .turned_axes import TurnedAxes


def frame_rows(panel: dict[str, Any], chart: ChartSpec, frame: Any) -> Any:
    """Every row of a captured panel, or None when its frozen frame cannot supply them.

    The frozen frame stores dates as numbers and floats to ten places. A panel whose frame no
    longer holds the x values it was captured with keeps its frozen reduced points.
    """
    if chart.type not in SERIES_KINDS:
        return None

    def key(x: Any) -> Any:
        return round(x, 9) if isinstance(x, float) else x

    rows = series_rows(frame, chart)
    analyses = panel["analysis"]["series"]
    matches = len(rows) == len(analyses) and all(
        {key(p["x"]) for p in analysis["points"]} <= {key(p["x"]) for p in series}
        for analysis, series in zip(analyses, rows, strict=False)
    )
    return rows if matches else None


# A v1 board is 7 by 5.5 inches a cell with these gaps; the v2 gutter scales the gaps.
CELL_INCHES = (7.0, 5.5)
PLAIN_GUTTER = 0.08
GAPS = (0.45, 0.9)
BOTTOM = {1: 0.26, 2: 0.13}
PANEL_LABEL_PAD_POINTS = 4.0
PALETTES = {
    "blue_teal": COLORS,
    "grayscale": [color.lower() for color in GRAYSCALE_PALETTE],
    "okabe_ito": [
        "#000000",
        "#e69f00",
        "#56b4e9",
        "#009e73",
        "#f0e442",
        "#0072b2",
        "#d55e00",
        "#cc79a7",
    ],
}
# Matplotlib families per FigureSpec font. The generic name ends each list: Matplotlib falls back
# to it where the font is not installed, and SVG viewers do the same. "sans-serif" alone is what
# every text had before the choice existed (it resolves to DejaVu Sans).
FONT_FAMILIES = {
    "DejaVu Sans": ["sans-serif"],
    "Arial": ["Arial", "sans-serif"],
    "Times New Roman": ["Times New Roman", "serif"],
}
MILLIMETRES_PER_INCH = 25.4
# Room kept below the lowest text, and between rows, once the footer is off.
TEXT_PAD_POINTS = 8.0
# A footer moved below wrapped category names.
SMALLEST_FOOTER_POINTS = 6.0
# A fit table drawn below its panel: each row (8 pt text and its rule) and the gap above it.
ROW_POINTS = 10.0
TABLE_PAD_POINTS = 8.0
# The smallest text of a fit table (`fit_parameter_table`).
SMALLEST_TABLE_POINTS = 5.0
# The width of a draft's image, as wide as a saved figure's screen preview.
DRAFT_PIXELS = 1400


def holds_table(ax: Any) -> bool:
    """Whether a fit table shares the panel's slot, which `layout_fit_panel` divides."""
    slot = ax.get_subplotspec().get_topmost_subplotspec()
    return any(
        (other.get_gid() or "").startswith("fit-parameter-table-")
        and other.get_subplotspec() is not None
        and other.get_subplotspec().get_topmost_subplotspec() == slot
        for other in ax.figure.axes
    )


def fit_footer_space(figure: Any, axes: list[Any], rows: int, *, footer: bool) -> None:
    """Fit the bottom margin and row gaps, which `BOTTOM` and `GAPS` size for the footer.

    Runs after a layout-only draw, so tick labels and titles have their final extents. Without
    the footer it only shrinks: where the text already needs more than the footer's room, that
    room stays. With the footer it only grows, except under a panel that keeps its footer and fit
    table inside its own slot.
    """
    choose = max if footer else min
    renderer = figure.canvas.get_renderer()
    boxes = [(ax.bbox, ax.get_tightbbox(renderer)) for ax in axes]
    below = max(
        0 if footer and holds_table(ax) else frame.y0 - tight.y0
        for ax, (frame, tight) in zip(axes, boxes, strict=True)
    )
    above = max(tight.y1 - frame.y1 for frame, tight in boxes)
    pad = TEXT_PAD_POINTS * figure.dpi / 72
    height = figure.bbox.height
    params = figure.subplotpars
    bottom = choose(params.bottom, (below + pad) / height)
    hspace = params.hspace
    if rows > 1:
        # hspace is the gap as a fraction of the mean axes height: span = rows*h + (rows-1)*gap.
        span = (params.top - bottom) * height
        gap = below + above + pad
        room = span - gap * (rows - 1)
        # A canvas too small for the text keeps the footer's gaps rather than a negative one.
        if room > 0:
            hspace = choose(hspace, gap * rows / room)
    if bottom < params.top:
        figure.subplots_adjust(bottom=bottom, hspace=hspace)


def place_footers(figure: Any, footers: list[tuple[Any, Any]], renderer: Any) -> bool:
    """Put the footers below the axis text, wrapped, when one would cover text or a fit table.

    Returns whether they moved. They move together: the rows resize with them, and a footer left
    at its default place, in axes units, would move with the rows.
    """
    points = renderer.points_to_pixels(1)
    rooms = []
    clear = not any((ax.get_gid() or "").startswith("fit-parameter-table-") for ax in figure.axes)
    for ax, footer in footers:
        starts = [other.bbox.x0 for other, _ in footers if other.bbox.x0 > ax.bbox.x1]
        rooms.append(min([*starts, figure.bbox.x1]) - ax.bbox.x0 - FOOTER_PAD_POINTS * points)
        # Places the axis title, which follows the tick labels only when it is laid out.
        ax.xaxis.get_tightbbox(renderer)
        names = [text for text in (*ax.get_xticklabels(), ax.xaxis.label) if text.get_text()]
        if (
            (legend := ax.get_legend())
            and legend.get_in_layout()
            and legend.get_window_extent(renderer).y1 < ax.bbox.y0
        ):
            names.append(legend)
        box = footer.get_window_extent(renderer)
        clear = (
            clear
            and box.width <= rooms[-1]
            and not any(box.overlaps(name.get_window_extent(renderer)) for name in names)
        )
    if clear:
        return False
    for (ax, footer), room in zip(footers, rooms, strict=True):
        footer.set_fontsize(SMALLEST_FOOTER_POINTS)
        font = footer.get_fontproperties()
        lines: list[str] = []
        for line in footer.get_text().split("\n"):
            row = ""
            for word in line.split(" "):
                longer = f"{row} {word}" if row else word
                measured = renderer.get_text_width_height_descent(longer, font, False)[0]
                if row and measured > room:
                    lines.append(row)
                    longer = word
                row = longer
            lines.append(row)
        footer.set_text("\n".join(lines))
        drop_footer(ax, footer, renderer)
    return True


def panel_rows(spec: FigureSpec) -> list[tuple[int, int]]:
    """The first and last layout row of each panel."""
    return [(row, row + tall - 1) for row, _, tall, _ in panel_cells(spec)]


def folded_tables(
    spec: FigureSpec, plan: dict[str, Any] | None, columns: int
) -> list[dict[str, Any]]:
    """A panel's fit tables as they are drawn over that many layout columns.

    Where a new figure is too narrow for four columns, a group's name stands once above its rows.
    """
    tables: list[dict[str, Any]] = (plan or {"panels": [{}]})["panels"][0].get(
        "parameterTables"
    ) or []
    if plan is None or "layout" not in plan["geometry"]:
        return tables
    points = figure_inches(spec)[0] * 72 / spec.layout.cols * columns
    folded = []
    for table in tables:
        rows = [table["columns"], *table["rows"]]
        width = sum(max(runs_em([("plain", row[i])]) for row in rows) for i in range(4))
        if width * SMALLEST_TABLE_POINTS + 2 * TABLE_PAD_POINTS <= points:
            folded.append(table)
            continue
        lines: list[list[str]] = []
        for group, *cells in table["rows"]:
            if [group, "", "", ""] not in lines:
                lines.append([group, "", "", ""])
            lines.append(["  " + cells[0], "", *cells[1:]])
        header = [table["columns"][1], "", *table["columns"][2:]]
        folded.append({**table, "columns": header, "rows": lines})
    return folded


def bracket_step(
    spec: FigureSpec, tall: int, count: int, step: float, share: float | None = None
) -> float:
    """How far apart the brackets of a new figure stand, so that a label fits between two.

    In drops of a bracket's feet. The height of the plot is not known yet: half its cell is taken.
    The stack is kept to two thirds of the plot, whatever its labels need. The brackets of a lying
    panel stand beside each other, along the `share` its cell has of the page's width.
    """
    width, height = (side * 72 for side in figure_inches(spec))
    cell = height * tall / spec.layout.rows
    along = cell if share is None else width * share
    label: float = (
        1.2 * min(NOTE["fontSize"], spec.font_size, max(6.0, 0.06 * cell)) + 2 * NOTE["labelGap"]
    )
    most = (0.65 / BRACKET_DROP - BRACKET_STEP) / max(1, count - 1)
    # The feet of the upper bracket reach down by one drop.
    return max(step, min(most, 1 + label / (0.5 * along * BRACKET_DROP)))


def added_heights(spec: FigureSpec, plans: list[dict[str, Any] | None]) -> list[float]:
    """Inches each layout row gains for fit tables drawn below its panels."""
    added = [0.0] * spec.layout.rows
    if spec.fit_table != "below":
        return added
    for (_, last), plan, cell in zip(panel_rows(spec), plans, panel_cells(spec), strict=True):
        rows = table_lines({"parameterTables": folded_tables(spec, plan, cell[3])})
        if rows:
            added[last] = max(added[last], (rows * ROW_POINTS + TABLE_PAD_POINTS) / 72)
    return added


def drawn_inches(spec: FigureSpec, plans: list[dict[str, Any] | None]) -> tuple[float, float]:
    """The figure's size with the fit tables it places below its panels."""
    width, height = figure_inches(spec)
    return width, height + sum(added_heights(spec, plans))


def extend_for_tables(
    figure: Any,
    spec: FigureSpec,
    axes: list[Any],
    plans: list[dict[str, Any] | None],
    tables: dict[int, Any],
    canvas: Any,
) -> None:
    """Make the figure taller and put each fit table under its panel.

    Runs on the finished layout and moves everything by whole inches, so the panels keep the size
    and spacing they have without a table.
    """
    added = added_heights(spec, plans)
    width, height = figure.get_size_inches()
    taller = height + sum(added)
    renderer = canvas.get_renderer()
    rows = panel_rows(spec)
    # Axis and lowest text of each panel, in inches from the old bottom edge.
    lowest = {i: axes[i].get_tightbbox(renderer).y0 / figure.dpi for i in tables}
    owners = {ax.get_subplotspec().get_topmost_subplotspec(): i for i, ax in enumerate(axes)}
    placed = []
    for ax in figure.axes:
        if ax in tables.values():
            continue
        # Colour bars and second axes move with the panel whose cell they share.
        first, last = rows[owners[ax.get_subplotspec().get_topmost_subplotspec()]]
        placed.append((ax, ax.get_position(), sum(added[last:]), sum(added[first:last])))
    title = figure._suptitle
    title.set_y(1 - (1 - title.get_position()[1]) * height / taller)
    figure.set_size_inches(width, taller)
    for ax, box, up, stretch in placed:
        ax.set_position(
            (
                box.x0,
                (box.y0 * height + up) / taller,
                box.width,
                (box.height * height + stretch) / taller,
            )
        )
    renderer = canvas.get_renderer()
    for i, table in tables.items():
        panel = plans[i]
        assert panel is not None
        size = table_lines(panel["panels"][0]) * ROW_POINTS / 72
        top = lowest[i] + sum(added[rows[i][1] :]) - TABLE_PAD_POINTS / 72
        box = axes[i].get_position()
        table.set_position((box.x0, (top - size) / taller, box.width, size / taller))
        fit_parameter_table(table, renderer)
        cells = [text for text in table.texts if text.get_gid()]
        for text in table.texts:
            if not text.get_gid():
                text.set_fontsize(cells[0].get_fontsize() + 1)


def controlled(panel: FigurePanel, dimension: str) -> bool:
    control = getattr(panel.axes, dimension).model_dump(by_alias=True)
    return bool(control != PLAIN_CONTROL)


def figure_inches(spec: FigureSpec) -> tuple[float, float]:
    """Resolve explicit dimensions, journal widths and the original cell-based sizes."""
    canvas = spec.canvas
    per_inch = MILLIMETRES_PER_INCH if canvas.unit == "mm" else 1.0
    if canvas.width is not None and canvas.height is not None:
        return (canvas.width / per_inch, canvas.height / per_inch)
    cell_width = CELL_INCHES[0] * spec.layout.cols
    cell_height = CELL_INCHES[1] * spec.layout.rows
    if canvas.size_preset in JOURNAL_WIDTH_MM:
        width = (
            canvas.width / per_inch
            if canvas.width is not None
            else JOURNAL_WIDTH_MM[canvas.size_preset] / MILLIMETRES_PER_INCH
        )
        height = (
            canvas.height / per_inch
            if canvas.height is not None
            else (width * cell_height / cell_width)
        )
        return width, height
    return cell_width, cell_height


def check_figure(spec: FigureSpec) -> None:
    """Refusals the figure alone decides, run before a revision is stored or drawn."""
    check_panel_count(len(spec.panels))
    check_raster_size(*figure_inches(spec), spec.canvas.dpi)
    if spec.palette.categorical not in PALETTES:
        raise PreparationError("figure-palette-unknown", "Choose a known figure palette.")
    if (spec.palette.sequential, spec.palette.diverging) != ("viridis", "blue_red"):
        raise PreparationError(
            "figure-palette-gradients",
            "Use viridis for the sequential palette and blue_red for the diverging palette.",
        )
    for dimension in ("x", "y"):
        if spec.axis_mode in {"shared_" + dimension, "shared_xy"} and any(
            controlled(panel, dimension) for panel in spec.panels
        ):
            raise PreparationError(
                "figure-shared-axis-control",
                f"A shared {dimension} axis cannot also take a scale, limits or ticks.",
                axis=dimension,
            )


def orientation(chart: dict[str, Any]) -> str | None:
    """Which way a chart is drawn. A header holds the spec itself, a source the whole result."""
    spec = chart.get("spec") or chart.get("scientific", {}).get("spec", {})
    return cast(str | None, spec.get("orientation"))


def seen_as(dimension: str, lying: bool) -> str:
    """What stands in x or y of a plan, as the axis of the page it is drawn on."""
    return {"x": "y", "y": "x"}[dimension] if lying else dimension


def check_shared(spec: FigureBoardSpec | FigureSpec, charts: list[dict[str, Any]]) -> None:
    """Panels share an axis only where it means the same in all of them and runs the same way.

    Each item is the first chart of a panel: its source or its cached header."""
    for dimension in ("x", "y"):
        if spec.axis_mode not in {"shared_" + dimension, "shared_xy"}:
            continue
        meanings = {
            json.dumps([chart[dimension + "Signature"], orientation(chart)], sort_keys=True)
            for chart in charts
        }
        if len(meanings) != 1:
            axis = seen_as(dimension, all(orientation(chart) for chart in charts))
            raise PreparationError(
                "figure-incompatible-axis",
                f"Shared {axis} axes require identical meanings, units and categories, "
                "and charts drawn the same way round.",
                axis=axis,
            )


def shared_zero(panels: list[dict[str, Any]]) -> dict[str, float] | None:
    """The one place of a dose of 0 on a shared log axis, left of every dose of every panel."""
    zeros = [zero for panel in panels if (zero := panel["axes"]["x"].get("zero"))]
    if zeros and (
        any(zero != zeros[0] for zero in zeros)
        or any(
            x <= zeros[0]["breakAt"]
            for panel in panels
            if not panel["axes"]["x"].get("zero")
            for mark in panel["marks"]
            for x in mark_values(mark, "x")
        )
    ):
        raise PreparationError(
            "figure-zero-dose",
            "Panels with a dose of 0 share X only where their lowest dose above 0 is the same.",
        )
    return zeros[0] if zeros else None


def is_lying(plan: dict[str, Any] | None) -> bool:
    return plan is not None and "orientation" in plan["panels"][0]


def check_layers(panels: list[list[dict[str, Any]]]) -> None:
    """Layers of one panel are research charts of one revision with the same axes, drawn the same
    way round.

    Each item is a chart's source or its cached header; both carry these keys.
    """
    for layers in panels:
        if len(layers) == 1:
            continue
        first = layers[0]
        for layer in layers:
            if layer["kind"] not in LAYERS:
                raise PreparationError(
                    "figure-layer-unplanned",
                    "A captured chart is drawn on its own; it cannot share a panel with layers.",
                )
            if "heat" in LAYERS[layer["kind"]].options:
                raise PreparationError(
                    "figure-layer-cells",
                    "A heat map covers the layers under it; give it a panel of its own.",
                )
            if layer["revisionId"] != first["revisionId"]:
                raise PreparationError(
                    "figure-layer-revision",
                    "Layers in one panel must show the same research revision.",
                )
            if (layer["xSignature"], layer["ySignature"], orientation(layer)) != (
                first["xSignature"],
                first["ySignature"],
                orientation(first),
            ):
                raise PreparationError(
                    "figure-layer-axis",
                    "Layers in one panel need the same axis meanings, units and categories.",
                )


def position_result_notes(
    panel: dict[str, Any], notes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Results stand under the top of the panel, one below the other; what names something in the
    data stays over it, and goes with it where the axes end before it."""

    def at(dimension: str, fraction: float) -> float:
        axis = panel["axes"][dimension]
        scale = axis["scale"]
        low, high = (axis_position(scale, edge) for edge in axis["domain"])
        return axis_value(scale, low + fraction * (high - low))

    axes, highest = panel["axes"], at("y", 0.95)
    named: list[dict[str, Any]] = []
    cut: list[float] = []
    ends = [axis_position(axes["x"]["scale"], edge) for edge in axes["x"]["domain"]]
    for note in notes:
        if "at" not in note or not inside(axes["x"], note["x"]):
            continue
        if note["y"] < min(axes["y"]["domain"]):
            continue
        y = note["y"]
        if y > highest:
            # Those cut off by the end of the axis are staggered where they would meet.
            place = axis_position(axes["x"]["scale"], note["x"]) / abs(ends[1] - ends[0])
            y = at("y", 0.95 - 0.06 * sum(abs(place - other) < 0.08 for other in cut))
            cut.append(place)
        named.append({**note, "y": y})
    results = [note for note in notes if "at" not in note]
    return named + [
        {**note, "x": at("x", 0.5), "y": at("y", 0.93 - 0.06 * i)} for i, note in enumerate(results)
    ]


def drawn_today(source: dict[str, Any]) -> bool:
    """Whether a chart is drawn with the layout rule of new drawings.

    One that lies or has its legend at the side always is.
    """
    if SURVIVAL.key in source:
        return True
    if COUNTS.key in source:
        return "layout" in source[COUNTS.key]["plan"]["geometry"]
    spec = source.get("scientific", {}).get("spec", {})
    return (
        spec.get("wording") == "plain"
        or orientation(source) is not None
        or spec.get("legend") == "right"
    )


def survival_plan(
    chart: dict[str, Any],
    styles: dict[str | None, dict[str, Any]],
    lines: dict[str | None, str],
) -> dict[str, Any]:
    """A survival chart's plan in the colours its groups have on the figure, and in gray with a
    line style for each."""
    body = dict(chart["plan"]["panels"][0])

    def styled(part: dict[str, Any], group: str) -> dict[str, Any]:
        if group not in styles:
            return part
        color = styles[group]["color"]
        shown = {**part, "color": (grayscale(color) if lines else color).lower()}
        if group in lines and part.get("kind") == "polyline":
            shown["lineStyle"] = lines[group]
        return shown

    body["marks"] = [styled(mark, mark["group"]) for mark in body["marks"]]
    body["legend"] = [styled(entry, entry["label"]) for entry in body["legend"]]
    risk = body["riskTable"]
    body["riskTable"] = {**risk, "rows": [styled(row, row["group"]) for row in risk["rows"]]}
    return {**chart["plan"], "panels": [body]}


def with_layout(plan: dict[str, Any], clear: bool) -> dict[str, Any]:
    """The plan with the layout rule of its figure, which holds for every panel.

    Its axes are its own: a shared scale changes them, and a captured chart's stay as stored.
    """
    geometry = {name: rule for name, rule in plan["geometry"].items() if name != "layout"}
    panels = [{**panel, "axes": copy.deepcopy(panel["axes"])} for panel in plan["panels"]]
    return {
        **plan,
        "geometry": {**geometry, **({"layout": LAYOUT} if clear else {})},
        "panels": panels,
    }


def panel_marks(panel: FigurePanel, charts: dict[str, Any]) -> list[BoundBracket]:
    """The brackets a panel takes over from a chart in it: from the lowest layer that has some,
    and none where the panel has a bracket on a result itself, so no comparison is marked twice."""
    if any(isinstance(note, BoundBracket) for note in panel.annotations):
        return []
    found = (chart_marks(chart, key) for key, chart in charts.items() if chart)
    return next((marks for marks in found if marks), [])


def panel_brackets(
    plan: dict[str, Any],
    panel: FigurePanel,
    charts: dict[str, Any],
    marks: list[BoundBracket],
    automatic: dict[int, float] | None = None,
    step: float | None = None,
) -> list[dict[str, Any]]:
    """The notes of the marks taken over, then those of the panel's annotations, which keep their
    place at the end and in `automatic`."""
    together = panel.model_copy(update={"annotations": [*panel.annotations, *marks]})
    step = step or (MARK_STEP if marks else BRACKET_STEP)
    notes = resolve_brackets(plan, together, charts, automatic, step)
    count = len(panel.annotations)
    return notes[count:] + notes[:count]


def adjusted(
    plan: dict[str, Any] | None,
    panel: FigurePanel,
    charts: dict[str, Any] | None = None,
    automatic: dict[int, float] | None = None,
    own: tuple[str, ...] = ("x", "y"),
    marks: list[BoundBracket] | None = None,
    step: float | None = None,
) -> dict[str, Any] | None:
    """The panel's plan with its axis controls, annotations and the marks taken over applied."""
    if not (controlled(panel, "x") or controlled(panel, "y") or panel.annotations or marks):
        return plan
    if plan is None:
        for annotation in panel.annotations:
            if isinstance(annotation, BoundBracket):
                comparison(annotation, charts or {})
        raise PreparationError(
            "figure-panel-unplanned", "This panel cannot take axis controls or annotations."
        )
    unadjusted = plan
    plan = apply_axis_controls(plan, [panel.axes.model_dump(by_alias=True)], saved=True)
    try:
        notes = (
            panel_brackets(plan, panel, charts or {}, marks or [], automatic, step)
            if marks or any(isinstance(note, BoundBracket) for note in panel.annotations)
            else [note.model_dump() for note in panel.annotations]
        )
    except PreparationError as error:
        if error.code != "annotation-outside":
            raise
        if step:
            # Within the limits chosen for this axis, brackets may have to stand closer.
            return adjusted(unadjusted, panel, charts, automatic, own, marks)
        # Those limits count for more than marks nobody placed here.
        if not marks:
            raise
        return adjusted(unadjusted, panel, charts, automatic, own)
    plotted = plan["panels"][0]
    generated = plotted.get("notes", [])
    # Result text is placed in the panel; the counts stay above their bars.
    if not shows_counts(plan):
        generated = position_result_notes(plotted, generated)
    return apply_notes(plan, [generated + notes], own=own)


def name_errors(plan: dict[str, Any], specs: list[dict[str, Any]]) -> bool:
    """Name the error bars of the charts that ask for it, in the last line under the plot.

    The rows and the page make room for what stands there; beside the axis they do not."""
    names = [
        error_label(spec["summary"], spec["locale"])
        for spec in specs
        if spec.get("errorLabel") == "below_axis"
    ]
    lines = list(dict.fromkeys(name for name in names if name))
    axis = axis_below(plan["panels"][0])
    axis["title"] = "\n".join([line for line in (axis["title"], *lines) if line])
    return bool(lines)


def figure_elements(
    figure: Any,
    axes: list[Any],
    legends: list[Any],
    spec: FigureSpec,
    plans: list[dict[str, Any] | None],
    journal_labels: set[Any],
    renderer: Any,
    tables: dict[int, Any],
) -> list[dict[str, Any]]:
    """Where each editable part is drawn: `box` is left, top, width and height as fractions of
    the figure. `index` is a note's place in the panel's annotations."""
    from matplotlib.axis import Axis

    width, height = figure.bbox.width, figure.bbox.height
    elements: list[dict[str, Any]] = []

    def add(
        kind: str, artists: list[Any], panel: str | None = None, index: int | None = None
    ) -> None:
        # An axis is its title with its tick labels.
        boxes: list[Any] = [
            artist.get_tightbbox(renderer)
            if isinstance(artist, Axis)
            else artist.get_window_extent(renderer)
            for artist in artists
        ]
        boxes = [box for box in boxes if box is not None]
        if not boxes:
            return
        x0, x1 = (min(b.x0 for b in boxes) / width, max(b.x1 for b in boxes) / width)
        y0, y1 = (min(b.y0 for b in boxes) / height, max(b.y1 for b in boxes) / height)
        x0, x1, y0, y1 = (float(min(1.0, max(0.0, edge))) for edge in (x0, x1, y0, y1))
        elements.append(
            {"kind": kind, "panel": panel, "index": index, "box": [x0, 1 - y1, x1 - x0, y1 - y0]}
        )

    def words(*texts: Any) -> list[Any]:
        return [text for text in texts if text.get_text()]

    add("title", words(figure._suptitle))
    for i, (ax, placed, plan, legend) in enumerate(
        zip(axes, spec.panels, plans, legends, strict=True)
    ):
        add("panel", [ax.patch], placed.label)
        add("panelTitle", words(ax.title), placed.label)
        add("panelLabel", [text for text in journal_labels if text.axes is ax], placed.label)
        names = [text for text in ax.texts if text.get_gid() == CONDITION_NAMES]
        if (table := tables.get(i)) and (table.get_gid() or "").startswith(RISK_TABLE):
            # The numbers at risk follow the ticks of the time axis.
            names += table.texts
        groups, values = (ax.yaxis, ax.xaxis) if is_lying(plan) else (ax.xaxis, ax.yaxis)
        add("xAxis", [groups, *names], placed.label)
        add("yAxis", [values], placed.label)
        if legend is not None:
            add("legend", [legend], placed.label)
        # Results and counts that a chart draws itself come before the panel's own annotations.
        drawn = (plan or {"panels": [{}]})["panels"][0].get("notes", [])
        generated = len(drawn) - len(placed.annotations)
        for index in range(len(placed.annotations)):
            name = f"{NOTE_LABEL}{generated + index}"
            parts = [artist for artist in ax.get_children() if artist.get_label() == name]
            add("note", parts, placed.label, index)
    return elements


#: By result: what its plan was built with, and the plan.
KnownPlans = dict[str, tuple[str, dict[str, Any]]]


def known_plan(
    known: KnownPlans, science: dict[str, Any], options: dict[str, Any]
) -> dict[str, Any]:
    """The result's plan, built only if it or the options changed since the last draft."""
    result, built_with = science["resultSha256"], repr((science["spec"], options))
    if result not in known or known[result][0] != built_with:
        known[result] = (built_with, build_research_plan(science, **options))
    plan = known[result][1]
    # Drawing changes titles, axes and styles, never the positions, which are most of a plan.
    positions = {
        id(value): value
        for panel in plan["panels"]
        for mark in panel["marks"]
        for value in mark.values()
        if isinstance(value, list)
    }
    return copy.deepcopy(plan, positions)


@dataclass(frozen=True)
class Colours:
    """The colours and line styles of a board, by group."""

    palette: Any
    use_grayscale: bool
    use_okabe_ito: bool
    resolved_styles: dict[str | None, dict[str, Any]] | None
    monochrome_lines: dict[str | None, str]
    colors: dict[Any, str]
    factor_colors: dict[str, str]


@dataclass
class Drawing:
    """One board while it is drawn: what was asked for, and what the steps so far have made."""

    sources: list[dict[str, Any]]
    board: FigureBoardSpec | FigureSpec
    spec: FigureSpec
    layered: list[list[dict[str, Any]]]
    cancellation: CancelToken | None
    known_plans: KnownPlans | None
    figure: Any
    grid: Any
    axes: list[Any]
    colours: Colours
    stacks: list[Any]
    #: The dimensions whose scale belongs to each panel alone.
    own: tuple[str, ...]
    #: A figure with a new chart in it is a new one: figures saved before have none.
    clear: bool
    plans: list[dict[str, Any] | None]
    #: Text x values sit at numeric positions, so hit targets need the same mapping.
    x_positions: list[dict[str, float]]
    automatic: list[dict[int, float]]
    steps: list[float | None]
    shared_brackets: dict[int, tuple[dict[str, Any], list[BoundBracket], list[dict[str, Any]]]] = (
        field(default_factory=dict)
    )
    journal_labels: set[Any] = field(default_factory=set)
    tables: dict[int, Any] = field(default_factory=dict)
    without_table: list[Any] = field(default_factory=list)
    footers: list[tuple[Any, Any]] = field(default_factory=list)
    named_errors: bool = False
    font_info: tuple[Any, ...] | None = None

    def check(self) -> None:
        if self.cancellation is not None:
            self.cancellation.check()


def board_colours(
    board: FigureBoardSpec | FigureSpec,
    spec: FigureSpec,
    sources: list[dict[str, Any]],
    layered: list[list[dict[str, Any]]],
) -> Colours:
    """One colour per group, or per factor level, for all panels."""
    use_grayscale = spec.canvas.grayscale or spec.palette.categorical == "grayscale"
    palette = PALETTES["grayscale" if use_grayscale else spec.palette.categorical]
    use_okabe_ito = not use_grayscale and spec.palette.categorical == "okabe_ito"
    resolved_styles = (
        figure_category_styles(layered, palette, use_palette=use_okabe_ito, grayscale=use_grayscale)
        if isinstance(board, FigureSpec)
        else None
    )
    monochrome_lines = {
        label: ("dashed", "dashdot", "dotted", "solid")[i % 4]
        for i, label in enumerate(resolved_styles or {})
    }
    if use_okabe_ito:
        labels = list(
            dict.fromkeys(
                label
                for stack in layered
                for source in stack
                if (science := source.get("scientific")) is not None
                for label in science.get("factorLevels", [g["label"] for g in science["groups"]])
            )
        )
    else:
        labels = sorted(
            {g["label"] for s in sources if "scientific" in s for g in s["scientific"]["groups"]},
            key=lambda x: (x is not None, x or ""),
        )
    colors = {label: palette[i % len(palette)] for i, label in enumerate(labels)}
    # Use one colour per factor level across the board, starting with the first layer's styles.
    factor_colors: dict[str, str] = {}
    used_factor_colors: set[str] = set()
    if not use_grayscale and not use_okabe_ito:
        for stack in layered:
            for source in stack:
                science = source.get("scientific", {})
                if "factorLevels" not in science:
                    continue
                for style in science["spec"]["categoryStyles"]:
                    label, color = style["group"], style["color"].lower()
                    if label in factor_colors:
                        continue
                    if color in used_factor_colors:
                        color = next((c for c in palette if c not in used_factor_colors), color)
                    factor_colors[label] = color
                    used_factor_colors.add(color)
    return Colours(
        palette,
        use_grayscale,
        use_okabe_ito,
        resolved_styles,
        monochrome_lines,
        colors,
        factor_colors,
    )


def start_drawing(
    board: FigureBoardSpec | FigureSpec,
    spec: FigureSpec,
    sources: list[dict[str, Any]],
    layered: list[list[dict[str, Any]]],
    *,
    draft: bool,
    cancellation: CancelToken | None,
    known_plans: KnownPlans | None,
) -> Drawing:
    """The empty figure with its panels, colours and nothing drawn."""
    from matplotlib.figure import Figure

    count, canvas = len(sources), spec.canvas
    dpi = min(canvas.dpi, DRAFT_PIXELS / figure_inches(spec)[0]) if draft else canvas.dpi
    figure = Figure(figsize=figure_inches(spec), dpi=dpi)
    grid = figure.add_gridspec(
        spec.layout.rows,
        spec.layout.cols,
        width_ratios=spec.layout.column_ratios,
        height_ratios=spec.layout.row_ratios,
    )
    axes = [
        figure.add_subplot(grid[row : row + tall, column : column + wide])
        for row, column, tall, wide in panel_cells(spec)
    ]
    shared = {"shared_x": ("x",), "shared_y": ("y",), "shared_xy": ("x", "y")}.get(
        spec.axis_mode, ()
    )
    own = tuple(dimension for dimension in ("x", "y") if dimension not in shared)
    return Drawing(
        sources=sources,
        board=board,
        spec=spec,
        layered=layered,
        cancellation=cancellation,
        known_plans=known_plans,
        figure=figure,
        grid=grid,
        axes=axes,
        colours=board_colours(board, spec, sources, layered),
        stacks=layer_ids(spec),
        own=own,
        # Only this layout has room for the notes of charts, also of older ones.
        clear=any(
            drawn_today(source) or (spec.chart_notes and "scientific" in source)
            for stack in layered
            for source in stack
        ),
        plans=[None] * count,
        x_positions=[{} for _ in range(count)],
        automatic=[{} for _ in range(count)],
        steps=[None] * count,
    )


def draw_research_panel(drawing: Drawing, i: int, charts: dict[str, Any]) -> None:
    """A research chart with the layers over it."""
    ax, placed = drawing.axes[i], drawing.spec.panels[i]
    marks = panel_marks(placed, charts)
    has_bound = bool(marks) or any(isinstance(note, BoundBracket) for note in placed.annotations)
    layer_plans = []
    for layer in drawing.layered[i]:
        science = layer["scientific"]
        group_colors = (
            drawing.colours.factor_colors if "factorLevels" in science else drawing.colours.colors
        )
        if drawing.colours.use_okabe_ito and drawing.colours.resolved_styles is None:
            # Recolour frozen chart styles for this figure while retaining markers.
            chart = science["spec"]
            science = {
                **science,
                "spec": {
                    **chart,
                    "categoryStyles": [
                        {**style, "color": drawing.colours.colors[style["group"]]}
                        for style in chart["categoryStyles"]
                    ],
                },
            }
            group_colors = drawing.colours.colors
        options: dict[str, Any] = {
            "group_colors": group_colors,
            "resolved_styles": drawing.colours.resolved_styles,
            "use_grayscale": drawing.colours.use_grayscale,
            "point_rendering": drawing.spec.point_rendering,
            "category_counts": drawing.spec.category_counts,
            "legacy_category_labels": isinstance(drawing.board, FigureBoardSpec),
        }
        layer_plans.append(
            build_research_plan(science, **options)
            if drawing.known_plans is None
            else known_plan(drawing.known_plans, science, options)
        )
        if drawing.colours.use_grayscale and drawing.colours.resolved_styles is not None:
            line_groups = [group["label"] for group in science["groups"]]
            for mark in layer_plans[-1]["panels"][0]["marks"]:
                name, _, index = mark["id"].partition(":")
                if mark["kind"] == "polyline" and name in {"xy-fit", "xy-mean"}:
                    mark["lineStyle"] = drawing.colours.monochrome_lines[line_groups[int(index)]]
    planned = with_layout(merge_layers(layer_plans), drawing.clear)
    if drawing.clear and has_bound:
        stacked = len(marks) + len(placed.annotations)
        base = MARK_STEP if marks else BRACKET_STEP
        drawing.steps[i] = bracket_step(
            drawing.spec,
            panel_cells(drawing.spec)[i][2],
            stacked,
            base,
            width_share(ax) if is_lying(planned) else None,
        )
    drawn = adjusted(
        planned, placed, charts, drawing.automatic[i], drawing.own, marks, drawing.steps[i]
    )
    assert drawn is not None
    charted = [layer["scientific"]["spec"] for layer in drawing.layered[i]]
    # The notes of a chart name them too.
    named = not drawing.spec.chart_notes and name_errors(drawn, charted)
    drawing.named_errors = drawing.named_errors or named
    drawing.plans[i] = drawn
    if (drawing.clear or drawing.spec.fit_table != "panel") and "parameterTables" in drawn[
        "panels"
    ][0]:
        body = dict(drawn["panels"][0])
        fitted = body.pop("parameterTables")
        drawn = {**drawn, "panels": [body]}
        drawing.without_table.append(ax)
        if drawing.spec.fit_table == "none":
            drawing.plans[i] = drawn
        else:
            drawing.tables[i] = drawing.figure.add_axes((0, 0, 1, 0.1))
            if drawing.clear:
                fitted = folded_tables(
                    drawing.spec, drawing.plans[i], panel_cells(drawing.spec)[i][3]
                )
            draw_parameter_tables(drawing.tables[i], fitted, measured=True)
    if has_bound and drawing.spec.axis_mode in {"shared_y", "shared_xy"}:
        generated = planned["panels"][0].get("notes", [])
        drawing.shared_brackets[i] = (charts, marks, generated)
        drawn = {**drawn, "panels": [{**drawn["panels"][0], "notes": []}]}
    draw_plan(
        drawn,
        target_figure=drawing.figure,
        target_axis=ax,
        styled_legend=drawing.colours.resolved_styles is not None,
    )
    if named:
        ax.set_xlabel(axis_below(drawn["panels"][0])["title"], labelpad=1)


def draw_count_panel(drawing: Drawing, i: int, charts: dict[str, Any]) -> None:
    """A chart of counts."""
    panel, ax, placed = drawing.sources[i], drawing.axes[i], drawing.spec.panels[i]
    counted = panel[COUNTS.key]["plan"]
    body = dict(counted["panels"][0])
    # A chart with its own palette keeps it until the figure names another one.
    if drawing.colours.palette is not COLORS or "palette" not in panel[COUNTS.key]["request"]:
        for part in ("marks", "legend"):
            body[part] = [
                {**item, "color": drawing.colours.palette[j % len(drawing.colours.palette)]}
                for j, item in enumerate(body[part])
            ]
    counted = with_layout({**counted, "panels": [body]}, drawing.clear)
    drawing.plans[i] = adjusted(counted, placed, charts, own=drawing.own)
    draw_plan(
        cast(dict[str, Any], drawing.plans[i]),
        target_figure=drawing.figure,
        target_axis=ax,
        styled_legend=drawing.colours.resolved_styles is not None,
    )


def draw_survival_panel(drawing: Drawing, i: int, charts: dict[str, Any]) -> None:
    """A survival chart; its table comes when the time axis is final."""
    panel, ax, placed = drawing.sources[i], drawing.axes[i], drawing.spec.panels[i]
    survival = panel[SURVIVAL.key]
    styles = drawing.colours.resolved_styles or {}
    if drawing.colours.resolved_styles is None and drawing.colours.palette is not COLORS:
        styles = {
            curve["group"]: {"color": drawing.colours.palette[j % len(drawing.colours.palette)]}
            for j, curve in enumerate(survival["analysis"]["curves"])
        }
    planned = survival_plan(
        survival, styles, drawing.colours.monochrome_lines if drawing.colours.use_grayscale else {}
    )
    drawn = adjusted(with_layout(planned, drawing.clear), placed, charts, own=drawing.own)
    assert drawn is not None
    drawing.plans[i] = drawn
    drawing.tables[i] = drawing.figure.add_axes((0, 0, 1, 0.1))
    # What stands at a time is drawn once the time axis is final, shared or not.
    draw_plan(
        {**drawn, "panels": [{**drawn["panels"][0], "notes": []}]},
        target_figure=drawing.figure,
        target_axis=ax,
        styled_legend=drawing.colours.resolved_styles is not None,
    )


def draw_classic_panel(drawing: Drawing, i: int, charts: dict[str, Any]) -> None:
    """A chart of the classic flow."""
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D

    panel, ax, placed = drawing.sources[i], drawing.axes[i], drawing.spec.panels[i]
    chart = ChartSpec.model_validate(panel["legacySpec"])
    chart.export_settings.font_size = drawing.spec.font_size
    chart.export_settings.grayscale_preview = drawing.colours.use_grayscale
    for j, series in enumerate(chart.series):
        series.color = drawing.colours.palette[j % len(drawing.colours.palette)]
    frame = pd.DataFrame(**panel["frame"])
    series_colors = None if drawing.colours.use_grayscale else panel.get("seriesColors")
    if drawing.colours.use_okabe_ito:
        series_colors = {
            series["label"]: drawing.colours.palette[j % len(drawing.colours.palette)]
            for j, series in enumerate(panel["analysis"]["series"])
        }
    planned_rows = frame_rows(panel, chart, frame)
    # The board stores the reduced plan; its exports draw every row.
    stored = build_classic_plan(
        chart,
        panel["analysis"],
        rows=planned_rows,
        detail="preview",
        series_colors=series_colors,
    )
    full = build_classic_plan(
        chart, panel["analysis"], rows=planned_rows, series_colors=series_colors
    )
    if stored is not None and full is not None:
        stored["rendering"] = full["rendering"] = {
            "pointRendering": drawing.spec.point_rendering,
            "rasterizePoints": rasterize_points(drawing.spec.point_rendering, len(panel["rows"])),
        }
    stored, full = (
        adjusted(stored, placed, charts, own=drawing.own),
        adjusted(full, placed, charts, own=drawing.own),
    )
    drawing.plans[i] = stored
    # The marks of a line or scatter chart name their category. Those of a box chart
    # or a heatmap state its place, which can read like the name of another.
    if (
        panel["kind"] in {"line", "scatter"}
        and stored is not None
        and stored["panels"][0]["axes"]["x"]["scale"] == "category"
    ):
        points = planned_rows or [a["points"] for a in panel["analysis"]["series"]]
        names = [str(p["x"]) for row in points for p in row if p["x"] is not None]
        drawing.x_positions[i] = {x: float(n) for n, x in enumerate(dict.fromkeys(names))}
    legacy_render(
        frame,
        chart,
        _target_figure=drawing.figure,
        _target_axes=[ax],
        _frozen_analysis=panel["analysis"],
        _series_colors=series_colors,
        _plan=full,
        cancellation=drawing.cancellation,
    )
    # Dense legacy line/scatter data artists share the same 300 dpi policy.
    if panel["kind"] in {"line", "scatter"} and rasterize_points(
        drawing.spec.point_rendering, len(panel["rows"])
    ):
        for artist in ax.get_children():
            if isinstance(artist, (Line2D, PathCollection)):
                artist.set_rasterized(True)


def panel_footer(drawing: Drawing, i: int) -> str:
    """What stands under a panel, and in its plan, about its rows and methods."""
    panel = drawing.sources[i]
    footer = f"Input rows={len(panel['rows'])}; revision={panel['revisionId'][:16]}"
    if "scientific" in panel:
        data = panel["scientific"]
        units = {r.get("experimentalUnit") for r in panel["rows"]}
        count_text = "?" if None in units else str(len(units))
        footer += f"\nIndependent units={count_text}; excluded={len(data['excluded'])}"
        # Every layer's method is disclosed, the panel's own chart first.
        methods: list[str] = []
        for layer in [panel, *drawing.layered[i]]:
            chart = layer["scientific"]["spec"]
            note = LAYERS[chart["kind"]].footer_note
            if note:
                methods.append(note)
            if chart["summary"] != "none":
                methods.append(
                    f"{summary_label(chart['summary'], chart['locale'])} "
                    f"of {chart['summaryUnit']}; declared repeat means."
                )
            methods += xy.notices(layer["scientific"], chart["locale"] == "zh")
        footer += "".join("\n" + line for line in dict.fromkeys(methods))
    elif table := table_chart(panel):
        footer += "\n" + "\n".join([table.footer(panel), *panel[table.key]["plan"]["disclosures"]])
    else:
        legacy_spec = panel["legacySpec"]
        if legacy_spec["fitting"]["model"] != "none":
            method = legacy_spec["fitting"]
            footer += f"\nFit: {method['model']}; {method['fitMethod']}; {method['intervalKind']}"
            footer += "\nAssumes representative complete observations; no multiplicity correction."
        if legacy_spec["uncertainty"]["mode"] != "none":
            footer += f"\nUncertainty: {legacy_spec['uncertainty']['mode']}"
    return footer


def draw_panels(drawing: Drawing) -> None:
    """Every panel by the flow its chart comes from, then its heading, grid, legend and footer."""
    panel_labels = [panel.label for panel in drawing.spec.panels]
    for i, (panel, ax) in enumerate(zip(drawing.sources, drawing.axes, strict=True)):
        drawing.check()
        placed = drawing.spec.panels[i]
        charts = {
            key: source.get("scientific")
            for key, source in zip(drawing.stacks[i], drawing.layered[i], strict=True)
        }
        if "scientific" in panel:
            draw_research_panel(drawing, i, charts)
        elif COUNTS.key in panel:
            draw_count_panel(drawing, i, charts)
        elif SURVIVAL.key in panel:
            draw_survival_panel(drawing, i, charts)
        else:
            draw_classic_panel(drawing, i, charts)
        plain = panel.get("scientific", {}).get("spec", {}).get("wording") == "plain"
        title = drawing.spec.panels[i].title or panel["title"] or ("" if plain else panel["kind"])
        heading = panel_heading(drawing.spec, i, title)
        ax.set_title(heading, fontsize=drawing.spec.font_size + 1)
        if drawing.spec.layout.label_style == "journal":
            label = styled_label(drawing.spec, i)
            assert label is not None
            drawing.journal_labels.add(
                ax.annotate(
                    label,
                    (0, 1),
                    xycoords="axes fraction",
                    xytext=(0, PANEL_LABEL_PAD_POINTS),
                    textcoords="offset points",
                    annotation_clip=False,
                    ha="left",
                    va="bottom",
                    fontsize=drawing.spec.font_size + 1,
                    fontweight="bold",
                )
            )
        ax.tick_params(labelsize=drawing.spec.font_size)
        ax.xaxis.label.set_fontsize(drawing.spec.font_size)
        ax.yaxis.label.set_fontsize(drawing.spec.font_size)
        footer = panel_footer(drawing, i).split("\n")
        plan = drawing.plans[i]
        # Until here a plan has the notes of the charts in it, as their own figures draw them.
        notes = list(plan["disclosures"]) if drawing.spec.chart_notes and plan is not None else []
        # A count and a survival chart state theirs about the source too.
        footer = [line for line in footer if line not in notes]
        # Lines over the cells of a heat map would change their colours; a captured one keeps them.
        cells = (
            plan is not None
            and "layout" in plan["geometry"]
            and any(mark["kind"] == "mesh" for mark in plan["panels"][0]["marks"])
        )
        lines = drawing.spec.grid_visible and not cells
        if lines:
            ax.grid(True, alpha=0.2)
        else:
            ax.grid(False)
        if plan is not None:
            plan["panels"][0] |= {"id": panel_labels[i], "title": heading}
            plan["disclosures"] = notes + footer
            for name in ("x", "y"):
                plan["panels"][0]["axes"][name]["grid"] = lines
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_fontsize(drawing.spec.font_size)
            legend.set_in_layout(placed.legend_at is None)
        if below := notes + footer * drawing.spec.provenance_on_figure:
            drawing.footers.append(
                (
                    ax,
                    ax.text(
                        0,
                        -0.25,
                        "\n".join(below),
                        va="top",
                        transform=ax.transAxes,
                        fontsize=min(8, max(6, drawing.spec.font_size - 2)),
                    ),
                )
            )


def share_axes(drawing: Drawing) -> None:
    """Give the panels the common scale the figure asks for."""
    check_shared(drawing.spec, drawing.sources)
    for dimension in ["x", "y"]:
        if drawing.spec.axis_mode not in {"shared_" + dimension, "shared_xy"}:
            continue
        # The same for all panels that share an axis.
        side = seen_as(dimension, is_lying(drawing.plans[0]))
        getter = "get_" + side + "lim"
        setter = "set_" + side + "lim"
        limits = [getattr(ax, getter)() for ax in drawing.axes]
        if dimension == "x" and (
            zero := shared_zero([plan["panels"][0] for plan in drawing.plans if plan is not None])
        ):
            for ax, plan in zip(drawing.axes, drawing.plans, strict=True):
                if plan is not None and "zero" not in plan["panels"][0]["axes"]["x"]:
                    # A panel without a dose of 0 shows the same axis.
                    plan["panels"][0]["axes"]["x"]["zero"] = zero
                    draw_break(ax, plan["panels"][0]["axes"]["x"])
        # Heatmaps use reversed y limits; preserve orientation as well as the domain.
        low, high = min(min(v) for v in limits), max(max(v) for v in limits)
        reverse = limits[0][0] > limits[0][1]
        if dimension == "y" and drawing.shared_brackets:
            # The added height depends on the shared scale. Find the largest required
            # domain before fixing each panel's bracket positions on the common axis.
            required = [high]
            for index, (charts, marks, _) in drawing.shared_brackets.items():
                plan = drawing.plans[index]
                assert plan is not None
                merge_axis(plan, "y", low, high)
                panel_brackets(
                    plan, drawing.spec.panels[index], charts, marks, None, drawing.steps[index]
                )
                required.append(plan["panels"][0]["axes"]["y"]["domain"][1])
            high = max(required)
        for ax, plan in zip(drawing.axes, drawing.plans, strict=True):
            if plan is not None:
                axis = merge_axis(plan, dimension, low, high)
                if reverse:
                    axis["domain"] = [high, low]
                if axis["scale"] in {"linear", "log10"}:
                    getattr(ax, f"set_{side}ticks")(
                        [tick["value"] for tick in axis["ticks"]],
                        [tick["label"] for tick in axis["ticks"]],
                    )
                for note in plan["panels"][0].get("notes", []):
                    check_note(note, plan["panels"][0]["axes"], (dimension,))
            getattr(ax, setter)((high, low) if reverse else (low, high))


def place_notes(drawing: Drawing) -> None:
    """The brackets, results and tables that wait for the final axes."""
    panel_labels = [panel.label for panel in drawing.spec.panels]
    for index, (charts, marks, generated) in drawing.shared_brackets.items():
        plan = drawing.plans[index]
        assert plan is not None
        notes = panel_brackets(
            plan,
            drawing.spec.panels[index],
            charts,
            marks,
            drawing.automatic[index],
            drawing.steps[index],
        )
        generated = position_result_notes(plan["panels"][0], generated)
        plan = apply_notes(plan, [generated + notes])
        drawing.plans[index] = plan
        panel = plan["panels"][0]
        on: Any = TurnedAxes(drawing.axes[index]) if is_lying(plan) else drawing.axes[index]
        draw_notes(on, panel["notes"], layer_lift(panel["marks"]))
    for i, table in drawing.tables.items():
        if (survival := drawing.sources[i].get(SURVIVAL.key)) is None:
            continue
        plan = drawing.plans[i]
        assert plan is not None
        panel, asked = plan["panels"][0], len(drawing.spec.panels[i].annotations)
        follow_axes(panel, survival["analysis"]["curves"])
        ticks = panel["axes"]["y"]["ticks"]
        drawing.axes[i].set_yticks([t["value"] for t in ticks], [t["label"] for t in ticks])
        notes = panel.get("notes", [])
        results = position_result_notes(panel, notes[: len(notes) - asked])
        panel["notes"] = results + notes[len(notes) - asked :]
        draw_notes(drawing.axes[i], panel["notes"], layer_lift(panel["marks"]))
        draw_risk_table(table, panel)
        table.set_gid(f"{RISK_TABLE}-{panel_labels[i]}")


def set_fonts(drawing: Drawing) -> None:
    """The chosen font for every text, with one that has Chinese where it is needed."""
    from matplotlib.text import Text

    texts = drawing.figure.findobj(Text)
    drawing.font_info = (
        _cjk_font_info() if any(_contains_cjk(t.get_text()) for t in texts) else None
    )
    if any(_contains_cjk(t.get_text()) for t in texts) and drawing.font_info is None:
        raise PreparationError("chart-cjk-font", "A CJK font is required for Chinese labels.")
    *chosen, generic = FONT_FAMILIES[drawing.spec.font_family]
    for text in texts:
        prepare_label(text)
        if (
            drawing.font_info
            and drawing.spec.font_family == DEFAULT_FONT
            and text not in drawing.journal_labels
            and isinstance(drawing.board, FigureBoardSpec)
        ):
            # The bundled CJK file draws every text, as before the choice existed; the family
            # name lets SVG text find the glyphs embed_svg_font adds.
            text.set_fontproperties(
                cjk_font_properties(drawing.font_info, generic, text.get_fontsize())
            )
        else:
            # A chosen font draws what it can; Chinese glyphs fall back to the CJK font.
            text.set_fontfamily(
                [*chosen, *([drawing.font_info[0]] if drawing.font_info else []), generic]
            )


def lay_out(drawing: Drawing, agg: Any) -> None:
    """Margins, fonts and the places of what stands around the plots."""
    rows = drawing.spec.layout.rows
    drawing.figure.suptitle(drawing.spec.title, fontsize=drawing.spec.font_size + 3)
    top, bottom = 0.88, BOTTOM.get(rows, 0.09)
    if drawing.journal_labels:
        # A short row of journal panels needs room above the axes for the fixed-size text.
        label_space = (drawing.spec.font_size + 1 + PANEL_LABEL_PAD_POINTS) / (
            drawing.figure.get_figheight() * 72
        )
        top = min(top, max(bottom + 0.10, 1 - label_space))
    drawing.figure.subplots_adjust(
        left=0.10,
        right=0.94,
        top=top,
        bottom=bottom,
        wspace=GAPS[0] * (drawing.spec.layout.gutter / PLAIN_GUTTER),
        hspace=GAPS[1] * (drawing.spec.layout.gutter / PLAIN_GUTTER),
    )
    set_fonts(drawing)
    letters = {text.axes: text for text in drawing.journal_labels}
    # Tight bounds resolve the axes' layout without visiting every data artist.
    # Keep the established layout pass for mixed and v1 boards.
    if not isinstance(drawing.board, FigureSpec) or any(
        "scientific" not in s for s in drawing.sources
    ):
        drawing.figure.draw_without_rendering()
    footers = dict(drawing.footers)
    if drawing.clear:
        if drawing.spec.fit_table == "below":
            drawing.figure.set_size_inches(*drawn_inches(drawing.spec, drawing.plans))
        panels = [
            BoardPanel(
                ax=ax,
                plan=plan,
                columns=(column, column + wide - 1),
                rows=(row, row + tall - 1),
                letter=letters.get(ax),
                footer=footers.get(ax),
                table=drawing.tables.get(i),
                table_below=drawing.spec.fit_table == "below"
                and "scientific" in drawing.sources[i],
                title=ax.get_title(),
                below=footers[ax].get_text() if ax in footers else "",
                notes=drawing.spec.chart_notes,
                results=len(plan["panels"][0].get("notes", []) if plan else [])
                - len(drawing.spec.panels[i].annotations),
            )
            for i, (ax, plan, (row, column, tall, wide)) in enumerate(
                zip(drawing.axes, drawing.plans, panel_cells(drawing.spec), strict=True)
            )
        ]
        if drawing.spec.chart_notes and drawing.spec.canvas.height is None:
            # Nobody chose the height: the notes take none of it from the plots.
            width, height = drawing.figure.get_size_inches()
            more = height_of_notes(panels, drawing.spec.font_size, agg.get_renderer())
            drawing.figure.set_size_inches(width, height + more)
        lay_out_board(
            drawing.figure,
            panels,
            drawing.spec.font_size,
            drawing.spec.layout.gutter / PLAIN_GUTTER,
            agg.get_renderer(),
        )
    elif not drawing.footers:
        fit_footer_space(drawing.figure, drawing.axes, rows, footer=False)
    if isinstance(drawing.board, FigureSpec) and not drawing.clear:
        lay_out_saved(drawing, agg.get_renderer())


def lay_out_saved(drawing: Drawing, renderer: Any) -> None:
    """The layout of figures saved before new ones had their own, which they keep."""
    rows = drawing.spec.layout.rows
    below_legend = False
    for ax, plan in zip(drawing.axes, drawing.plans, strict=True):
        if plan is None:
            continue
        panel = plan["panels"][0]
        if panel["axes"]["x"]["scale"] == "category":
            wrap_categories(ax, renderer)
            for text in ax.get_xticklabels():
                prepare_label(text)
        if shows_counts(plan):
            fit_counts(ax, panel, renderer)
        clear_bracket_title(ax, panel.get("notes", []), renderer)
        if shows_counts(plan):
            drop_legend(ax, renderer)
            below_legend = True
    if (drawing.footers and place_footers(drawing.figure, drawing.footers, renderer)) or (
        (below_legend or drawing.named_errors) and not drawing.footers
    ):
        fit_footer_space(drawing.figure, drawing.axes, rows, footer=True)
        for ax in drawing.axes:
            thin_y_ticks(ax, renderer)
    fit_text_margins(drawing.figure, drawing.axes)
    for ax, plan in zip(drawing.axes, drawing.plans, strict=True):
        if plan is not None:
            if shows_counts(plan):
                # The plot may be shorter by now, which lifts the counts towards the title.
                fit_counts(ax, plan["panels"][0], renderer)
                clear_bracket_title(ax, plan["panels"][0]["notes"], renderer)
                drop_legend(ax, renderer)
                fit_text_margins(drawing.figure, drawing.axes)
            wrap_results(ax, plan["panels"][0], renderer)
    for ax in drawing.without_table:
        fit_legend(ax, renderer)
    for extra in drawing.figure.axes:
        if extra not in drawing.tables.values() and (extra.get_gid() or "").startswith(
            "fit-parameter-table-"
        ):
            cell = extra.get_subplotspec()
            assert cell is not None
            slot = cell.get_topmost_subplotspec()
            parent = next(
                ax
                for ax in drawing.axes
                if (grid_cell := ax.get_subplotspec()) is not None
                and grid_cell.get_topmost_subplotspec() == slot
            )
            layout_fit_panel(parent, extra, renderer, dict(drawing.footers).get(parent))


def draft_image(
    drawing: Drawing, legends: list[Any], agg: Any
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """The figure as one PNG for the screen, with the places of its elements."""
    canvas = drawing.spec.canvas
    drawing.check()
    image = io.BytesIO()
    drawing.figure.savefig(
        image, format="png", facecolor=canvas.background, transparent=canvas.transparent
    )
    # After drawing, which places wrapped titles and the legend.
    renderer = agg.get_renderer()
    elements = figure_elements(
        drawing.figure,
        drawing.axes,
        legends,
        drawing.spec,
        drawing.plans,
        drawing.journal_labels,
        renderer,
        drawing.tables,
    )
    parts = movable_parts(
        drawing.figure,
        drawing.grid,
        drawing.axes,
        legends,
        drawing.spec,
        drawing.plans,
        drawing.automatic,
        tuple(drawing.figure.get_size_inches()) if drawing.clear else figure_inches(drawing.spec),
        renderer,
    )
    # An edge is found between what stands beside and below the plots, whatever it is of.
    turned = {
        panel.label
        for panel, plan in zip(drawing.spec.panels, drawing.plans, strict=True)
        if is_lying(plan)
    }
    sides = {"xAxis": "yAxis", "yAxis": "xAxis"}
    boxes = {
        (
            sides.get(e["kind"], e["kind"]) if e["panel"] in turned else e["kind"],
            e["panel"],
            e["index"],
        ): e["box"]
        for e in elements
    }
    elements += [
        {"kind": kind, "panel": panel, "index": index, "box": box}
        for (kind, panel, index), box in edge_elements(drawing.spec, boxes)
    ]
    for element in elements:
        movable = parts.get((element["kind"], element["panel"], element["index"]))
        element["reach"] = None if movable is None else list(movable.reach)
    width, height = (
        round(side) for side in (drawing.figure.bbox.width, drawing.figure.bbox.height)
    )
    drawing.figure.clear()
    return {"png": image.getvalue()}, {
        "width": width,
        "height": height,
        "elements": elements,
        "parts": parts,
    }


def record_scene(drawing: Drawing) -> dict[str, Any]:
    """Where the marks and axes of the finished figure stand, for the page."""
    panel_labels = [panel.label for panel in drawing.spec.panels]
    scene: dict[str, Any] = {
        "schemaVersion": 3,
        "labvizVersion": __version__,
        "panels": [],
        "marks": [],
        "rowSets": {},
        "exportRendering": {
            "requested": drawing.spec.point_rendering,
            "thresholdObservations": 20_000,
            "imageDpi": 300,
            "rasterPanels": [
                panel_labels[i]
                for i, panel in enumerate(drawing.sources)
                if rasterize_points(drawing.spec.point_rendering, len(panel["rows"]))
                and any(
                    layer["kind"] in {"line", "scatter"}
                    or ("scientific" in layer and layer["scientific"]["spec"]["showPoints"])
                    for layer in drawing.layered[i]
                )
            ],
            "fullSourceDataRetained": True,
        },
        "panelRowSets": {},
        "sampled": False,
    }
    # The drawing gives a plot of fixed proportions, a heatmap's, its place only when it is
    # drawn; the targets below are measured before that.
    for ax in drawing.axes:
        ax.apply_aspect()
    for i, (panel, ax) in enumerate(zip(drawing.sources, drawing.axes, strict=True)):
        label = panel_labels[i]
        limits = ax.get_xlim(), ax.get_ylim()
        if is_lying(drawing.plans[i]):
            limits = limits[::-1]
        scene["panels"].append(
            {
                "label": label,
                "xLimits": list(limits[0]),
                "yLimits": list(limits[1]),
                "xSignature": panel["xSignature"],
                "ySignature": panel["ySignature"],
                "planHash": (drawing.plans[i] or {}).get("planHash"),
                "observations": len(panel["rows"]),
            }
        )
        row_key = (
            "research:" + panel["revisionId"]
            if "scientific" in panel
            else "legacy:" + panel["resultSha256"]
        )
        scene["rowSets"].setdefault(row_key, panel["rows"])
        scene["panelRowSets"][label] = row_key
        raw = panel["marks"]
        plan = drawing.plans[i]
        zero = plan and plan["panels"][0]["axes"]["x"].get("zero")
        # Sample only point hit targets; retain every aggregate and all input/export values.
        point_indices = [j for j, m in enumerate(raw) if m["kind"] == "point"]
        stride = max(1, (len(point_indices) + 499) // 500)
        shown = set(point_indices[::stride])
        scene["sampled"] |= stride > 1 or panel["sampled"]
        for j, mark in enumerate(raw):
            if mark["kind"] == "point" and j not in shown:
                continue
            x, y = drawing.x_positions[i].get(str(mark["x"]), mark["x"]), mark["y"]
            if zero and x == 0:
                # A dose of 0 is drawn at a place of its own.
                x = zero["at"]
            if is_lying(drawing.plans[i]):
                x, y = y, x
            x, y = cast(Any, ax).convert_xunits(x), cast(Any, ax).convert_yunits(y)
            pixel = ax.transData.transform(
                (float(np.asarray(x).item()), float(np.asarray(y).item()))
            )
            normalized = drawing.figure.transFigure.inverted().transform(pixel)
            if not np.isfinite(normalized).all():
                # A value below 0 has no place on a log axis; only what is drawn can be pointed at.
                continue
            scene["marks"].append(
                {
                    **mark,
                    "id": f"{label}:{mark.get('sourceIndex', j)}",
                    "panel": label,
                    "cx": float(normalized[0]),
                    "cy": float(1 - normalized[1]),
                }
            )
    return scene


def write_files(drawing: Drawing, timings: dict[str, float] | None) -> dict[str, bytes]:
    """The figure as PNG, SVG and PDF."""
    from matplotlib import rc_context

    from .research_raster import freeze_raster_layers

    canvas = drawing.spec.canvas
    artifacts: dict[str, bytes] = {}
    with rc_context(VECTOR_TEXT):
        for kind in ["png", "svg", "pdf"]:
            drawing.check()
            format_started = perf_counter()
            if kind == "svg":
                # PNG retains its original direct Agg drawing; only vector containers
                # reuse the approved final-layout 300 dpi data layer.
                freeze_raster_layers(drawing.figure)
                if timings is not None:
                    timings["rasterPreparation"] = (perf_counter() - format_started) * 1000
                format_started = perf_counter()
                drawing.check()
            stream: Any = io.StringIO() if kind == "svg" else io.BytesIO()
            with cached_pdf_fonts(kind == "pdf" and isinstance(drawing.board, FigureSpec)):
                drawing.figure.savefig(
                    stream,
                    format=kind,
                    backend="module://labviz_api.research_svg_backend" if kind == "svg" else None,
                    facecolor=canvas.background,
                    transparent=canvas.transparent,
                )
            artifacts[kind] = (
                stream.getvalue().encode("utf-8") if kind == "svg" else stream.getvalue()
            )
            if timings is not None:
                timings[kind] = (perf_counter() - format_started) * 1000
    drawing.check()
    if drawing.font_info is not None:
        artifacts["svg"] = embed_cached_svg_font(
            artifacts["svg"], drawing.figure, drawing.font_info[1], drawing.font_info[0]
        )
    return artifacts


def render_board(
    sources: list[dict[str, Any]],
    board: FigureBoardSpec | FigureSpec,
    *,
    timings: dict[str, float] | None = None,
    tiff_dpi: int | None = None,
    layers: list[list[dict[str, Any]]] | None = None,
    cancellation: CancelToken | None = None,
    draft: bool = False,
    known_plans: KnownPlans | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Draw a board. `sources` stand for the panels (`chart_ids`: the first layer listed, not the
    lowest); `layers` holds every layer's source per panel, bottom first, and defaults to the
    panel's one chart.

    A `draft` is the same figure as one PNG for the screen, with its size, its element boxes and
    its movable `parts`, which stay on the server.
    `known_plans` holds the plans of the draft before it, and is brought up to date."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with RENDER_LOCK:
        if cancellation is not None:
            cancellation.check()
        started = perf_counter()
        spec = as_figure(board)
        check_figure(spec)
        layered = layers or [[panel] for panel in sources]
        check_layers(layered)
        canvas = spec.canvas
        if tiff_dpi is not None:
            check_raster_size(*figure_inches(spec), tiff_dpi)
        drawing = start_drawing(
            board,
            spec,
            sources,
            layered,
            draft=draft,
            cancellation=cancellation,
            known_plans=known_plans,
        )
        draw_panels(drawing)
        drawing.check()
        share_axes(drawing)
        place_notes(drawing)
        # Transform coordinates after axis sharing/layout, using the same Figure as the exports.
        agg: Any = FigureCanvasAgg(drawing.figure)
        lay_out(drawing, agg)
        if drawing.tables and not drawing.clear:
            extend_for_tables(
                drawing.figure, drawing.spec, drawing.axes, drawing.plans, drawing.tables, agg
            )
        if drawing.tables or drawing.footers:
            width, taller = drawing.figure.get_size_inches()
            check_raster_size(width, taller, tiff_dpi or canvas.dpi)
        legends = [ax.get_legend() for ax in drawing.axes]
        for ax, placed, legend in zip(drawing.axes, drawing.spec.panels, legends, strict=True):
            if placed.legend_at is not None and legend is not None:
                place_legend(ax, placed.legend_at, agg.get_renderer())
        if tiff_dpi is not None:
            with rc_context(VECTOR_TEXT):
                payload = encode_tiff(
                    drawing.figure,
                    tiff_dpi,
                    background=canvas.background,
                    transparent=canvas.transparent,
                )
            drawing.figure.clear()
            return {"tiff": payload}, {}
        if draft:
            return draft_image(drawing, legends, agg)
        plans: dict[str, bytes] = {}
        for panel, plan in zip(spec.panels, drawing.plans, strict=True):
            if plan is not None:
                plan["planHash"] = plan_hash(plan)
                plans["plan:" + panel.label] = plan_bytes(plan)
        scene = record_scene(drawing)
        if timings is not None:
            timings["geometry"] = (perf_counter() - started) * 1000
        artifacts = plans | write_files(drawing, timings)
        drawing.figure.clear()
        return artifacts, scene
