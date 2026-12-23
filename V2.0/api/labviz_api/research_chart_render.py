"""One frozen Figure supplies SVG preview and PNG/SVG/PDF artifacts."""

from __future__ import annotations

import io
import textwrap
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import get_ident
from typing import TYPE_CHECKING, Any

from .clear_layout import lay_out_chart
from .label_markup import clean_label, prepare_label
from .panel_texts import (
    CONDITION_NAMES,
    COUNT_LABEL,
    SMALLEST_CATEGORY_POINTS,
    axis_text_bottom,
    category_labels,
    drop_footer,
    drop_legend,
    fit_counts,
    fit_parameter_table,
    thin_y_ticks,
    wrap_results,
)
from .plan_notes import marked_plan
from .refusals import PreparationError
from .render_fonts import RENDER_LOCK, _cjk_font_info, _contains_cjk, embed_svg_font
from .render_plan import rasterize_points as rasterize_points
from .render_plan_draw import NOTE, draw_mark, draw_notes, layer_lift, set_scale
from .research_styles import COLORS as COLORS
from .research_tiff import DEFAULT_TIFF_DPI, check_raster_size, encode_tiff

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

# Room left of the axis, in inches: the y title and pads, plus one tick label's digits at 10 pt.
LEFT_TITLE_INCHES = 0.4
LEFT_DIGIT_INCHES = 0.09
LEFT_MARGIN = 0.12
# Vector files keep their text as text: TrueType in PDF (not Type 3), <text> in SVG (not paths).
VECTOR_TEXT: dict[RcKeyType, Any] = {"pdf.fonttype": 42, "svg.fonttype": "none"}
TABLE_ROW_INCHES = 0.19
TABLE_GAP_INCHES = 0.28
# The space under a table holds this many footer lines; the page grows for any more.
FOOTER_LINES = 5
FOOTER_LINE_INCHES = 0.14

_svg_fonts: OrderedDict[tuple[str, str, int, frozenset[str]], bytes] = OrderedDict()


def embed_cached_svg_font(svg: bytes, figure: Any, path: str, family: str) -> bytes:
    from matplotlib.text import Text

    # Callers hold RENDER_LOCK. The CSS depends on the font and set of characters.
    characters = frozenset("".join(text.get_text() for text in figure.findobj(Text)))
    key = (path, family, Path(path).stat().st_mtime_ns, characters)
    if key not in _svg_fonts:
        _svg_fonts[key] = embed_svg_font(b"<defs>", figure, path, family)
        if len(_svg_fonts) > 32:
            _svg_fonts.popitem(last=False)
    _svg_fonts.move_to_end(key)
    return svg.replace(b"<defs>", _svg_fonts[key], 1)


@lru_cache(maxsize=64)
def _pdf_font_subset(
    subsetter: Any, font: Any, modified: int, glyphs: frozenset[int]
) -> tuple[bytes, dict[int, int]]:
    with subsetter(font, glyphs) as subset:
        payload = io.BytesIO()
        subset.font.save(payload, reorderTables=False)
        return payload.getvalue(), subset.glyph_index_map


@contextmanager
def cached_pdf_fonts(enabled: bool) -> Iterator[None]:
    """Reuse identical embedded font subsets within research PDF exports."""
    if not enabled:
        yield
        return
    from fontTools.ttLib import TTFont
    from matplotlib.backends import _backend_pdf_ps

    backend: Any = _backend_pdf_ps

    original = backend.get_glyphs_subset
    owner = get_ident()

    @contextmanager
    def cached(font: Any, glyphs: Any) -> Iterator[Any]:
        if get_ident() != owner or not hasattr(font, "face_index"):
            with original(font, glyphs) as subset:
                yield subset
            return
        payload, mapping = _pdf_font_subset(
            original, font, Path(font).stat().st_mtime_ns, frozenset(glyphs)
        )
        with TTFont(io.BytesIO(payload), recalcTimestamp=False, lazy=True) as subset_font:
            yield _backend_pdf_ps.SubsetResults(subset_font, dict(mapping))

    # All research exports hold RENDER_LOCK. Forward any call from another thread.
    backend.get_glyphs_subset = cached
    try:
        yield
    finally:
        backend.get_glyphs_subset = original


def fit_text_margins(figure: Any, axes: list[Any]) -> None:
    """Inset subplot edges that would otherwise cut off the actual drawn labels."""
    boxes = []
    renderer = figure.canvas.get_renderer()
    for axis in axes:
        if (box := axis.get_tightbbox(renderer)) is not None:
            boxes.append(figure.transFigure.inverted().transform_bbox(box))
    if not boxes:
        return
    params = figure.subplotpars
    # A small inset also protects against backend-specific differences in font metrics.
    left = params.left + max(0, 0.01 - min(box.x0 for box in boxes))
    right = params.right - max(0, max(box.x1 for box in boxes) - 0.99)
    bottom = params.bottom + max(0, 0.01 - min(box.y0 for box in boxes))
    top = params.top - max(0, max(box.y1 for box in boxes) - 0.99)
    if right - left >= 0.2 and top - bottom >= 0.2:
        figure.subplots_adjust(left=left, right=right, bottom=bottom, top=top)


def whole_words(ticks: list[Any], available: float, renderer: Any) -> None:
    """Draw category labels at 8 pt, or down to 6 pt where their words would break."""
    # Chinese text breaks anywhere, so only the other words ask for a smaller size.
    words = {
        word
        for tick in ticks
        for word in clean_label(tick.get_text()).split()
        if not _contains_cjk(word)
    }
    font = ticks[0].get_fontproperties().copy()
    size = min(8.0, ticks[0].get_fontsize())
    while size > SMALLEST_CATEGORY_POINTS:
        font.set_size(size)
        if all(
            renderer.get_text_width_height_descent(word, font, False)[0] <= available
            for word in words
        ):
            break
        size -= 0.5
    for tick in ticks:
        tick.set_fontsize(size)


def draw_condition_names(ax: Any, rows: list[dict[str, Any]]) -> None:
    """The conditions' names left of the axis, each level with its cells under the ticks."""
    tick = ax.xaxis.get_major_ticks()[0]
    for index, row in enumerate(rows):
        ax.annotate(
            # The empty lines take the height of the cells above; a taller script adds nothing up.
            "\n" * index + clean_label(row["label"]),
            (0, 0),
            xycoords="axes fraction",
            xytext=(-2 * NOTE["labelGap"], -tick.get_tick_padding() - tick.get_pad()),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=tick.label1.get_fontsize(),
            annotation_clip=False,
            gid=CONDITION_NAMES,
        )


def wrap_categories(ax: Any, renderer: Any) -> None:
    ticks = ax.get_xticklabels()
    if not ticks:
        return
    spacing = ax.bbox.width / max(1, abs(ax.get_xlim()[1] - ax.get_xlim()[0]))
    available = spacing * 0.87
    if spacing < renderer.points_to_pixels(100):
        whole_words(ticks, available, renderer)
    for number, tick in enumerate(ticks, 1):
        name, _, count = clean_label(tick.get_text()).partition("\n")
        font = tick.get_fontproperties()

        def width(text: str, font: Any = font) -> float:
            measured, _, _ = renderer.get_text_width_height_descent(text, font, False)
            return float(measured)

        if count and max(width(line) for line in count.split("\n")) > available:
            count = count.replace(", ", ",\n")
        if not name or width(name) <= available:
            tick.set_text(name + ("\n" + count if count else ""))
            tick.set_rotation(0)
            continue
        for size in range(len(name) - 1, 0, -1):
            lines = textwrap.wrap(name, width=size, break_on_hyphens=False)
            if all(width(line) <= available for line in lines):
                break
        else:
            lines = [name]
        max_lines = max(4, int(ax.bbox.height / renderer.points_to_pixels(font.get_size() * 2)))
        if len(lines) > max_lines or width(lines[0]) > available:
            suffix = f"… {number}"
            prefix = lines[min(max_lines - 1, len(lines) - 1)]
            while prefix and width(prefix + suffix) > available:
                prefix = prefix[:-1]
            lines = (
                [*lines[: max_lines - 1], prefix.rstrip() + suffix]
                if len(lines) > max_lines
                else [suffix]
            )
        if count:
            lines.append(count)
        tick.set_rotation(0)
        # Axis updates overwrite tick artists' strings, so replace the fixed formatter.
        ticks[number - 1].set_text("\n".join(lines))
    ax.set_xticklabels(
        [tick.get_text() for tick in ticks], rotation=0, fontsize=ticks[0].get_fontsize()
    )
    for text in ax.texts:
        if text.get_gid() == CONDITION_NAMES:
            text.set_fontsize(ticks[0].get_fontsize())


def clear_bracket_title(ax: Any, notes: list[dict[str, Any]], renderer: Any) -> None:
    from matplotlib.text import Annotation

    if not ax.title.get_text():
        return
    anchors = {
        (note["label"], tuple(note["labelAt"])) for note in notes if note["kind"] == "bracket"
    }
    title = ax.title.get_window_extent(renderer)
    overlap = 0.0
    for text in ax.texts:
        if (text.get_gid() or "").startswith(COUNT_LABEL) or (
            isinstance(text, Annotation) and (text.get_text(), tuple(text.xy)) in anchors
        ):
            label = text.get_window_extent(renderer)
            if label.overlaps(title):
                overlap = max(overlap, label.y1 - title.y0)
    if overlap:
        current = ax.titleOffsetTrans.get_matrix()[1, 2]
        ax._set_title_offset_trans((current + overlap) / renderer.points_to_pixels(1) + 2)


def table_lines(panel: dict[str, Any]) -> int:
    """Lines a panel's fit tables take: a title and a header each, then their rows."""
    return sum(len(table["rows"]) + 2 for table in panel.get("parameterTables") or [])


def draw_parameter_tables(axis: Any, tables: list[dict[str, Any]], *, measured: bool) -> None:
    axis.set_axis_off()
    index = axis.figure.axes.index(axis)
    if measured:
        axis.set_gid(f"fit-parameter-table-{index}")
    row_count = table_lines({"parameterTables": tables})
    axis.set(xlim=(0, 1), ylim=(0, row_count))
    line = row_count
    for table in tables:
        axis.text(0, line - 0.5, table["title"], va="center", fontsize=9, weight="bold")
        line -= 1
        for i, row in enumerate([table["columns"], *table["rows"]]):
            for column, (x, value) in enumerate(zip((0.02, 0.25, 0.68, 0.98), row, strict=True)):
                axis.text(
                    x,
                    line - 0.5,
                    value,
                    ha="left" if column < 2 else "right",
                    gid=f"fit-column-{index}-{line}-{column}" if measured else None,
                    va="center",
                    fontsize=8,
                    weight="bold" if i == 0 else "normal",
                )
            axis.axhline(line, color="#d4dce5", linewidth=0.45)
            line -= 1
        axis.axhline(line, color="#d4dce5", linewidth=0.45)


def place_legend(ax: Any, at: list[float], renderer: Any) -> None:
    """Draw the legend where it was put: its top left corner, in fractions of the axes.

    A legend put by hand is out of the layout from the start, so that no panel makes room for it.
    It stays on the page when its panel is now elsewhere, and lies over every panel.
    """
    legend = ax.get_legend()
    legend.borderaxespad = 0
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor(tuple(at), transform=ax.transAxes)
    box, page = legend.get_window_extent(renderer), ax.figure.bbox
    right = max(page.x0 - box.x0, min(0.0, page.x1 - box.x1))
    up = min(page.y1 - box.y1, max(0.0, page.y0 - box.y0))
    if right or up:
        kept = at[0] + right / ax.bbox.width, at[1] + up / ax.bbox.height
        legend.set_bbox_to_anchor(kept, transform=ax.transAxes)
    figure = ax.figure
    legend.remove()
    figure.add_artist(legend)


def fit_legend(ax: Any, renderer: Any) -> None:
    """Move the best-positioned legend into its own space when it covers plotted data."""
    from matplotlib.transforms import offset_copy

    legend = ax.get_legend()
    if legend is None or not legend.get_in_layout():
        return
    box = legend.get_window_extent(renderer)
    if not any(
        line.get_path().transformed(line.get_transform()).intersects_bbox(box, filled=False)
        for line in ax.lines
    ):
        return
    # Reserve the legend's measured height inside the former plot area.
    original = ax.get_position()
    height = (box.height + renderer.points_to_pixels(4)) / ax.figure.bbox.height
    if original.height <= height:
        return
    ax.set_position([original.x0, original.y0, original.width, original.height - height])
    legend.set_loc("lower center")
    legend.borderaxespad = 0
    # In points, so that a plot made taller later keeps the legend clear of its title.
    points = renderer.points_to_pixels(1)
    gap = 0.04 * ax.bbox.height / points
    legend.set_bbox_to_anchor(
        (0.5, 1), transform=offset_copy(ax.transAxes, ax.figure, y=gap, units="points")
    )
    ax.set_title(ax.get_title(), pad=box.height / points + max(8, gap + 5))


def layout_fit_panel(ax: Any, table: Any, renderer: Any, footer: Any = None) -> None:
    """Divide a panel's existing slot using physical row heights and measured axis labels."""
    slot = ax.get_subplotspec().get_topmost_subplotspec().get_position(ax.figure)
    height = ax.figure.get_figheight() * 72
    compact = slot.height * height < 240
    # The bottom row can use the area reserved for the provenance footer: the footer, when there
    # is one, sits between the plot and the table.
    cell = ax.get_subplotspec().get_topmost_subplotspec()
    floor = 8 / height if cell.is_last_row() else slot.y0
    if footer is not None and not cell.is_last_row():
        # The gap below was sized for the footer; only the next row's title still needs it.
        tops = cell.get_gridspec().get_grid_positions(ax.figure)[1]
        title = ax.get_tightbbox(renderer).y1 - ax.bbox.y1 + renderer.points_to_pixels(8)
        floor = min(floor, tops[cell.rowspan.stop] + title / ax.figure.bbox.height)
    if compact:
        ax.tick_params(labelsize=6, pad=1)
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        for text in table.texts:
            text.set_fontsize(6)
        if legend := ax.get_legend():
            for text in legend.get_texts():
                text.set_fontsize(6)
    if footer is not None:
        drop_footer(ax, footer, renderer)
    bottom = ax.get_tightbbox(renderer).y0
    gap = (ax.bbox.y0 - bottom + renderer.points_to_pixels(5)) / ax.figure.bbox.height
    table_height = table.get_ylim()[1] * (7 if compact else 12) / height
    remaining = slot.y1 - floor - gap - table_height
    if remaining > 0:
        table.set_position([slot.x0, floor, slot.width, table_height])
        ax.set_position([slot.x0, slot.y1 - remaining, slot.width, remaining])
    fit_parameter_table(table, renderer)
    if compact and (legend := ax.get_legend()) and legend.get_in_layout():
        box = legend.get_window_extent(renderer)
        reserve = (box.height + renderer.points_to_pixels(6)) / ax.figure.bbox.height
        if remaining > reserve:
            ax.set_position([slot.x0, slot.y1 - remaining, slot.width, remaining - reserve])
            legend.borderaxespad = 0
            legend.set_loc("lower center")
            legend.set_bbox_to_anchor((0.5, 1 + 3 / ((remaining - reserve) * height)))
            ax.set_title(ax.get_title(), pad=reserve * height + 2)
    else:
        fit_legend(ax, renderer)
    if compact:
        thin_y_ticks(ax, renderer)


def _draw_panel_table(axis: Any, panel: dict[str, Any], *, measured: bool = True) -> None:
    risk = panel.get("riskTable")
    if risk is None:
        draw_parameter_tables(axis, panel["parameterTables"], measured=measured)
        return

    x_axis = panel["axes"]["x"]
    rows = risk["rows"]
    axis.set_axis_off()
    axis.set_gid("survival-risk-table")
    axis.set(xlim=x_axis["domain"], ylim=(0, len(rows) + 1))
    left_and_row = axis.get_yaxis_transform()
    axis.text(
        0,
        len(rows) + 0.5,
        risk["title"],
        transform=left_and_row,
        fontsize=9,
        weight="bold",
        va="center",
    )
    for i, row in enumerate(rows):
        y = len(rows) - i - 0.5
        axis.annotate(
            row["group"],
            (0, y),
            xycoords=left_and_row,
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color=row["color"],
        )
        for tick, count in zip(x_axis["ticks"], row["counts"], strict=True):
            axis.text(tick["value"], y, str(count), ha="center", va="center", fontsize=8)


def lay_out_as_before(
    figure: Any, ax: Any, plan: dict[str, Any], table_axis: Any, renderer: Any
) -> None:
    """The layout of charts saved before 2.7, which keep their look."""
    panel = plan["panels"][0]
    if panel["axes"]["x"]["scale"] == "category":
        wrap_categories(ax, renderer)
        for text in ax.get_xticklabels():
            prepare_label(text)
    counted = plan["source"]["kind"] == "contingency"
    if counted:
        fit_counts(ax, panel, renderer)
    clear_bracket_title(ax, panel.get("notes", []), renderer)
    if (counted and drop_legend(ax, renderer)) or panel.get("conditions"):
        # The line under the chart keeps its place; the plot makes the room.
        lowest = figure.texts[-1].get_window_extent(renderer).y1
        short = lowest + renderer.points_to_pixels(4) - axis_text_bottom(ax, renderer)
        if short > 0:
            bottom = figure.subplotpars.bottom + short / figure.bbox.height
            figure.subplots_adjust(bottom=min(bottom, figure.subplotpars.top - 0.2))
    fit_text_margins(figure, [ax])
    if counted:
        fit_counts(ax, panel, renderer)
    wrap_results(ax, panel.get("notes", []), renderer)
    if table_axis is not None and not panel.get("riskTable"):
        fit_parameter_table(table_axis, renderer)
        fit_legend(ax, renderer)


def render_chart(result: dict[str, Any]) -> dict[str, bytes]:
    return draw_plan(marked_plan(result))


def draw_plan(
    plan: dict[str, Any],
    *,
    target_figure: Any = None,
    target_axis: Any = None,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
    tiff_dpi: int = DEFAULT_TIFF_DPI,
    styled_legend: bool = False,
) -> dict[str, bytes]:
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from .research_raster import freeze_raster_layers

    with RENDER_LOCK:
        panel = plan["panels"][0]
        clear = "layout" in plan["geometry"]
        risk = panel.get("riskTable")
        table_rows = len(risk["rows"]) + 1 if risk else table_lines(panel)
        table_height = TABLE_ROW_INCHES * table_rows
        more_lines = max(0, len(plan["disclosures"]) - FOOTER_LINES) * FOOTER_LINE_INCHES
        extra_height = table_height + TABLE_GAP_INCHES + more_lines if table_rows else 0
        if "tiff" in formats:
            check_raster_size(8, 5.5 + extra_height, tiff_dpi)
        figure = target_figure or Figure(figsize=(8, 5.5 + extra_height), dpi=300)
        ax = target_axis if target_axis is not None else figure.subplots()
        for mark in panel["marks"]:
            draw_mark(ax, mark, plan["rendering"]["rasterizePoints"])
        x_axis, y_axis = panel["axes"]["x"], panel["axes"]["y"]
        set_scale(ax, "x", x_axis["scale"])
        set_scale(ax, "y", y_axis["scale"])
        ax.set_xticks(
            [tick["value"] for tick in x_axis["ticks"]],
            category_labels(panel),
            rotation=30 if len(x_axis["ticks"]) > 4 and not clear else 0,
        )
        if conditions := panel.get("conditions"):
            draw_condition_names(ax, conditions)
        ax.set_xlim(*x_axis["domain"])
        if panel["legend"] or panel.get("legendCaption"):
            legend_position: dict[str, Any] = {"loc": "best"}
            if plan["source"]["kind"] == "contingency":
                # Stacks and counts fill the plot, so the legend sits below the group labels.
                legend_position = {
                    "loc": "upper center",
                    "bbox_to_anchor": (0.5, -0.15),
                    "ncols": min(4, len(panel["legend"])),
                }
            series = (
                {mark["group"]: mark for mark in panel["marks"] if mark["kind"] == "polyline"}
                if styled_legend
                else {}
            )
            points = (
                {
                    mark["group"]: mark["marker"]
                    for mark in panel["marks"]
                    if mark["kind"] == "points"
                }
                if styled_legend
                else {}
            )
            legend = ax.legend(
                title=panel.get("legendCaption"),
                title_fontsize=8,
                handles=[
                    Line2D(
                        [0],
                        [0],
                        color=entry["color"],
                        label=entry["label"],
                        linestyle=(
                            series[entry["label"]]["lineStyle"]
                            if entry["label"] in series
                            else "None"
                            if entry["label"] in points and entry["symbol"] == "marker"
                            else "--"
                            if entry["symbol"] == "dashed"
                            else "-"
                        ),
                        marker=points.get(entry["label"]),
                    )
                    for entry in panel["legend"]
                ],
                fontsize=8,
                **legend_position,
            )
            # Above the top layer, as the notes are.
            legend.set_zorder(legend.get_zorder() + layer_lift(panel["marks"]))
        ax.set_title(panel["title"], pad=14, wrap=True)
        ax.set_ylabel(y_axis["title"])
        if table_rows or (x_axis["title"] and (target_axis is None or styled_legend)):
            ax.set_xlabel(x_axis["title"])
        for name in ("x", "y"):
            if panel["axes"][name]["grid"]:
                ax.grid(axis=name, alpha=0.2)
            else:
                ax.grid(False, axis=name)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(
            [tick["value"] for tick in y_axis["ticks"]],
            [clean_label(tick["label"]) for tick in y_axis["ticks"]],
        )
        ax.set_ylim(*y_axis["domain"])
        draw_notes(ax, panel.get("notes", []), layer_lift(panel["marks"]))
        if target_axis is not None:
            if table_rows and not clear and (slot := ax.get_subplotspec()) is not None:
                # Keep the chart and its table inside the figure panel's allotted cell.
                fraction = (
                    min(0.68, table_height / (table_height + 0.9))
                    if styled_legend and not risk
                    else min(0.45, table_height / (table_height + 3))
                )
                cells = slot.subgridspec(2, 1, height_ratios=[1 - fraction, fraction], hspace=0.5)
                ax.set_subplotspec(cells[0])
                _draw_panel_table(figure.add_subplot(cells[1]), panel, measured=styled_legend)
            return {}
        height = figure.get_figheight()
        footer = figure.text(
            0.1, 0.11 / height if table_rows else 0.02, "\n".join(plan["disclosures"]), fontsize=8
        )
        widest = max(len(tick["label"]) for tick in y_axis["ticks"])
        left = (LEFT_TITLE_INCHES + widest * LEFT_DIGIT_INCHES) / figure.get_figwidth()
        left = max(LEFT_MARGIN, left)
        if risk:
            group_width = max(len(row["group"]) for row in risk["rows"]) * LEFT_DIGIT_INCHES
            left = max(left, min(0.42, (0.22 + group_width) / figure.get_figwidth()))
        table_axis = None
        if table_rows:
            # Keep the plot's physical size and put the rows below its axis labels.
            table_axis = figure.add_axes(
                (left, (0.88 + more_lines) / height, 0.96 - left, table_height / height)
            )
            _draw_panel_table(table_axis, panel)
        top = 1 - 0.77 / height if table_rows else 0.86
        if not panel["title"]:
            # Nothing stands above the plot but the label of a bracket.
            top = 1 - 0.3 / height
        figure.subplots_adjust(
            left=left,
            right=0.96,
            top=top,
            bottom=(1.32 + extra_height) / height if table_rows else 0.24,
        )
        texts = figure.findobj(Text)
        for text in texts:
            prepare_label(text)
        info = None
        if any(_contains_cjk(text.get_text()) for text in texts):
            info = _cjk_font_info()
            if info is None:
                raise PreparationError(
                    "chart-cjk-font", "A CJK font is required for Chinese labels."
                )
            for text in texts:
                text.set_fontfamily([info[0], "sans-serif"])
        canvas: Any = FigureCanvasAgg(figure)
        renderer = canvas.get_renderer()
        if clear:
            lay_out_chart(figure, ax, plan, footer, table_axis, renderer)
        else:
            lay_out_as_before(figure, ax, plan, table_axis, renderer)
        artifacts = {}
        with rc_context(VECTOR_TEXT):
            # Render from native marks before vector formats freeze dense point layers at 300 dpi.
            if "tiff" in formats:
                artifacts["tiff"] = encode_tiff(figure, tiff_dpi, background="white")
            for kind in formats:
                if kind == "tiff":
                    continue
                if kind == "svg":
                    # PNG retains its original direct Agg drawing; only vector containers
                    # reuse the approved final-layout 300 dpi data layer.
                    freeze_raster_layers(figure)
                output: Any = io.StringIO() if kind == "svg" else io.BytesIO()
                with cached_pdf_fonts(kind == "pdf"):
                    figure.savefig(
                        output,
                        format=kind,
                        backend="module://labviz_api.research_svg_backend"
                        if kind == "svg"
                        else None,
                        facecolor="white",
                        metadata={"Creator": "LabViz scientific-charts-v1"}
                        if kind != "png"
                        else None,
                    )
                artifacts[kind] = (
                    output.getvalue().encode("utf-8") if kind == "svg" else output.getvalue()
                )
        if info is not None and "svg" in artifacts:
            artifacts["svg"] = embed_cached_svg_font(artifacts["svg"], figure, info[1], info[0])
        figure.clear()
        return artifacts
