"""The layout of new drawings (`geometry.layout` in their plan): nothing covers anything else.

Everything outside the plot is stacked from the measured size of what is there: the names and the
lines of the chart below, then the marks' labels, the legend and the title above. Drawings without
the rule keep the layout of `research_chart_render`.
"""

from __future__ import annotations

from typing import Any

from .label_markup import clean_label, prepare_label
from .plan_names import category_names, flat_lines, words_of
from .render_contract import GEOMETRY
from .research_chart_render import (
    CONDITION_NAMES,
    axis_text_bottom,
    category_labels,
    drop_legend,
    fit_counts,
    fit_parameter_table,
    wrap_results,
)

# Between two things stacked on each other, and between the outermost text and the page.
GAP_POINTS = 6.0
EDGE_POINTS = 8.0
# The smallest text a legend is drawn in before its names go onto several lines.
SMALLEST_POINTS = 6.0


def wrapped(text: str, points: float, size: float) -> str:
    """The text on lines of at most `points`, broken between words and with its markup kept."""
    lines: list[str] = []
    for line in text.split("\n"):
        room = max(
            points / size,
            *(GEOMETRY["layout"]["names"]["latinEm"] * len(word[0][1]) for word in words_of(line)),
            1,
        )
        lines += flat_lines(line, room) or [line]
    return "\n".join(lines)


def relabel(text: Any, label: str) -> None:
    """Give a text another label. The one before may have left its markup on the artist."""
    for name in ("draw", "_get_layout", "_get_wrapped_text"):
        text.__dict__.pop(name, None)
    text.set_text(label)
    prepare_label(text)


def write_names(ax: Any, panel: dict[str, Any], size: float, renderer: Any) -> None:
    """Write the names under a category axis by the rule the preview follows too."""
    labels = category_labels(panel)
    if not labels:
        return
    angle = 0
    if not panel.get("conditions"):
        low, high = ax.get_xlim()
        pitch = ax.bbox.width / abs(high - low) / renderer.points_to_pixels(1)
        labels, angle, size = category_names(labels, pitch, size)
    slanted = angle == GEOMETRY["layout"]["names"]["angles"][0]
    ax.set_xticklabels(
        labels,
        rotation=angle,
        fontsize=size,
        ha="right" if slanted else "center",
        rotation_mode="anchor" if slanted else "default",
    )
    for text, label in zip(ax.get_xticklabels(), labels, strict=True):
        relabel(text, label)
    for text in ax.texts:
        if text.get_gid() == CONDITION_NAMES:
            text.set_fontsize(size)


def legend_above(ax: Any, room: float, renderer: Any) -> None:
    """Set the legend in as few rows as fit `room` pixels, without a frame."""
    old = ax.get_legend()
    names = [text.get_text() for text in old.get_texts()]
    caption = clean_label(old.get_title().get_text())
    font = (old.get_texts() or [old.get_title()])[0].get_fontproperties().copy()
    points = room / renderer.points_to_pixels(1)
    size = font.get_size()

    def drawn(labels: list[str], columns: int, size: float) -> Any:
        font.set_size(size)
        legend = ax.legend(
            old.legend_handles,
            labels,
            title=wrapped(caption, points, size) if caption else None,
            title_fontproperties=font.copy(),
            ncols=max(1, columns),
            prop=font.copy(),
            loc="lower right",
            borderaxespad=0,
            borderpad=0,
            frameon=False,
        )
        legend.set_zorder(old.get_zorder())
        legend.set_in_layout(old.get_in_layout())
        for text in (*legend.get_texts(), legend.get_title()):
            prepare_label(text)
        return legend

    for smaller in sorted({size, max(SMALLEST_POINTS, 0.8 * size)}, reverse=True):
        for columns in range(len(names), 0, -1):
            if drawn(names, columns, smaller).get_window_extent(renderer).width <= room:
                return
    # The line and its gaps take about four letters' width beside each name.
    drawn([wrapped(name, points - 4 * smaller, smaller) for name in names], 1, smaller)


def stack_above(ax: Any, legend: Any, renderer: Any, beside: Any = None) -> float:
    """Put the legend and then the title above everything that stands out of the plot.

    `beside` is a panel's letter, level with the title. Returns the height taken, in pixels.
    """
    from matplotlib.transforms import offset_copy

    point = renderer.points_to_pixels(1)
    outside = [text for text in ax.texts if text is not beside and text.get_text()]
    height = max([0.0, *(text.get_window_extent(renderer).y1 - ax.bbox.y1 for text in outside)])
    if legend is not None and legend.get_in_layout():
        height += GAP_POINTS * point
        legend.set_bbox_to_anchor(
            (1, 1), transform=offset_copy(ax.transAxes, ax.figure, y=height / point, units="points")
        )
        height += legend.get_window_extent(renderer).height
    level = height / point + GAP_POINTS
    if ax.get_title():
        ax._set_title_offset_trans(level)
        height = ax.title.get_window_extent(renderer).y1 - ax.bbox.y1
    if beside is not None:
        beside.xyann = (0, level)
        height = max(height, beside.get_window_extent(renderer).y1 - ax.bbox.y1)
    return float(height)


def lay_out_chart(
    figure: Any, ax: Any, plan: dict[str, Any], footer: Any, table: Any, renderer: Any
) -> None:
    """Lay out a chart on its own page: the plot takes what the texts around it leave."""
    panel = plan["panels"][0]
    point = renderer.points_to_pixels(1)
    page = figure.bbox
    counted = plan["source"]["kind"] == "contingency"
    names = panel["axes"]["x"]["scale"] == "category"
    size = ax.get_xticklabels()[0].get_fontsize() if names else 0.0
    table_height = table.bbox.height if table is not None else 0.0
    left, right = figure.subplotpars.left, figure.subplotpars.right
    # The legend of counts stays below its bars, whose labels follow its order.
    above = ax.get_legend() is not None and not counted
    for _ in range(2):
        figure.subplots_adjust(left=left, right=right)
        if names:
            write_names(ax, panel, size, renderer)
        if above:
            legend_above(ax, ax.bbox.width, renderer)
        if counted:
            fit_counts(ax, panel, renderer)
            drop_legend(ax, renderer)
        relabel(footer, wrapped(footer.get_text(), ax.bbox.width / point, footer.get_fontsize()))
        top = stack_above(ax, ax.get_legend() if above else None, renderer)
        below = ax.bbox.y0 - axis_text_bottom(ax, renderer)
        lines = footer.get_window_extent(renderer).height if footer.get_text() else 0.0
        bottom = EDGE_POINTS * point + lines + 2 * GAP_POINTS * point + below
        if table is not None:
            bottom += table_height + 2 * GAP_POINTS * point
        figure.subplots_adjust(
            top=1 - (top + EDGE_POINTS * point) / page.height, bottom=bottom / page.height
        )
        outer = ax.get_tightbbox(renderer)
        left = max(left, (ax.bbox.x0 - outer.x0 + EDGE_POINTS * point) / page.width)
        right = min(right, 1 - (outer.x1 - ax.bbox.x1 + EDGE_POINTS * point) / page.width)
    figure.subplots_adjust(left=left, right=right)
    under = axis_text_bottom(ax, renderer) - 2 * GAP_POINTS * point
    if table is not None:
        box = ax.get_position()
        table.set_position(
            (box.x0, (under - table_height) / page.height, box.width, table_height / page.height)
        )
        under -= table_height + 2 * GAP_POINTS * point
    footer.set(x=left, y=under / page.height, verticalalignment="top")
    wrap_results(ax, panel.get("notes", []), renderer)
    if table is not None and not panel.get("riskTable"):
        fit_parameter_table(table, renderer)
