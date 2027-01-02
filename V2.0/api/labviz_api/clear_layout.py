"""The layout of new drawings (`geometry.layout` in their plan): nothing covers anything else.

Everything outside the plot is stacked from the measured size of what is there: the names and the
lines of the chart below, then the marks' labels, the legend and the title above. Drawings without
the rule keep the layout of `research_chart_render`.
"""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple

from .engine.layers.base import BINS
from .label_markup import clean_label, prepare_label
from .panel_texts import (
    CONDITION_NAMES,
    axis_text_bottom,
    category_labels,
    drop_footer,
    drop_legend,
    fit_counts,
    fit_parameter_table,
    thin_x_ticks,
    thin_y_ticks,
    wrap_results,
)
from .plan_names import (
    NAMES,
    apart,
    beside_names,
    caption_lines,
    category_names,
    flat_lines,
    title_lines,
    words_of,
)
from .plan_notes import numbers_are_clear
from .render_contract import GEOMETRY
from .render_plan_draw import END_NAME, NOTE, NOTE_LABEL
from .table_charts import shows_counts

# Between two things stacked on each other, and between the outermost text and the page.
GAP_POINTS = 6.0
EDGE_POINTS = 8.0
# What a legend at the side may take of the width of its page or panel.
LEGEND_SHARE = 0.3
# The smallest text a legend is drawn in before its names go onto several lines.
# Names drawn at their smallest share of it (`NAMES`) are still 5 pt, the least journals accept.
SMALLEST_POINTS = 6.25
# What the names of the conditions take beside a plot, as a share of its width, before they wrap.
CONDITION_SHARE = 0.35


def wrapped(text: str, points: float, size: float) -> str:
    """The text on lines of at most `points`, broken between words and with its markup kept."""
    lines: list[str] = []
    for line in text.split("\n"):
        room = max(
            points / size,
            *(GEOMETRY["layout"]["names"]["latinEm"] * len(word[0][1]) for word in words_of(line)),
            1,
        )
        broken = flat_lines(line, room) or []
        lines += broken if len(broken) > 1 else [line]
    return "\n".join(lines)


def cut_name(name: str, points: float, size: float, lines: int | None) -> str:
    """The name on at most so many lines. What is left out is its middle: the names of samples
    differ at either end."""
    whole = wrapped(name, points, size)
    if lines is None or whole.count("\n") < lines:
        return whole
    for kept in range(len(name) - 1, 1, -1):
        end = kept // 2
        short = wrapped(f"{name[: kept - end].rstrip()}…{name[-end:].lstrip()}", points, size)
        if short.count("\n") < lines and "…" in short:
            return short
    return whole


def without_numbers(axis: dict[str, Any]) -> bool:
    """Whether an axis is drawn without numbers, as that of curves above each other."""
    return axis["scale"] == "linear" and not axis["ticks"]


def makes_room_for_numbers(panel: dict[str, Any]) -> bool:
    """Whether the numbers of a small plot give way to each other: in the charts that came with
    2.9: dates as X, curves above each other, the histogram and the heat map. A TIFF of a saved
    figure is drawn again, and the others were saved without this."""
    axes = panel["axes"]
    return (
        bool(axes["x"].get("dates"))
        or without_numbers(axes["y"])
        or any(
            mark["id"].startswith(BINS) or mark.get("shape") == "cells" for mark in panel["marks"]
        )
    )


def write_value_title(ax: Any, panel: dict[str, Any], size: float, point: float) -> None:
    """Break the title of a y axis that has no numbers: their room is free for further lines, and
    a long title would take the height of the plot."""
    axis = panel["axes"]["y"]
    if without_numbers(axis) and axis["title"]:
        relabel(ax.yaxis.label, wrapped(axis["title"], ax.bbox.height / point, size))


def relabel(text: Any, label: str) -> None:
    """Give a text another label. The one before may have left its markup on the artist."""
    for name in ("draw", "_get_layout", "_get_wrapped_text"):
        text.__dict__.pop(name, None)
    text.set_text(label)
    prepare_label(text)


def write_names(ax: Any, panel: dict[str, Any], size: float, renderer: Any) -> None:
    """Write the names under a category axis by the rule the preview follows too."""
    conditions = panel.get("conditions")
    if conditions:
        room = CONDITION_SHARE * ax.bbox.width / renderer.points_to_pixels(1)
        conditions = [{**row, "label": wrapped(row["label"], room, size)} for row in conditions]
        # A name on two lines pushes its cells and those below down by one.
        extra = ["\n" * row["label"].count("\n") for row in conditions]
        cells = [
            {**row, "cells": [cell + more for cell in row["cells"]]}
            for row, more in zip(conditions, extra, strict=True)
        ]
        panel = {**panel, "conditions": cells}
    labels = category_labels(panel)
    if not labels:
        return
    angle = 0
    if not conditions:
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
    above = 0
    written = [text for text in ax.texts if text.get_gid() == CONDITION_NAMES]
    for text, row in zip(written, conditions or [], strict=True):
        relabel(text, "\n" * above + row["label"])
        text.set_fontsize(size)
        above += row["label"].count("\n") + 1


def width_share(ax: Any) -> float:
    """What the plot's cell has of the page's width."""
    cell = ax.get_subplotspec()
    ratios = cell.get_gridspec().get_width_ratios()
    return float(sum(ratios[cell.colspan.start : cell.colspan.stop]) / sum(ratios))


def write_rows(
    ax: Any, panel: dict[str, Any], size: float, renderer: Any, share: float = 1.0
) -> None:
    """Write the names of the rows left of an upright plot; `share` is its `width_share`."""
    point = renderer.points_to_pixels(1)
    axis = panel["axes"]["y"]
    low, high = axis["domain"]
    labels, _, size = beside_names(
        [clean_label(tick["label"]) for tick in axis["ticks"]],
        NAMES["beside"] * share * ax.figure.bbox.width / point,
        ax.bbox.height / abs(high - low) / point,
        size,
    )
    ax.set_yticklabels(labels, fontsize=size, multialignment="right")
    for text, label in zip(ax.get_yticklabels(), labels, strict=True):
        relabel(text, label)


def write_sides(
    ax: Any, panel: dict[str, Any], size: float, renderer: Any, share: float = 1.0
) -> None:
    """Write the names left of a lying plot, and as many of its values below as have room.

    `share` is the `width_share` of a panel on a figure.

    The name of the values takes the lines it needs, so that it never makes the plot narrower.
    """
    point = renderer.points_to_pixels(1)
    low, high = ax.get_ylim()
    labels, _, size = beside_names(
        category_labels(panel),
        NAMES["beside"] * share * ax.figure.bbox.width / point,
        ax.bbox.height / abs(high - low) / point,
        size,
    )
    ax.set_yticklabels(labels, fontsize=size, multialignment="right")
    for text, label in zip(ax.get_yticklabels(), labels, strict=True):
        relabel(text, label)
    # Its tick labels leave out the hidden ones, so the ticks are asked.
    values = [tick.label1 for tick in ax.xaxis.get_major_ticks()]
    places = ax.transData.transform([(value, 0) for value in ax.get_xticks()])[:, 0] / point
    shown = apart([text.get_text() for text in values], list(places), values[0].get_fontsize())
    for index, text in enumerate(values):
        text.set_visible(index in shown)
    name = ax.xaxis.label
    room = ax.bbox.width / point / name.get_fontsize()
    relabel(name, "\n".join(title_lines(panel["axes"]["y"]["title"], room)))


def set_legend(ax: Any, room: float, renderer: Any, right: bool = False) -> None:
    """Set the legend above the plot in as few rows as fit `room` pixels, without a frame.

    At the `right` of the plot its names stand one under the other.
    """
    old = ax.get_legend()
    # A legend set before, for another width, keeps its words as they were before any line break.
    names = [text.get_label() or text.get_text() for text in old.get_texts()]
    caption = old.get_title().get_label() or clean_label(old.get_title().get_text())
    font = (old.get_texts() or [old.get_title()])[0].get_fontproperties().copy()
    points = room / renderer.points_to_pixels(1)
    size = font.get_size()

    def drawn(labels: list[str], columns: int, size: float) -> Any:
        font.set_size(size)
        legend = ax.legend(
            old.legend_handles,
            labels,
            title="\n".join(caption_lines(caption, points / size)) if caption else None,
            title_fontproperties=font.copy(),
            ncols=max(1, columns),
            prop=font.copy(),
            loc="upper left" if right else "lower right",
            borderaxespad=0,
            borderpad=0,
            frameon=False,
        )
        legend.set_zorder(old.get_zorder())
        legend.set_in_layout(old.get_in_layout())
        written = (*legend.get_texts(), legend.get_title())
        for text, words in zip(written, (*names, caption), strict=True):
            prepare_label(text)
            text.set_label(words)
        return legend

    for smaller in sorted({size, max(SMALLEST_POINTS, 0.8 * size)}, reverse=True):
        for columns in range(1 if right else len(names), 0, -1):
            if drawn(names, columns, smaller).get_window_extent(renderer).width <= room:
                return
    # The line and its gaps take about four letters' width beside each name.
    drawn([wrapped(name, points - 4 * smaller, smaller) for name in names], 1, smaller)


def legend_beside(ax: Any, page: float, renderer: Any) -> None:
    """Set the legend right of the plot, in its share of the page's width in pixels."""
    from matplotlib.transforms import offset_copy

    set_legend(ax, LEGEND_SHARE * page, renderer, right=True)
    ax.get_legend().set_bbox_to_anchor(
        (1, 1), transform=offset_copy(ax.transAxes, ax.figure, x=2 * GAP_POINTS, units="points")
    )


def spread(centres: list[float], heights: list[float], low: float, high: float) -> list[float]:
    """The centres of labels, from low to high, moved as little as keeps one from the next and all
    of them between two heights; labels that are higher together stand out at both by the same."""
    # Without the heights below them the places need only not fall: neighbours that would are
    # drawn together at their mean.
    below = [0.0, *itertools.accumulate((a + b) / 2 for a, b in itertools.pairwise(heights))]
    pools: list[tuple[float, int]] = []
    for centre, under in zip(centres, below, strict=True):
        place, count = centre - under, 1
        while pools and pools[-1][0] > place:
            other, more = pools.pop()
            place, count = (place * count + other * more) / (count + more), count + more
        pools.append((place, count))
    first, last = low + heights[0] / 2, high - below[-1] - heights[-1] / 2
    if first > last:
        first = last = (first + last) / 2
    places = [min(max(place, first), last) for place, count in pools for _ in range(count)]
    return [place + under for place, under in zip(places, below, strict=True)]


def place_end_names(
    ax: Any, entries: list[dict[str, Any]], page: float, renderer: Any, size: float
) -> None:
    """Write the names right of the plot, each beside its line's end and clear of the others."""
    point = renderer.points_to_pixels(1)
    texts = [text for text in ax.texts if text.get_label() == END_NAME]
    named = sorted(zip(texts, entries, strict=True), key=lambda pair: pair[1]["y"])
    room = LEGEND_SHARE * page / point

    def written(size: float, lines: int | None = None) -> list[float]:
        for text, entry in named:
            text.set_fontsize(size)
            relabel(text, cut_name(entry["label"], room, size, lines))
            text.xyann = (GAP_POINTS, 0)
        return [text.get_window_extent(renderer).height for text, _ in named]

    # Names that are higher together than the plot get smaller letters, and then fewer lines.
    heights = written(size)
    if sum(heights) > ax.bbox.height:
        size = min(size, SMALLEST_POINTS)
        heights = written(size)
    lines = max(text.get_text().count("\n") + 1 for text in texts)
    while sum(heights) > ax.bbox.height and lines > 1:
        lines -= 1
        heights = written(size, lines)
    ends = [float(ax.transData.transform((0, entry["y"]))[1]) for _, entry in named]
    places = spread(ends, heights, ax.bbox.y0, ax.bbox.y1)
    for (text, _), end, place in zip(named, ends, places, strict=True):
        text.xyann = (GAP_POINTS, (place - end) / point)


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
    counted = shows_counts(plan)
    names = panel["axes"]["x"]["scale"] == "category"
    lying = panel.get("orientation") == "horizontal"
    rows = panel["axes"]["y"]["scale"] == "category"
    size = ax.get_xticklabels()[0].get_fontsize() if names else 0.0
    table_height = table.bbox.height if table is not None else 0.0
    left, right = figure.subplotpars.left, figure.subplotpars.right
    if lying or rows:
        # The names are measured below; short ones leave their room to the plot.
        left = 0.0
    # The legend of counts stays below its bars, whose labels follow its order.
    beside = panel.get("legendAt") == "right" and ax.get_legend() is not None
    above = ax.get_legend() is not None and not counted and not beside
    ends = any("y" in entry for entry in panel["legend"])
    for _ in range(2):
        figure.subplots_adjust(left=left, right=right)
        if lying:
            write_sides(ax, panel, size, renderer)
        elif names:
            write_names(ax, panel, size, renderer)
        if rows:
            write_rows(ax, panel, size, renderer)
        if above:
            set_legend(ax, ax.bbox.width, renderer)
        if beside:
            legend_beside(ax, page.width, renderer)
        write_value_title(ax, panel, ax.yaxis.label.get_fontsize(), point)
        if ends:
            place_end_names(ax, panel["legend"], page.width, renderer, NOTE["fontSize"])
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
    name_bracket_lines(ax)
    wrap_results(ax, panel, renderer)
    if table is not None and not panel.get("riskTable"):
        fit_parameter_table(table, renderer)


# A panel's plot keeps at least this share of its cell; smaller text makes the room.
PLOT_SHARE = (0.55, 0.5)
# The height that survival curves keep, above their numbers at risk.
SURVIVAL_SHARE = 0.3
TEXT_SIZES = (8.0, 7.0, SMALLEST_POINTS)
TABLE_ROW_POINTS = (10.0, 7.0)
SMALLEST_NOTE_POINTS = 5.0
# The width of a journal's page, 183 mm.
JOURNAL_POINTS = 183 / 25.4 * 72
# What a fit table inside its panel takes at most from the plot above it.
TABLE_SHARE = 0.6
# The height of a row of the numbers at risk, in letters.
RISK_LINE = 1.25
# Between a group's name and its first number.
RISK_NAME_GAP = 5.0
BRACKET_LINE = "bracket-line-"


class BoardPanel(NamedTuple):
    """One panel of a figure with what belongs to it outside its plot."""

    ax: Any
    #: Absent for a captured chart that cannot be planned.
    plan: dict[str, Any] | None
    #: Its first and last column, then row.
    columns: tuple[int, int]
    rows: tuple[int, int]
    letter: Any
    footer: Any
    table: Any
    #: Whether the page was made taller for the table.
    table_below: bool
    #: Its texts as the plan and the figure state them, before any line break.
    title: str
    below: str
    #: Whether `below` has the notes of its charts: these keep to the width of the plot.
    notes: bool
    #: How many of the plan's notes are results; the first ones are.
    results: int


def drawn_boxes(panel: BoardPanel, renderer: Any) -> list[Any]:
    """The boxes of what is drawn in the panel's cell, a colour bar or second axis included."""
    slot = panel.ax.get_subplotspec().get_topmost_subplotspec()
    return [
        box
        for ax in panel.ax.figure.axes
        if ax.get_subplotspec() is not None
        and ax.get_subplotspec().get_topmost_subplotspec() == slot
        and (box := ax.get_tightbbox(renderer)) is not None
    ]


def name_bracket_lines(ax: Any) -> None:
    """Name the lines of the brackets in the drawing, so that the check can find text on them."""
    for line in ax.lines:
        if (line.get_label() or "").startswith(NOTE_LABEL) and len(line.get_xdata()) == 4:
            number = line.get_label().removeprefix(NOTE_LABEL)
            line.set_gid(f"{BRACKET_LINE}{ax.figure.axes.index(ax)}-{number}")


def fit_notes(
    ax: Any, panel: dict[str, Any], size: float, point: float, lying: bool = False
) -> None:
    """Draw the annotations in the figure's size; the labels of brackets fit under the next one."""
    size, notes = min(size, NOTE["fontSize"]), panel.get("notes", [])
    # Where each starts and ends, how high its line is and how far down its feet reach.
    along = 0 if lying else 1

    def height(value: float) -> float:
        return float(ax.transData.transform((value, 0) if lying else (0, value))[along] / point)

    levels = [
        (*note["x"], height(note["y"]), height(note["foot"]))
        for note in notes
        if note["kind"] == "bracket"
    ]
    rooms = [
        foot - y
        for (left, right, y, _), (start, end, above, foot) in itertools.permutations(levels, 2)
        if start <= right and end >= left and above - y > 0.5
    ]
    # Its digits are three quarters of its size high, and stand `labelGap` above the line.
    at_data = size
    while (
        makes_room_for_numbers(panel)
        and at_data > SMALLEST_NOTE_POINTS
        and not numbers_are_clear(panel, ax.bbox.width / point, ax.bbox.height / point, at_data)
    ):
        at_data = max(SMALLEST_NOTE_POINTS, at_data - 0.5)
    under = min([size, *(max(SMALLEST_NOTE_POINTS, room - NOTE["labelGap"] - 1) for room in rooms)])
    for text in ax.texts:
        if not (text.get_label() or "").startswith(NOTE_LABEL):
            continue
        note = notes[int(text.get_label().removeprefix(NOTE_LABEL))]
        text.set_fontsize(under if note["kind"] == "bracket" else size)
        if note.get("at") == "data":
            text.set_fontsize(at_data)
        elif note["kind"] == "text":
            # A result stays on one line across a narrow plot where smaller letters do that.
            room = ax.bbox.width - 9 * point
            over = text.get_window_extent(text.figure.canvas.get_renderer()).width / room
            if 1 < over <= size / SMALLEST_NOTE_POINTS:
                text.set_fontsize(size / over)


def lift_result(ax: Any, note: dict[str, Any], renderer: Any) -> None:
    """Keep the result of the test above the curves, also where the plot is too low to hold it."""
    [text] = [text for text in ax.texts if text.get_label() == f"{NOTE_LABEL}0"]
    text.set(y=note["y"], verticalalignment="center", clip_on=True)
    box, top = text.get_window_extent(renderer), ax.bbox.y1
    clear = min(top, ax.transData.transform((0, 1))[1]) + 2 * renderer.points_to_pixels(1)
    if box.y0 < clear or box.y1 > top:
        y = ax.transData.inverted().transform((0, clear))[1]
        text.set(y=y, verticalalignment="bottom", clip_on=False)


def fit_risk_table(table: Any, ax: Any, risk: dict[str, Any], size: float, renderer: Any) -> float:
    """Write the numbers at risk in a size and return the height they need, in pixels.

    Long group names go onto several lines; the numbers get smaller where they would touch.
    """
    point = renderer.points_to_pixels(1)
    title, *cells = table.texts
    columns = len(risk["rows"][0]["counts"]) + 1
    rows = [cells[start : start + columns] for start in range(0, len(cells), columns)]
    room = CONDITION_SHARE * ax.bbox.width / point
    names = [wrapped(row["group"], room, size) for row in risk["rows"]]
    height = 1 + sum(name.count("\n") + 1 for name in names)
    table.set_ylim(0, height)
    title.set(fontsize=size, y=height - 0.5)
    top = height - 1
    for (name, *counts), words in zip(rows, names, strict=True):
        lines = words.count("\n") + 1
        relabel(name, words)
        name.set(fontsize=size, multialignment="right")
        name.xy = (0, top - lines / 2)
        for count in counts:
            count.set_y(top - lines / 2)
        top -= lines

    for _, *counts in rows:
        for count in counts:
            count.set_fontsize(size)

    def touching() -> bool:
        for _, *counts in rows:
            middles = [ax.transData.transform((count.get_position()[0], 0))[0] for count in counts]
            widths = [count.get_window_extent(renderer).width for count in counts]
            for (left, right), (first, second) in zip(
                itertools.pairwise(middles), itertools.pairwise(widths), strict=True
            ):
                if abs(right - left) < (first + second) / 2 + 2 * point:
                    return True
        return False

    # The first number stands across the axis; its group ends before it.
    first = max(counts[0].get_window_extent(renderer).width for _, *counts in rows) / point
    for name, *_ in rows:
        name.xyann = (-first / 2 - RISK_NAME_GAP, 0)

    smaller = size
    while smaller > SMALLEST_NOTE_POINTS and touching():
        smaller = max(SMALLEST_NOTE_POINTS, smaller - 0.5)
        for _, *counts in rows:
            for count in counts:
                count.set_fontsize(smaller)
    return float(height * RISK_LINE * size * point)


def write_panel(panel: BoardPanel, size: float, renderer: Any) -> tuple[float, float, float, float]:
    """Write a panel's texts in a size for the width its plot has now.

    Returns what they need around the panel's cell, in pixels: left, right, below, above.
    """
    from matplotlib.transforms import Bbox

    ax, point = panel.ax, renderer.points_to_pixels(1)
    drawn = panel.plan["panels"][0] if panel.plan else {}
    counted = panel.plan is not None and shows_counts(panel.plan)
    lying = "orientation" in drawn
    slot = ax.get_subplotspec().get_position(ax.figure)
    table_height, untaken = 0.0, 0.0
    risk = drawn.get("riskTable")
    if panel.table is not None:
        if risk:
            table_height = fit_risk_table(panel.table, ax, risk, size, renderer)
        else:
            # In a page made taller for its tables their rows keep their height.
            rows = TABLE_ROW_POINTS[not panel.table_below and size < 8]
            table_height = panel.table.get_ylim()[1] * rows * point
        table_height += GAP_POINTS * point
        if not panel.table_below:
            # The table takes its room from its own plot, and none from the panels beside it.
            taken = min(table_height / ax.figure.bbox.height, TABLE_SHARE * slot.height)
            if risk:
                # A figure is not complete without this table: the row makes the rest of its room.
                untaken = table_height - taken * ax.figure.bbox.height
            slot = Bbox([(slot.x0, slot.y0 + taken), (slot.x1, slot.y1)])
            ax.set_position(slot)
    ax.tick_params(labelsize=size)
    ax.xaxis.label.set_fontsize(size)
    ax.yaxis.label.set_fontsize(size)
    if drawn:
        write_value_title(ax, drawn, size, point)
    if panel.plan is not None and "layout" in panel.plan["geometry"]:
        # The numbers of a colour scale are those of an axis. A captured chart keeps its own size.
        for bar in (image.colorbar for image in ax.images if image.colorbar is not None):
            bar.ax.tick_params(labelsize=size)
            bar.ax.yaxis.label.set_fontsize(size)
    if drawn and drawn["axes"]["x"]["scale"] == "category":
        if lying:
            write_sides(ax, drawn, size, renderer, width_share(ax))
        else:
            write_names(ax, drawn, size, renderer)
        # A captured classic heat map keeps its names.
        clear = panel.plan is not None and "layout" in panel.plan["geometry"]
        if clear and drawn["axes"]["y"]["scale"] == "category":
            write_rows(ax, drawn, size, renderer, width_share(ax))
    beside = max(0.0, ax.bbox.x0 - ax.yaxis.get_tightbbox(renderer).x0)
    legend = ax.get_legend()
    right = drawn is not None and drawn.get("legendAt") == "right"
    if legend is not None:
        for text in (*legend.get_texts(), legend.get_title()):
            text.set_fontsize(size)
        if counted:
            drop_legend(ax, renderer)
        elif right:
            legend_beside(ax, slot.width * ax.figure.bbox.width, renderer)
        else:
            set_legend(ax, ax.bbox.width + beside, renderer)
    if any("y" in entry for entry in drawn.get("legend", [])):
        cell = slot.width * ax.figure.bbox.width
        place_end_names(ax, drawn["legend"], cell, renderer, min(size, NOTE["fontSize"]))
    if counted:
        fit_counts(ax, drawn, renderer, size)
    else:
        fit_notes(ax, drawn, size, point, lying)
        if risk and panel.results:
            lift_result(ax, drawn["notes"][0], renderer)
    ax.title.set_fontsize(size + 1)
    room = ax.bbox.width
    if panel.letter is not None:
        # The title stays centred, clear of the letter on its left.
        panel.letter.set_fontsize(size + 1)
        room -= 2 * (panel.letter.get_window_extent(renderer).width + GAP_POINTS * point)
    relabel(ax.title, wrapped(panel.title, room / point, size + 1))
    above = stack_above(ax, None if counted or right else ax.get_legend(), renderer, panel.letter)
    if panel.footer is not None:
        small = min(8.0, max(SMALLEST_POINTS, size - 2))
        panel.footer.set_fontsize(small)
        panel.footer.set_text(
            "\n".join(title_lines(panel.below, ax.bbox.width / point / small))
            if panel.notes
            else wrapped(panel.below, (ax.bbox.width + beside) / point, small)
        )
        drop_footer(ax, panel.footer, renderer)
    slot = slot.transformed(ax.figure.transFigure)
    outer = Bbox.union(drawn_boxes(panel, renderer))
    below = slot.y0 - outer.y0
    if panel.table is not None:
        place = Bbox.from_extents(
            # The numbers at risk stand under the ticks of the plot.
            ax.bbox.x0 if risk else outer.x0,
            outer.y0 - table_height,
            ax.bbox.x1,
            outer.y0 - GAP_POINTS * point,
        )
        panel.table.set_position(place.transformed(ax.figure.transFigure.inverted()))
        below += table_height * panel.table_below + untaken
        if risk:
            outer = Bbox.union([outer, panel.table.get_tightbbox(renderer)])
        else:
            fit_parameter_table(panel.table, renderer)
            cells = [text for text in panel.table.texts if text.get_gid()]
            for text in panel.table.texts:
                if not text.get_gid():
                    text.set_fontsize(min(8.0, cells[0].get_fontsize() + 1))
    return slot.x0 - outer.x0, outer.x1 - slot.x1, below, max(above, outer.y1 - slot.y1)


def widest(sizes: list[float], where: list[bool]) -> float:
    return max((size for size, here in zip(sizes, where, strict=True) if here), default=0.0)


def shared_out(
    length: float,
    spans: list[tuple[int, int]],
    before: list[float],
    after: list[float],
    count: int,
    edges: tuple[float, float],
    pad: float,
) -> tuple[float, float, float]:
    """Share a side of the page between `count` cells and what stands before and after them.

    Returns where the first cell starts and the last ends, as fractions of the side, and the gap
    between two as a fraction of a cell.
    """
    first = edges[0] + widest(before, [start == 0 for start, _ in spans])
    last = edges[1] + widest(after, [end == count - 1 for _, end in spans])
    gap = max(
        (
            pad
            + widest(after, [end == i for _, end in spans])
            + widest(before, [start == i + 1 for start, _ in spans])
            for i in range(count - 1)
        ),
        default=0.0,
    )
    around = first + last + gap * (count - 1)
    # A page too small for its text keeps some plot and what is first, its titles or its y axes.
    # The check reports what then stands outside the page or overlaps.
    cells = max(length - around, 0.15 * length)
    last = max(edges[1], last - (around + cells - length))
    whole = first + last + gap * (count - 1) + cells
    return first / whole, 1 - last / whole, gap * count / cells


def height_of_notes(panels: list[BoardPanel], size: float, renderer: Any) -> float:
    """What the text below the panels takes of the page's height, in inches: of each row its
    highest."""
    rows: dict[int, float] = {}
    for panel in panels:
        write_panel(panel, size, renderer)
        if panel.footer is not None:
            height = panel.footer.get_window_extent(renderer).height / panel.ax.figure.dpi
            rows[panel.rows[1]] = max(height, rows.get(panel.rows[1], 0.0))
    return sum(rows.values())


def lay_out_board(
    figure: Any, panels: list[BoardPanel], size: float, gutter: float, renderer: Any
) -> None:
    """Lay out a figure: its margins and gaps hold what its texts need, the plots get the rest.

    Where that leaves a plot too little, every text of the figure is drawn smaller, down to 6 pt.
    What still has no room is reported by the check before export.
    """
    point = renderer.points_to_pixels(1)
    page, edge = figure.bbox, EDGE_POINTS * point
    # A page wider than a journal's has room to spare. Its panels stand further apart, so that
    # the edge between two can also be taken hold of in the small picture of a phone.
    gap = edge + 0.1 * max(0.0, page.width - JOURNAL_POINTS * point)
    title = figure._suptitle
    heading = title.get_text()
    grid = panels[0].ax.get_subplotspec().get_topmost_subplotspec().get_gridspec()
    columns, rows = [panel.columns for panel in panels], [panel.rows for panel in panels]

    def roomy(panel: BoardPanel) -> bool:
        (left, right), (top, bottom) = panel.columns, panel.rows
        width = page.width / grid.ncols * (right - left + 1)
        height = page.height / grid.nrows * (bottom - top + 1)
        plot = panel.ax.get_subplotspec().get_position(figure).transformed(figure.transFigure)
        if panel.plan and panel.plan["panels"][0].get("riskTable"):
            return bool(panel.ax.bbox.height >= SURVIVAL_SHARE * height)
        return bool(plot.width >= PLOT_SHARE[0] * width and plot.height >= PLOT_SHARE[1] * height)

    for smaller in (size, *(smaller for smaller in TEXT_SIZES if smaller < size)):
        title.set_fontsize(smaller + 3)
        relabel(title, wrapped(heading, (page.width - 2 * edge) / point, smaller + 3))
        title.set(y=1 - edge / page.height, verticalalignment="top")
        # On a page with room the title stands apart from the first panels' own, also to be hit by
        # a finger on the small picture of a phone.
        apart = max(GAP_POINTS * point, 0.03 * page.height)
        over = title.get_window_extent(renderer).height + apart if heading else 0.0
        for _ in range(3):
            needs = [write_panel(panel, smaller, renderer) for panel in panels]
            lefts, rights, belows, aboves = (list(side) for side in zip(*needs, strict=True))
            left, right, wspace = shared_out(
                page.width, columns, lefts, rights, grid.ncols, (edge, edge), gutter * gap
            )
            top, bottom, hspace = shared_out(
                page.height, rows, aboves, belows, grid.nrows, (edge + over, edge), gutter * gap
            )
            figure.subplots_adjust(
                left=left, right=right, bottom=1 - bottom, top=1 - top, wspace=wspace, hspace=hspace
            )
        for panel in panels:
            write_panel(panel, smaller, renderer)
        if all(roomy(panel) for panel in panels):
            break
    for panel in panels:
        name_bracket_lines(panel.ax)
        if panel.plan is None or "orientation" not in panel.plan["panels"][0]:
            thin_y_ticks(panel.ax, renderer)
        if panel.plan is not None:
            drawn = panel.plan["panels"][0]
            if makes_room_for_numbers(drawn) and drawn["axes"]["x"]["scale"] != "category":
                thin_x_ticks(panel.ax, renderer)
            wrap_results(panel.ax, drawn, renderer)
