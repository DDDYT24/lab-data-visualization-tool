"""The texts, legends and tables of a drawn panel: measured, broken into lines and placed."""

from __future__ import annotations

import itertools
import re
import textwrap
from typing import Any

from .label_markup import clean_label, prepare_label
from .render_plan_draw import NOTE

SMALLEST_CATEGORY_POINTS = 6.0

# The counts over each bar; the number after it is the axes', then the group's.
COUNT_LABEL = "count-label-"
CONDITION_NAMES = "condition-names"
# The axes with the numbers at risk; on a figure, the label of their panel follows.
RISK_TABLE = "survival-risk-table"
# Chinese characters one by one, other text word by word.
LINE_UNITS = re.compile(r"[\u3000-\u9fff\uff00-\uffef] ?|[^\s\u3000-\u9fff\uff00-\uffef]+ ?")
# Between the axis text and a footer moved below it.
FOOTER_PAD_POINTS = 4.0


def category_labels(panel: dict[str, Any]) -> list[str]:
    """What stands under each x tick: its label, or its conditions and then the label's counts."""
    labels = [clean_label(tick["label"]) for tick in panel["axes"]["x"]["ticks"]]
    if not (rows := panel.get("conditions")):
        return labels
    return [
        "\n".join([*(row["cells"][index] for row in rows), *label.split("\n")[1:]])
        for index, label in enumerate(labels)
    ]


def fit_counts(
    ax: Any, panel: dict[str, Any], renderer: Any, largest: float = NOTE["fontSize"]
) -> None:
    """Keep the counts over each bar within its group's width, so that none is cut or run together.

    They are drawn down to 7 pt on one line, then on further lines rising from the bar.
    Runs before the layout is measured and again after it, from the plan's texts each time.
    """
    notes = panel["notes"][: len(panel["axes"]["x"]["ticks"])]
    places = {(note["x"], note["y"]): i for i, note in enumerate(notes) if note["kind"] == "text"}
    texts = {}
    for text in ax.texts:
        gid = text.get_gid() or ""
        if gid.startswith(COUNT_LABEL):
            texts[int(gid.rsplit("-", 1)[1])] = text
        elif (i := places.get(text.get_position())) is not None:
            text.set_gid(f"{COUNT_LABEL}{ax.figure.axes.index(ax)}-{i}")
            texts[i] = text
    if not texts:
        return
    font = next(iter(texts.values())).get_fontproperties().copy()
    low, high = ax.get_xlim()
    available = 0.88 * ax.bbox.width / abs(high - low)

    def width(line: str) -> float:
        return float(renderer.get_text_width_height_descent(line, font, False)[0])

    size = min(float(NOTE["fontSize"]), largest)
    font.set_size(size)
    tops = panel["marks"][-1]["y1"]
    labels = {i: notes[i]["text"] for i in texts}
    while size > 7 and any(width(label) > available for label in labels.values()):
        size -= 0.5
        font.set_size(size)
    if any(width(label) > available for label in labels.values()):
        parts = {i: label.replace(" / ", " /|").split("|") for i, label in labels.items()}
        while size > SMALLEST_CATEGORY_POINTS and any(
            width(part) > available for row in parts.values() for part in row
        ):
            size -= 0.5
            font.set_size(size)
        for i, row in parts.items():
            lines = [row[0]]
            for part in row[1:]:
                if width(f"{lines[-1]} {part}") <= available:
                    lines[-1] += f" {part}"
                else:
                    lines.append(part)
            labels[i] = "\n".join(lines)
    for i, text in texts.items():
        bar = ax.transData.transform((notes[i]["x"], tops[i]))[1]
        text.set(
            text=labels[i],
            fontsize=size,
            verticalalignment="bottom",
            y=ax.transData.inverted().transform((0, bar + renderer.points_to_pixels(3)))[1],
            clip_on=False,
        )


def wrap_results(ax: Any, panel: dict[str, Any], renderer: Any) -> None:
    """Break a text written across the plot where the plot is narrower than it."""
    places = {(note["x"], note["y"]) for note in panel.get("notes", []) if note["kind"] == "text"}
    if "orientation" in panel:
        places = {(y, x) for x, y in places}
    available = ax.bbox.width - renderer.points_to_pixels(8)
    for text in ax.texts:
        if text.get_position() not in places:
            continue
        box = text.get_window_extent(renderer)
        if box.width <= available:
            continue
        font, lines = text.get_fontproperties(), []
        for row in text.get_text().split("\n"):
            lines.append("")
            for word in LINE_UNITS.findall(row):
                line = lines[-1] + word
                width = renderer.get_text_width_height_descent(line, font, False)[0]
                if lines[-1] and width > available:
                    lines[-1] = lines[-1].rstrip()
                    lines.append(word)
                else:
                    lines[-1] = line
        # Further lines go down from where the single line stood, inside the plot.
        top = ax.transData.inverted().transform((box.x0, box.y1))[1]
        text.set(text="\n".join(lines), verticalalignment="top", y=top)


def draw_risk_table(axis: Any, panel: dict[str, Any]) -> None:
    """Write the numbers at risk, each under its tick of the plot above."""
    x_axis, risk = panel["axes"]["x"], panel["riskTable"]
    rows = risk["rows"]
    axis.set_axis_off()
    axis.set_gid(RISK_TABLE)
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


def fit_parameter_table(axis: Any, renderer: Any) -> None:
    """Size columns by measured text and use the space in each row down to 5 pt."""
    cells = [text for text in axis.texts if (text.get_gid() or "").startswith("fit-column-")]
    gap = renderer.points_to_pixels(3)
    row_height = axis.bbox.height / axis.get_ylim()[1]
    size = min(8.0, max(5.0, row_height / renderer.points_to_pixels(1.3)))
    while True:
        widths = [0.0] * 4
        for text in cells:
            text.set_fontsize(size)
            column = int(text.get_gid()[-1])
            widths[column] = max(widths[column], text.get_window_extent(renderer).width)
        if sum(widths) + gap * 4 <= axis.bbox.width or size <= 5:
            break
        size = max(5.0, size - 0.5)
    starts = [sum(widths[:i]) + i * gap for i in range(4)]
    for text in cells:
        text.set_x(starts[int(text.get_gid()[-1])] / axis.bbox.width)
        text.set_ha("left")


def thin_y_ticks(ax: Any, renderer: Any) -> None:
    """Keep the endpoints and as many labels between them as a very short plot can show."""
    ticks = ax.get_yticklabels()
    if not ticks:
        return
    line = max(8.0, 1.25 * ticks[0].get_fontsize())
    capacity = max(2, int(ax.bbox.height / renderer.points_to_pixels(line)))
    if len(ticks) > capacity:
        shown = {round(i * (len(ticks) - 1) / (capacity - 1)) for i in range(capacity)}
        for i, tick in enumerate(ticks):
            tick.set_visible(i in shown)


def thin_x_ticks(ax: Any, renderer: Any) -> None:
    """Keep every second label, or every third and so on, where the numbers of a narrow plot
    would run into each other."""
    boxes = [tick.get_window_extent(renderer) for tick in ax.get_xticklabels()]
    apart = renderer.points_to_pixels(2)
    for every in range(1, len(boxes) + 1):
        shown = sorted(boxes[::every], key=lambda box: float(box.x0))
        if all(a.x1 + apart <= b.x0 for a, b in itertools.pairwise(shown)):
            break
    for index, tick in enumerate(ax.get_xticklabels()):
        tick.set_visible(index % every == 0)


def redraw_legend(ax: Any, names: list[str], size: float, columns: int) -> Any:
    """The same legend with its names in another size and number of columns."""
    old = ax.get_legend()
    font = old.get_texts()[0].get_fontproperties().copy()
    font.set_size(size)
    legend = ax.legend(
        old.legend_handles,
        names,
        ncols=columns,
        prop=font,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
    )
    legend.set_zorder(old.get_zorder())
    legend.set_in_layout(old.get_in_layout())
    for text in legend.get_texts():
        prepare_label(text)
    return legend


def axis_text_bottom(ax: Any, renderer: Any) -> float:
    """The lowest edge, in pixels, of the axis text and of a legend kept under the plot."""
    # Measuring also places the axis title, which follows the tick labels.
    below = ax.xaxis.get_tightbbox(renderer)
    bottom = float(below.y0) if below is not None else float(ax.bbox.y0)
    if (legend := ax.get_legend()) and legend.get_in_layout():
        box = legend.get_window_extent(renderer)
        if box.y1 < ax.bbox.y0:
            bottom = min(bottom, float(box.y0))
    return bottom


def drop_legend(ax: Any, renderer: Any) -> bool:
    """Keep the legend under a count chart within the plot's width and below the axis text."""
    from matplotlib.transforms import offset_copy

    legend, below = ax.get_legend(), ax.xaxis.get_tightbbox(renderer)
    if legend is None or below is None:
        return False
    names = [text.get_text() for text in legend.get_texts()]
    size = float(legend.get_texts()[0].get_fontsize())
    columns, length = min(4, len(names)), max(map(len, names))
    while legend.get_window_extent(renderer).width > ax.bbox.width and length > 4:
        # Smaller first, then fewer columns, then the names on several lines.
        if size > 8:
            size = 8.0
        elif columns > 1:
            columns -= 1
        else:
            length = max(4, length - 2)
        rows = ["\n".join(textwrap.wrap(name, length)) for name in names]
        legend = redraw_legend(ax, rows, size, columns)
    if not legend.get_in_layout() or not legend.get_window_extent(renderer).overlaps(below):
        return False
    offset = (below.y0 - ax.bbox.y0) / renderer.points_to_pixels(1) - FOOTER_PAD_POINTS
    legend.borderaxespad = 0
    legend.set_bbox_to_anchor(
        (0.5, 0), transform=offset_copy(ax.transAxes, ax.figure, y=offset, units="points")
    )
    return True


def drop_footer(ax: Any, footer: Any, renderer: Any) -> None:
    """Put a footer just below the axis text, at a distance the plot's height does not change."""
    from matplotlib.transforms import offset_copy

    drop = ax.bbox.y0 - axis_text_bottom(ax, renderer)
    offset = -drop / renderer.points_to_pixels(1) - FOOTER_PAD_POINTS
    footer.set_y(0)
    footer.set_transform(offset_copy(ax.transAxes, ax.figure, y=offset, units="points"))
