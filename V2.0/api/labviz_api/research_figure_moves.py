"""Moving a part of a drawn figure: how far it may go, and the spec that puts it there.

Places are fractions of the whole figure, from its left and top edges, as the element boxes are.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field

from .figure_spec import (
    SMALLEST_RATIO,
    Annotation,
    AnyFigure,
    BoundBracket,
    FigureSpec,
    LineNote,
    Pair,
    RectNote,
    TextNote,
    panel_cells,
)
from .plan_notes import BRACKET_DROP, bracket_share
from .plan_ticks import axis_position, axis_value
from .research_contract import ResearchModel

#: A part of a figure: its kind, its panel's label, and its place among the panel's annotations
#: or among the edges between columns or rows.
PartKey = tuple[str, str | None, int | None]
#: A moved value is rounded, but never by more than this on the page.
ROUNDING_INCHES = 0.05 / 25.4
#: An edge is dragged no closer to its neighbour than this share of the average size. A figure may
#: go lower, which leaves room for margins that change with a column's width; on a journal column
#: the layout of a panel narrower than this jumps, and no size puts its edge in between.
REACHED_RATIO = 0.4


class FigureMove(ResearchModel):
    """A drop: the part of `figure` that was moved, and how far, in fractions of the figure."""

    figure: AnyFigure
    kind: Literal["legend", "note", "columnEdge", "rowEdge"]
    panel: str | None = Field(default=None, max_length=1)
    index: int | None = Field(default=None, ge=0)
    by: Annotated[list[Annotated[float, Field(ge=-1, le=1)]], Field(min_length=2, max_length=2)]

    @property
    def part(self) -> PartKey:
        return self.kind, self.panel, self.index


@dataclass(frozen=True)
class Movable:
    """A part as it is drawn. `change` gives the spec with the part moved by a distance, and the
    one field that differs."""

    at: tuple[float, float]
    #: The furthest it goes to the left, right, top and bottom.
    reach: tuple[float, float, float, float]
    change: Callable[[FigureSpec, float, float], tuple[FigureSpec, dict[str, Any]]]


def reach_within(
    at: tuple[float, float], across: tuple[float, float], down: tuple[float, float]
) -> tuple[float, float, float, float]:
    """How far a place may go to stay between these edges; not at all where it is outside."""
    return (
        min(0.0, min(across) - at[0]),
        max(0.0, max(across) - at[0]),
        min(0.0, min(down) - at[1]),
        max(0.0, max(down) - at[1]),
    )


@dataclass(frozen=True)
class Scale:
    """One axis of a drawn panel, between two figure fractions. Vertical ones run upwards, so
    their `start` is the lower edge."""

    name: str
    low: float
    high: float
    start: float
    end: float
    inches: float

    def share(self, value: float) -> float:
        low, high = axis_position(self.name, self.low), axis_position(self.name, self.high)
        return (axis_position(self.name, value) - low) / (high - low)

    def place(self, value: float) -> float:
        return self.start + self.share(value) * (self.end - self.start)

    def moved(self, value: float, by: float) -> float:
        """The value `by` away on the figure, in as few digits as keep its place."""

        def at(share: float) -> float:
            low, high = axis_position(self.name, self.low), axis_position(self.name, self.high)
            return axis_value(self.name, low + share * (high - low))

        share = min(1.0, max(0.0, self.share(value) + by / (self.end - self.start)))
        # The smaller step of the two directions: a log axis is not even.
        step = ROUNDING_INCHES / (abs(self.end - self.start) * self.inches)
        exact = at(share)
        size = min(abs(at(share + step) - exact), abs(at(share - step) - exact))
        if size > 0 and math.isfinite(size):
            exact = round(exact, -math.floor(math.log10(size)))
        # Rounding may leave the axis, which refuses the annotation.
        return float(min(max(exact, min(self.low, self.high)), max(self.low, self.high)))


def with_note(figure: FigureSpec, panel: int, index: int, note: Annotation) -> FigureSpec:
    changed = figure.model_copy(deep=True)
    changed.panels[panel].annotations[index] = note
    return changed


def movable_note(
    note: Annotation, panel: int, index: int, x: Scale, y: Scale, automatic: float | None
) -> Movable:
    """Lines and brackets move across their axis only; text and shaded ranges anywhere."""
    if isinstance(note, TextNote):
        at = x.place(note.x), y.place(note.y)
        reach = reach_within(at, (x.start, x.end), (y.start, y.end))
    elif isinstance(note, RectNote):
        lefts, tops = sorted(x.place(v) for v in note.x), sorted(y.place(v) for v in note.y)
        at = lefts[0], tops[0]
        reach = reach_within(
            at,
            (min(x.start, x.end), max(x.start, x.end) - (lefts[1] - lefts[0])),
            (min(y.start, y.end), max(y.start, y.end) - (tops[1] - tops[0])),
        )
    elif isinstance(note, LineNote) and note.kind == "vline":
        at = x.place(note.value), y.end
        reach = reach_within(at, (x.start, x.end), (at[1], at[1]))
    elif isinstance(note, LineNote):
        at = x.start, y.place(note.value)
        reach = reach_within(at, (at[0], at[0]), (y.start, y.end))
    else:
        share = (
            bracket_share(automatic or 0.0, note.offset)
            if isinstance(note, BoundBracket)
            else y.share(note.y)
        )
        at = x.start, y.start + share * (y.end - y.start)
        # The feet stay inside the axes as well.
        foot = y.start + BRACKET_DROP * (y.end - y.start)
        reach = reach_within(at, (at[0], at[0]), (foot, y.end))

    def change(figure: FigureSpec, dx: float, dy: float) -> tuple[FigureSpec, dict[str, Any]]:
        fields: dict[str, Any]
        if isinstance(note, TextNote):
            fields = {"x": x.moved(note.x, dx), "y": y.moved(note.y, dy)}
        elif isinstance(note, RectNote):
            fields = {"x": [x.moved(v, dx) for v in note.x], "y": [y.moved(v, dy) for v in note.y]}
        elif isinstance(note, LineNote):
            axis, by = (x, dx) if note.kind == "vline" else (y, dy)
            fields = {"value": axis.moved(note.value, by)}
        elif isinstance(note, BoundBracket):
            wanted = share + dy / (y.end - y.start)
            fields = {"offset": round(min(1.0, max(-1.0, wanted - (automatic or 0.0))), 4)}
        else:
            fields = {"y": y.moved(note.y, dy)}
        placed = type(note).model_validate(note.model_dump(by_alias=False) | fields)
        return with_note(figure, panel, index, placed), {
            "annotation": placed.model_dump(mode="json")
        }

    return Movable(at, reach, change)


def turned(part: Movable) -> Movable:
    """A part of a lying panel: what it does along x and y, seen on the page."""
    left, right, top, bottom = part.reach
    return Movable(
        part.at[::-1],
        (top, bottom, left, right),
        lambda figure, dx, dy: part.change(figure, dy, dx),
    )


def movable_legend(
    box: tuple[float, float, float, float], frame: tuple[float, float, float, float], panel: int
) -> Movable:
    """A legend goes anywhere on the figure."""
    left, top, width, height = box
    frame_left, frame_top, frame_width, frame_height = frame

    def change(figure: FigureSpec, dx: float, dy: float) -> tuple[FigureSpec, dict[str, Any]]:
        at = [
            round((left + dx - frame_left) / frame_width, 4),
            round(1 - (top + dy - frame_top) / frame_height, 4),
        ]
        at = [min(50.0, max(-50.0, share)) for share in at]
        changed = figure.model_copy(deep=True)
        changed.panels[panel].legend_at = at
        return changed, {"legendAt": at}

    return Movable((left, top), reach_within((left, top), (0, 1 - width), (0, 1 - height)), change)


def movable_edge(kind: str, index: int, ratios: list[float], at: float, unit: float) -> Movable:
    """The edge after a column or row. The two beside it share its movement and the others stay.

    `unit` is the size, as a fraction of the figure, of a ratio of one.
    """
    total = sum(ratios)
    smallest, reached = (share * total / len(ratios) for share in (SMALLEST_RATIO, REACHED_RATIO))
    before = min(0.0, (reached - ratios[index]) * unit)
    after = max(0.0, (ratios[index + 1] - reached) * unit)
    vertical = kind == "rowEdge"

    def change(figure: FigureSpec, dx: float, dy: float) -> tuple[FigureSpec, dict[str, Any]]:
        share = (dy if vertical else dx) / unit
        both = ratios[index] + ratios[index + 1]
        size = min(max(ratios[index] + share, smallest), both - smallest)
        moved = [*ratios]
        # A mean of one, so that the numbers read as "times the average".
        scale = len(ratios) / total
        moved[index], moved[index + 1] = size, both - size
        moved = [round(ratio * scale, 4) for ratio in moved]
        field = "row_ratios" if vertical else "column_ratios"
        changed = figure.model_copy(deep=True)
        setattr(changed.layout, field, moved)
        return changed, {"rowRatios" if vertical else "columnRatios": moved}

    return Movable(
        (0.0, at) if vertical else (at, 0.0),
        (0.0, 0.0, before, after) if vertical else (before, after, 0.0, 0.0),
        change,
    )


def edge_runs(spec: FigureSpec, kind: str) -> list[tuple[int, list[int], list[int]]]:
    """Each edge between two columns (or rows) with the panels that end and start on it.

    An edge that a wide panel crosses is taken along its first unbroken stretch.
    """
    cells = panel_cells(spec)
    layout = spec.layout
    across = kind == "rowEdge"
    count, length = (layout.rows, layout.cols) if across else (layout.cols, layout.rows)
    found = []
    for index in range(count - 1):
        ends: list[int] = []
        starts: list[int] = []
        for line in range(length):
            here = [
                panel
                for panel, (row, column, tall, wide) in enumerate(cells)
                if (column <= line < column + wide if across else row <= line < row + tall)
            ]
            end = [p for p in here if cells[p][1 - across] + cells[p][3 - across] == index + 1]
            start = [p for p in here if cells[p][1 - across] == index + 1]
            if end and start:
                ends += [p for p in end if p not in ends]
                starts += [p for p in start if p not in starts]
            elif ends:
                break
        if ends:
            found.append((index, ends, starts))
    return found


def movable_parts(
    figure: Any,
    grid: Any,
    axes: list[Any],
    legends: list[Any],
    spec: FigureSpec,
    plans: list[dict[str, Any] | None],
    automatic: list[dict[int, float]],
    size: tuple[float, float],
    renderer: Any,
) -> dict[PartKey, Movable]:
    """The parts of a finished layout that can be moved. `size` is the figure in inches without
    the fit tables below its panels, which is what the grid divides."""
    width, height = figure.get_size_inches()
    pixels = figure.bbox.width, figure.bbox.height
    parts: dict[PartKey, Movable] = {}
    for i, (ax, legend, panel, plan) in enumerate(
        zip(axes, legends, spec.panels, plans, strict=True)
    ):
        box = ax.get_position()
        left, below, right, above = (float(edge) for edge in box.extents)
        frame = left, 1 - above, right - left, above - below
        if legend is not None:
            drawn = legend.get_window_extent(renderer)
            placed = (
                float(drawn.x0 / pixels[0]),
                float(1 - drawn.y1 / pixels[1]),
                float(drawn.width / pixels[0]),
                float(drawn.height / pixels[1]),
            )
            parts["legend", panel.label, None] = movable_legend(placed, frame, i)
        if plan is None or not panel.annotations:
            continue
        scales = plan["panels"][0]["axes"]
        (low, high), (bottom, top) = ax.get_xlim(), ax.get_ylim()
        lying = "orientation" in plan["panels"][0]
        across, up = (scales["y"], scales["x"]) if lying else (scales["x"], scales["y"])
        x = Scale(across["scale"], float(low), float(high), left, right, width)
        y = Scale(up["scale"], float(bottom), float(top), 1 - below, 1 - above, height)
        for index, note in enumerate(panel.annotations):
            place = automatic[i].get(index)
            parts["note", panel.label, index] = (
                turned(movable_note(note, i, index, y, x, place))
                if lying
                else movable_note(note, i, index, x, y, place)
            )
    bottoms, tops, lefts, rights = grid.get_grid_positions(figure)
    for kind, ratios, edges, sizes in (
        ("columnEdge", spec.layout.column_ratios, rights, rights - lefts),
        # Measured down from the top, in the figure with its tables.
        ("rowEdge", spec.layout.row_ratios, (1 - bottoms) * size[1] / height, tops - bottoms),
    ):
        across = kind == "rowEdge"
        shares = ratios or [1.0] * len(edges)
        for index, _, _ in edge_runs(spec, kind):
            unit = float(sizes[index] / shares[index] * (size[1] / height if across else 1))
            parts[kind, None, index] = movable_edge(kind, index, shares, float(edges[index]), unit)
    return parts


def edge_elements(
    spec: FigureSpec, boxes: dict[PartKey, list[float]]
) -> list[tuple[PartKey, list[float]]]:
    """Where an edge can be taken hold of: in the middle of the room between the panels' text."""
    labels = [panel.label for panel in spec.panels]

    def extent(panel: int, kinds: tuple[str, ...]) -> list[list[float]]:
        return [box for kind in kinds if (box := boxes.get((kind, labels[panel], None)))]

    found: list[tuple[PartKey, list[float]]] = []
    for kind in ("columnEdge", "rowEdge"):
        # Along the edge and across it: 0 is the horizontal side of a box, 1 the vertical one.
        side = 1 if kind == "rowEdge" else 0
        before = ("panel", "xAxis") if side else ("panel",)
        after = ("panel", "panelTitle", "panelLabel") if side else ("panel", "yAxis")
        for index, ends, starts in edge_runs(spec, kind):
            near = max(b[side] + b[side + 2] for p in ends for b in extent(p, before))
            far = min(b[side] for p in starts for b in extent(p, after))
            frames = [b for p in (*ends, *starts) for b in extent(p, ("panel",))]
            start = min(b[1 - side] for b in frames)
            length = max(b[1 - side] + b[3 - side] for b in frames) - start
            middle = (near + far) / 2
            box = [start, middle, length, 0.0] if side else [middle, start, 0.0, length]
            found.append(((kind, None, index), box))
    return found


def clamped(part: Movable, by: Pair) -> tuple[float, float]:
    left, right, top, bottom = part.reach
    return min(max(by[0], left), right), min(max(by[1], top), bottom)
