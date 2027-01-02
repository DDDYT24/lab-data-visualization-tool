"""Annotations on a finished plan: text, reference lines, shaded ranges and brackets.

A note is given in data values. The plan adds every other number a renderer would have
to work out (where a bracket's feet end, where a label sits), so preview and export draw
the same thing on any axis scale.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .chart_notes import bracket_label
from .engine.layers import LAYERS
from .engine.layers.grouping import group_domain
from .engine.layers.xy import ends
from .engine.stats.methods import METHODS
from .engine.stats.methods.base import WITHIN_GROUPS
from .figure_spec import BoundBracket, FigurePanel, Layer
from .plan_axes import mark_values
from .plan_ticks import axis_position, axis_value, controlled_axis
from .refusals import PreparationError
from .render_contract import GEOMETRY
from .render_plan import build_research_plan, plan_hash
from .research_tests import awaited_analysis

# A bracket's feet drop by this share of the y axis length.
BRACKET_DROP: float = GEOMETRY["annotation"]["bracketDrop"]
#: The brackets over one place that still leave room for the data: ten groups with their control.
MARK_LEVELS = 9
MarksShown = Literal["all", "control", "none"]
#: From one bracket on a result to the next above it, in drops. A chart's own marks stand further
#: apart than the brackets placed on a figure, whose saved boards keep their look: a label then
#: clears the line and the feet above it.
BRACKET_STEP, MARK_STEP = 2.0, 3.5
#: A letter of a bracket's label along a lying plot, as a share of its height: about 0.017 in the
#: export and up to 0.02 in the preview.
LYING_LETTER = 0.021
STAR_LEGEND = "ns > 0.05   * ≤ 0.05   ** ≤ 0.01   *** ≤ 0.001   **** ≤ 0.0001"


def beside_bracket(domain: Sequence[float], ends: list[float], label: str) -> tuple[float, float]:
    """The middle of the label along a lying bracket and half its length, on the category axis.

    It is centred on its bracket, or moved until it is inside the plot.
    """
    low, high = sorted(domain)
    half = min(len(label) * LYING_LETTER, 1.0) * (high - low) / 2
    return min(max(sum(ends) / 2, low + half), high - half), half


def bracket_reach(
    domain: Sequence[float] | None, ends: list[float], style: str
) -> tuple[float, float]:
    """What a bracket takes of the category axis: a lying one, whose `domain` is given, with its
    label. The longest label of the style counts, so that its place does not wait for the test."""
    left, right = ends
    if domain is None:
        return left, right
    middle, half = beside_bracket(domain, ends, bracket_label(0.0, style))
    return min(left, middle - half), max(right, middle + half)


def comparison(note: BoundBracket, charts: dict[str, Any]) -> tuple[list[float], float]:
    if note.chart_id not in charts:
        raise PreparationError("bracket-chart", "The bracket's chart is missing from this panel.")
    chart = charts[note.chart_id]
    analysis = (chart or {}).get("analysis")
    if not analysis:
        raise PreparationError("bracket-no-analysis", "The bracket's chart has no stored test.")
    result = analysis["result"]
    comparisons = result.get("comparisons") or {}
    if analysis["method"] != note.method or (
        comparisons and comparisons["method"] != note.comparison_method
    ):
        raise PreparationError("bracket-method", "The chart uses a different method.")
    two_sided = analysis["parameters"]["alternative"] == "two-sided"
    family = METHODS[note.method].family
    design = LAYERS[chart["spec"]["kind"]].x_axis
    positions = {g["label"]: g["position"] for g in chart["groups"]}
    cell = {
        (g["label"], c["label"]): c["position"] for g in chart["groups"] for c in g.get("cells", [])
    }
    p = None
    xs: list[float | None] = []
    if comparisons:
        for row in comparisons["rows"]:
            same_pair = row["groups"] == note.pair or (
                two_sided and row["groups"] == note.pair[::-1]
            )
            if same_pair and row.get("at") == note.at:
                p = row["p"]
                break
        if comparisons["method"] in WITHIN_GROUPS:
            xs = [cell.get((note.at, level)) for level in note.pair]
        elif comparisons["method"] == "per_time":
            xs = [cell.get((group, note.at)) for group in note.pair]
        elif design == "group":
            xs = [positions.get(group) for group in note.pair]
    elif note.comparison_method is None:
        groups = [g["group"] for g in analysis["groups"]]
        if (
            family == "paired_readings"
            and groups == [note.at]
            and note.pair == chart["spec"]["pairTimes"]
        ):
            p = result["p"]
            if design == "pairTimes":
                xs = [0.0, 1.0]
        elif (
            family == "two_groups"
            and note.at is None
            and (groups == note.pair or (two_sided and groups == note.pair[::-1]))
        ):
            p = result["p"]
            if design == "group":
                xs = [positions.get(group) for group in note.pair]
    if p is None:
        raise PreparationError("bracket-result-gone", "The chart no longer holds this comparison.")
    p_value = float(p)
    if not math.isfinite(p_value):
        raise PreparationError(
            "bracket-nonfinite-p", "The selected comparison has no finite p-value."
        )
    ends = sorted(x for x in xs if x is not None)
    if len(ends) != 2 or ends[0] == ends[1]:
        raise PreparationError("bracket-unplaceable", "This comparison has no plotted positions.")
    return ends, p_value


def mark_top(mark: dict[str, Any], left: float, right: float) -> float:
    if mark["kind"] == "points":
        return max(
            (y for x, y in zip(mark["x"], mark["y"], strict=True) if left <= x <= right),
            default=-math.inf,
        )
    xs = mark_values(mark, "x")
    if xs and min(xs) <= right and max(xs) >= left:
        return max(mark_values(mark, "y"), default=-math.inf)
    return -math.inf


def control_of(result: dict[str, Any], comparisons: str) -> Any:
    """The control group, or the first level, that the comparisons can be reduced to."""
    if comparisons in WITHIN_GROUPS:
        return result.get("factorLevels", [None])[0]
    spec = result["spec"]
    labels = [group["label"] for group in result["groups"]]
    named = [
        spec["test"]["control"],
        spec["marks"]["control"],
        *(spec.get("comparisonOrder") or []),
    ]
    # The control named for the marks may have been renamed or left out of the data since.
    return next((label for label in named if label and label in labels), labels[0])


def mark_levels(result: dict[str, Any], shown: str, chart_id: str) -> list[list[BoundBracket]]:
    """The brackets of a chart's own test, shorter ones first, in levels that do not touch."""
    analysis = result["analysis"]
    if shown == "none" or analysis["method"] not in METHODS:
        return []
    followed = analysis["result"].get("comparisons")
    family = METHODS[analysis["method"]].family
    control = control_of(result, followed["method"]) if followed else None
    pairs: list[tuple[list[Any], Any]] = []
    if followed:
        pairs = [
            (row["groups"], row.get("at"))
            for row in followed["rows"]
            if shown == "all" or control in row["groups"]
        ]
    elif family == "two_groups":
        pairs = [([group["group"] for group in analysis["groups"]], None)]
    elif family == "paired_readings":
        pairs = [(result["spec"]["pairTimes"], analysis["groups"][0]["group"])]
    lying = result["spec"].get("orientation") == "horizontal"
    domain = group_domain(len(result["groups"])) if lying else None
    waiting = []
    for pair, at in pairs:
        note = BoundBracket(
            chart_id=chart_id,
            method=analysis["method"],
            comparison_method=followed["method"] if followed else None,
            pair=pair,
            at=at,
            label_style=result["spec"]["marks"]["label"],
        )
        try:
            ends, _ = comparison(note, {chart_id: result})
        except PreparationError as error:
            # Levels that the chart does not draw side by side have no place for a bracket.
            if error.code not in {"bracket-unplaceable", "bracket-nonfinite-p"}:
                raise
            continue
        waiting.append((ends, bracket_reach(domain, ends, note.label_style), note))
    waiting.sort(key=lambda item: (round(item[0][1] - item[0][0], 9), item[0][0]))
    levels = []
    while waiting:
        level: list[tuple[list[float], tuple[float, float], BoundBracket]] = []
        later: list[tuple[list[float], tuple[float, float], BoundBracket]] = []
        for item in waiting:
            start, end = item[1]
            touches = any(start <= right and end >= left for _, (left, right), _ in level)
            (later if touches else level).append(item)
        levels.append([note for *_, note in level])
        waiting = later
    return levels


def widest_marks(result: dict[str, Any]) -> MarksShown:
    """The most of a chart's comparisons whose brackets leave room for the data."""
    for shown in ("all", "control"):
        if len(mark_levels(result, shown, "chart")) <= MARK_LEVELS:
            return shown
    return "none"


def marks_left_out(result: dict[str, Any]) -> dict[str, Any] | None:
    """How many comparisons of the test have no bracket though all were asked for, or None."""
    followed = result["analysis"]["result"].get("comparisons")
    if not followed or result["spec"]["marks"]["show"] != "all":
        return None
    total, shown = len(followed["rows"]), result["marksFit"]
    drawn = sum(map(len, mark_levels(result, shown, "chart")))
    if drawn == total:
        return None
    control = control_of(result, followed["method"]) if shown == "control" else None
    return {"total": total, "drawn": drawn, "control": control}


def chart_marks(result: dict[str, Any], chart_id: str) -> list[BoundBracket]:
    """The brackets a chart asks for on its own test, in the order they are stacked."""
    marks = result["spec"].get("marks")
    if marks is None or "analysis" not in result:
        return []
    shown = max(marks["show"], result["marksFit"], key=("all", "control", "none").index)
    return [note for level in mark_levels(result, shown, chart_id) for note in level]


def marked_plan(result: dict[str, Any]) -> dict[str, Any]:
    """The plan of a chart on its own, with the brackets of its test.

    While the test is still computed they are left out, but their room is kept, so that the
    drawing stays where it is when they come.
    """
    plan = build_research_plan(result)
    spec = result["spec"]
    awaited = bool(spec.get("marks") and spec.get("test")) and "analysis" not in result
    if awaited:
        try:
            result = {**result, "analysis": awaited_analysis(result)}
        except PreparationError:
            # Groups are still to be chosen. The comparison says so when it is asked for; until
            # then the chart is drawn, and no bracket is to come.
            return plan
        result["marksFit"] = widest_marks(result)
    marks = chart_marks(result, "chart")
    if not marks:
        return plan
    panel = FigurePanel(id="A", label="A", layers=[Layer(kind="chart", chart_id="chart")])
    brackets = resolve_brackets(
        plan, panel.model_copy(update={"annotations": marks}), {"chart": result}, step=MARK_STEP
    )
    drawn = plan["panels"][0]
    # The line under the chart has room for the levels of the stars, which the plot has not.
    if caption := drawn.pop("legendCaption", None):
        plan["disclosures"].append(caption)
    if awaited:
        plan["planHash"] = plan_hash(plan)
        return plan
    return apply_notes(plan, [drawn.get("notes", []) + brackets])


def bracket_share(automatic: float, offset: float | None) -> float:
    """Where a bound bracket is drawn, as a share of the y axis, feet included."""
    return automatic if offset is None else min(max(automatic + offset, BRACKET_DROP), 1.0)


def resolve_brackets(
    plan: dict[str, Any],
    panel: FigurePanel,
    charts: dict[str, Any],
    automatic: dict[int, float] | None = None,
    step: float = BRACKET_STEP,
) -> list[dict[str, Any]]:
    """Resolve references against this build's immutable layers, after applying axis controls.

    `automatic` takes each bound bracket's height before its offset, as a share of the y axis.
    """
    drawn = plan["panels"][0]
    axis = drawn["axes"]["y"]
    lying = drawn["axes"]["x"]["domain"] if drawn.get("orientation") else None
    scale = axis["scale"]
    low, high = (axis_position(scale, edge) for edge in axis["domain"])
    notes = []
    bound = []
    for annotation in panel.annotations:
        if not isinstance(annotation, BoundBracket):
            notes.append(annotation.model_dump())
            continue
        xs, p = comparison(annotation, charts)
        label = bracket_label(p, annotation.label_style)
        left, right = bracket_reach(lying, xs, annotation.label_style)
        # Include jittered observations at both endpoints, even if the dot falls just outside.
        values = (
            pt["observation"]["value"]
            for chart in charts.values()
            if chart and chart["spec"]["showPoints"]
            for pt in chart["points"]
            if left - 1e-10 <= pt["x"] - pt["jitterOffset"] <= right + 1e-10
        )
        top = max(
            max(values, default=-math.inf),
            max((mark_top(mark, left, right) for mark in drawn["marks"]), default=-math.inf),
        )
        base = axis_position(scale, top) if top > -math.inf else low
        # Each overlapping predecessor contributes a linear constraint in final axis space.
        # Store the base and how many bracket gaps rise above it, then solve for the span.
        bound.append((len(notes), left, right, max(low, base)))
        notes.append({"kind": "bracket", "x": xs, "label": label})
        if annotation.label_style == "stars":
            drawn["legendCaption"] = STAR_LEGEND
    span = high - low

    def rise(level: int) -> float:
        """How many drops the bracket of a level is above what the lowest one clears."""
        return BRACKET_STEP + (level - 1) * step

    constraints: list[tuple[float, float, list[tuple[float, int]]]] = []
    for _, left, right, base in bound:
        levels = {1: base}
        for a, b, previous in constraints:
            if a <= right and b >= left:
                for start, count in previous:
                    levels[count + 1] = max(levels.get(count + 1, low), start)
        constraints.append((left, right, [(start, n) for n, start in levels.items()]))
        for n, start in levels.items():
            span = max(span, (start - low) / (1 - (rise(n) + 1) * BRACKET_DROP))
    if span > high - low:
        if panel.axes.y.domain is not None:
            raise PreparationError("annotation-outside", "The y limits cannot hold the bracket.")
        try:
            domain = [axis["domain"][0], axis_value(scale, low + span)]
        except OverflowError as error:
            raise PreparationError(
                "chart-axis-range", "These values are too extreme to plot."
            ) from error
        drawn["axes"]["y"] = controlled_axis(
            axis, {"scale": scale, "domain": domain, "ticks": panel.axes.y.ticks}, []
        )
    for (index, *_), (_, _, levels_for_note) in zip(bound, constraints, strict=True):
        y = max(start + rise(n) * BRACKET_DROP * span for start, n in levels_for_note)
        annotation = panel.annotations[index]
        assert isinstance(annotation, BoundBracket)
        if automatic is not None:
            automatic[index] = (y - low) / span
        # The brackets above keep their places: they are stacked on the automatic height.
        if annotation.offset is not None:
            y = low + bracket_share((y - low) / span, annotation.offset) * span
        notes[index]["y"] = axis_value(scale, y)
    return notes


def inside(axis: dict[str, Any], *values: float) -> bool:
    low, high = sorted(axis["domain"])
    return all(low <= value <= high for value in values)


def check_note(note: dict[str, Any], axes: dict[str, Any], dimensions: tuple[str, ...]) -> None:
    """Refuse a note that leaves these axes."""
    for name in dimensions:
        line = "y" if note["kind"] == "hline" else "x"
        value = note["value"] if "value" in note and name == line else note.get(name, [])
        if not inside(axes[name], *(value if isinstance(value, list) else [value])):
            raise PreparationError("annotation-outside", "An annotation must lie inside the axes.")


def numbers_are_clear(panel: dict[str, Any], width: float, height: float, size: float) -> bool:
    """Whether the numbers written at places of the data touch no line and none of each other, in
    a plot of this width and height and letters of this size, in points."""
    axes = panel["axes"]["x"], panel["axes"]["y"]
    notes = [note for note in panel.get("notes", []) if note.get("at") == "data"]

    if not notes or any(axis["scale"] not in {"linear", "category"} for axis in axes):
        return True

    def along(axis: dict[str, Any], values: Any, length: float) -> Any:
        low, high = axis["domain"]
        return (np.asarray(values, dtype=float) - low) / (high - low) * length

    lines = []
    for mark in panel["marks"]:
        if mark["kind"] == "polyline" and mark["x"]:
            x, y = along(axes[0], mark["x"], width), along(axes[1], mark["y"], height)
            order = np.argsort(x, kind="stable")
            lines.append((x[order], y[order]))
    # Digits are three quarters of their size high.
    long, half = GEOMETRY["layout"]["names"]["latinEm"] * size, 0.75 * size / 2
    boxes: list[tuple[float, float, float, float]] = []
    for note in notes:
        [x], [y] = along(axes[0], [note["x"]], width), along(axes[1], [note["y"]], height)
        left = x - (0 if note.get("align") == "left" else long * len(note["text"]) / 2)
        right = left + long * len(note["text"])
        for line in lines:
            if (span := ends(line, left, right)) and span[0] < y + half and span[1] > y - half:
                return False
        if any(a < right and left < b and c < y + half and y - half < d for a, b, c, d in boxes):
            return False
        boxes.append((left, right, y - half, y + half))
    return True


def planned_note(
    note: dict[str, Any], x_axis: dict[str, Any], y_axis: dict[str, Any], lying: bool
) -> Any:
    """The note as the plan states it."""
    kind = note["kind"]
    xs: list[float]
    ys: list[float]
    # Floats throughout, so 10 and 10.0 give the same plan hash.
    if kind == "text":
        xs, ys = [float(note["x"])], [float(note["y"])]
    elif kind == "hline":
        xs, ys = [], [float(note["value"])]
    elif kind == "vline":
        xs, ys = [float(note["value"])], []
    elif kind == "rect":
        xs, ys = [float(v) for v in note["x"]], [float(v) for v in note["y"]]
    else:
        xs, ys = [float(v) for v in note["x"]], [float(note["y"])]
    if kind == "text":
        placed = {"kind": kind, "x": xs[0], "y": ys[0], "text": note["text"]}
        return placed | {key: note[key] for key in ("at", "align") if key in note}
    label = note.get("label", "")
    if kind in ("hline", "vline"):
        return {"kind": kind, "value": (ys or xs)[0], "label": label}
    if kind == "rect":
        # The corner nearest the start of the x axis and the end of the y axis: top left.
        left = min(xs, key=lambda value: abs(value - x_axis["domain"][0]))
        top = min(ys, key=lambda value: abs(value - y_axis["domain"][1]))
        return {"kind": kind, "x": xs, "y": ys, "label": label, "labelAt": [left, top]}
    scale = y_axis["scale"]
    start, end = (axis_position(scale, edge) for edge in y_axis["domain"])
    foot = axis_value(scale, axis_position(scale, ys[0]) - (end - start) * BRACKET_DROP)
    if lying:
        middle, _ = beside_bracket(x_axis["domain"], xs, label)
    else:
        middle = sum(axis_position(x_axis["scale"], value) for value in xs) / 2
    return {
        "kind": kind,
        "x": xs,
        "y": ys[0],
        "foot": foot,
        "label": label,
        "labelAt": [axis_value(x_axis["scale"], middle), ys[0]],
    }


def apply_notes(
    plan: dict[str, Any], notes: list[list[dict[str, Any]]], *, own: tuple[str, ...] = ("x", "y")
) -> dict[str, Any]:
    """A copy of the plan with each panel's notes added; no notes returns the plan as it is.

    Apply axis controls first: a note is checked against the axes the panel ends up with. An axis
    that is not the panel's `own` is checked once it is shared, with `check_note`.
    """
    if len(notes) != len(plan["panels"]):
        raise ValueError("One list of annotations per panel is required.")
    if not any(notes):
        return plan
    changed = copy.deepcopy(plan)
    for panel, wanted in zip(changed["panels"], notes, strict=True):
        if not wanted:
            continue
        if panel["axes"]["z"] is not None:
            raise PreparationError("annotation-3d", "A 3D panel takes no annotations.")
        for note in wanted:
            check_note(note, panel["axes"], own)
        panel["notes"] = [
            planned_note(note, panel["axes"]["x"], panel["axes"]["y"], "orientation" in panel)
            for note in wanted
        ]
    changed["planHash"] = plan_hash(changed)
    return changed
