"""Curves above each other, each lifted by the same step, with their names at their ends."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ..precision import canonical
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result
from .xy import line, observed_x, place_points

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec

#: More curves leave no room for the names and numbers of each.
MAXIMUM_CURVES = 24
#: Between a curve and the one above it, for the number of a peak: a part of the height of the
#: whole drawing, and at most this part of the height of the curves without a step.
ROOM, MOST_ROOM = 0.05, 0.5
#: The zero of each curve is drawn where it is at most this part of their height away from them.
NEAR_ZERO = 0.25
RULE_COLOR, SCALE_COLOR = "#d9dde2", "#333333"
#: In parts of the x axis: where the bar of scale stands, from there to its number, how wide half a
#: letter of it is in a small panel, and how far both reach.
BAR_AT, BAR_GAP, HALF_LETTER, BAR_REACH = 0.02, 0.01, 0.012, 0.2

Curve = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def round_number(value: float, up: bool) -> float:
    """A round number near a positive one: not below it for a step, not above it for a bar."""
    power, near = 10.0 ** math.floor(math.log10(value)), 1 + 1e-9
    if up:
        steps = [factor * power for factor in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)]
        found = next(step for step in steps if step * near >= value)
    else:
        found = max(factor * power for factor in (1, 2, 5) if factor * power <= value * near)
    return float(f"{found:.12g}")


def curve_of(members: list[Result]) -> Curve:
    """Readings by x; those at the same x are joined by their mean."""
    x = np.asarray([item["xValue"] for item in members], dtype=float)
    y = np.asarray([item["value"] for item in members], dtype=float)
    places, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return places, np.bincount(inverse, weights=y) / counts


def reach_over(lower: Curve, upper: Curve) -> float:
    """How far one curve reaches over the next where both have readings; -inf where they do not
    meet."""
    low, high = max(lower[0][0], upper[0][0]), min(lower[0][-1], upper[0][-1])
    if low > high:
        return -math.inf
    x = np.unique(np.concatenate([lower[0], upper[0], [low, high]]))
    x = x[(x >= low) & (x <= high)]
    return float(np.max(np.interp(x, *lower) - np.interp(x, *upper)))


def found_step(curves: list[Curve]) -> float:
    """The smallest round step at which no curve touches the one above it, with room for a line
    of numbers between them."""
    height = max(float(y.max()) for _, y in curves) - min(float(y.min()) for _, y in curves)
    if height <= 0:
        return 1.0
    apart = max((reach_over(a, b) for a, b in itertools.pairwise(curves)), default=0.0)
    # The drawing is as high as its steps and one curve, and the room is a part of all that.
    lifted = ROOM * (len(curves) - 1)
    room = (max(apart, 0.0) + ROOM * height) / (1 - lifted) if lifted < 1 else math.inf
    step = min(room, max(apart, 0.0) + MOST_ROOM * height)
    return round_number(step, up=True)


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    assert spec.offset is not None
    place_points(result, observed_x(result))
    if len(groups) > MAXIMUM_CURVES:
        raise PreparationError(
            "offset-many-curves",
            f"At most {MAXIMUM_CURVES} curves are drawn above each other; here there are "
            f"{len(groups)}.",
            n=len(groups),
            limit=MAXIMUM_CURVES,
        )
    checkpoint()
    curves = [curve_of(groups[group["label"]]) for group in result["groups"]]
    joined = any(
        len(x) < len(groups[group["label"]])
        for (x, _), group in zip(curves, result["groups"], strict=True)
    )
    step = spec.offset.step
    result["offsetCurves"] = {
        "step": found_step(curves) if step is None else step,
        "chosen": step is not None,
        **({"means": True} if joined else {}),
        "curves": [
            {
                "group": group["label"],
                "x": [canonical(value) for value in x.tolist()],
                "y": [canonical(value) for value in y.tolist()],
            }
            for (x, y), group in zip(curves, result["groups"], strict=True)
        ],
    }


def lifted_by(result: Result, zh: bool) -> str:
    step = f"{result['offsetCurves']['step']:.10g}"
    return f"每条曲线比下面一条高 {step}" if zh else f"each curve {step} higher than the one below"


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def method(result: Result, zh: bool) -> str | None:
    fitted = result["offsetCurves"]
    lines = [lifted_by(result, zh)] if len(fitted["curves"]) > 1 else []
    if fitted.get("means"):
        lines.append("同一 X 的多个读数取均值" if zh else "readings at the same X are averaged")
    return sentence(("；" if zh else "; ").join(lines)) or None


def told(result: Result) -> Result:
    """The step, for the view of a chart; the curves are in its plan."""
    lifted = result["offsetCurves"]
    return {"offsetCurves": {"step": lifted["step"], "chosen": lifted["chosen"]}}


def scale_bar(
    curves: list[Mark], step: float, first: float, last: float
) -> tuple[float, float, float]:
    """A bar over the curves at the left, and how high it is: the axis itself has no numbers."""
    across = last - first
    reach = first + BAR_REACH * across
    ends = [curve["y"] for curve in curves]
    everything = [value for values in ends for value in values]
    height = max(everything) - min(everything)
    lengths = [value for value in (step, height / 4) if value > 0]
    length = round_number(min(lengths, default=1.0), up=False)
    under = [
        value
        for curve in curves
        for x, value in zip(curve["x"], curve["y"], strict=True)
        if x <= reach
    ]
    foot = (max(under) if under else min(everything)) + ROOM / 2 * height
    at = first + BAR_AT * across
    return length, at, foot


def plan(context: PlanContext) -> LayerPlan:
    result, lifted = context.result, context.result["offsetCurves"]
    zh = result["spec"]["locale"] == "zh"
    step, curves = lifted["step"], lifted["curves"]
    first = min(curve["x"][0] for curve in curves)
    last = max(curve["x"][-1] for curve in curves)
    built = LayerPlan(
        x_axis={
            "scale": "linear",
            "domain": (first, last),
            # The curves fill the plot from side to side, so that each ends at its name.
            **({"edges": True} if last > first else {}),
            "title": result.get("xField", "X"),
            "grid": False,
            **({"dates": True} if result.get("xKind") == "date" else {}),
        }
    )
    values = [value for curve in curves for value in curve["y"]]
    low, high = min(values), max(values)
    # Readings on a high ground, as of many spectra, would leave no height to themselves.
    grounded = low - NEAR_ZERO * (high - low) <= 0 <= high + NEAR_ZERO * (high - low)
    for index, curve in enumerate(curves):
        name, zero = context.name(curve["group"]) or "", index * step
        color = context.colors[curve["group"]]
        y = [value + zero for value in curve["y"]]
        if grounded:
            built.below.append(
                line(
                    f"offset-zero:{index}",
                    "零线" if zh else "Zero",
                    RULE_COLOR,
                    [first, last],
                    [zero, zero],
                )
                | {"width": 0.8, "markerSize": 0}
            )
        built.above.append(line(f"offset:{index}", name, color, curve["x"], y) | {"markerSize": 0})
        # The name stands where the curve ends, whatever noise its last reading has.
        near = [
            value
            for x, value in zip(curve["x"], y, strict=True)
            if x >= curve["x"][-1] - BAR_AT * 2 * (last - first)
        ]
        built.legend.append(
            {"label": name, "color": color, "symbol": "line", "y": canonical(sum(near) / len(near))}
        )
        built.y_values += y
    if grounded:
        built.y_values += [0.0, (len(curves) - 1) * step]
    length, at, foot = scale_bar(built.above, step, first, last)
    top = foot + length
    built.above.append(
        line("offset:scale", "比例尺" if zh else "Scale", SCALE_COLOR, [at, at], [foot, top])
        | {"width": 1.6, "markerSize": 0}
    )
    low, high = min(built.y_values), max([*built.y_values, top])
    edge = 0.03 * (high - low or 1.0)
    unit = result["unit"]
    title = str(result.get("valueField", unit))
    if len(curves) > 1:
        # Values without a name leave only how the curves are lifted.
        words = lifted_by(result, zh)
        title = title + ("，" if zh else ", ") + words if title else sentence(words)
    built.y_axis = {
        "scale": "linear",
        "domain": (canonical(low - edge), canonical(high + edge)),
        "ticks": [],
        "title": title,
        "niceRule": None,
        "grid": False,
    }
    number = f"{length:.10g}" + (f" {unit}" if unit not in ("", "unspecified") else "")
    built.notes = [
        {
            "kind": "text",
            "x": at + (BAR_GAP + HALF_LETTER * len(number)) * (last - first),
            "y": foot + length / 2,
            "text": number,
            "at": "data",
        }
    ]
    if lifted.get("means"):
        built.disclosures = [
            "同一 X 的多个读数取均值。" if zh else "Readings at the same X are averaged."
        ]
    return built


LAYER = Layer(
    kind="offset_lines",
    title=Text("Offset curves", "错开曲线"),
    short=Text("Offset curves", "错开曲线"),
    options=("offset",),
    roles=("x",),
    x_axis="numeric",
    points=False,
    tests=False,
    readings=True,
    geometry=(),
    limits={"maximumCurves": MAXIMUM_CURVES},
    compute=compute,
    plan=plan,
    told=told,
    method=method,
    y_unit=lambda result: ["offset", result["resultSha256"]],
)
