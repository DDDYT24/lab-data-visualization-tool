"""Curves above each other, each lifted by the same step, with their names at their ends."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ..precision import canonical
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result
from .peaks import UNFITTED, fitted_peaks, limits_text, named, no_peaks, place_label
from .peaks import told as told_peaks
from .xy import Curve, ends, line, observed_x, place_points

if TYPE_CHECKING:
    from ...research_charts import PeakFitSpec, ScientificChartSpec

#: More curves leave no room for the names and numbers of each.
MAXIMUM_CURVES = 24
#: Of a reading or a step.
LARGEST = 1e300
#: Between a curve and the one above it, for the number of a peak: a part of the height of the
#: whole drawing, and at most this part of the height of the curves without a step.
ROOM, MOST_ROOM = 0.05, 0.5
#: The same where each peak has its number, and from a peak to the middle of its number and from
#: there to its end. In parts of the x axis: half of a letter of one.
MOST_PEAK_ROOM = 1.0
PEAK_ROOM, NUMBER_GAP, HALF_NUMBER, PEAK_LETTER = 0.07, 0.04, 0.025, 0.008
#: Of the fit of a curve, what only a chart of its own draws.
DRAWN_ALONE = {"x", "baselineCurve", "curves", "residuals"}
#: The zero of each curve is drawn where it is at most this part of their height away from them.
NEAR_ZERO = 0.25
RULE_COLOR, SCALE_COLOR = "#d9dde2", "#333333"
#: In parts of the x axis: where the bar of scale stands, from there to its number, how wide half a
#: letter of it is in a small panel, and how far both reach.
BAR_AT, BAR_GAP, HALF_LETTER, BAR_REACH = 0.02, 0.01, 0.012, 0.2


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
    """Readings by x; those at the same x are joined by their mean, the only numbers here that are
    not readings."""
    x = np.asarray([item["xValue"] for item in members], dtype=float)
    y = np.asarray([item["value"] for item in members], dtype=float)
    places, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=y) / counts
    joined = counts > 1
    means[joined] = [canonical(value) for value in means[joined].tolist()]
    return places, means


def reach_over(lower: Curve, upper: Curve) -> float:
    """How far one curve reaches over the next where both have readings; -inf where they do not
    meet."""
    low, high = max(lower[0][0], upper[0][0]), min(lower[0][-1], upper[0][-1])
    if low > high:
        return -math.inf
    x = np.unique(np.concatenate([lower[0], upper[0], [low, high]]))
    x = x[(x >= low) & (x <= high)]
    return float(np.max(np.interp(x, *lower) - np.interp(x, *upper)))


def width_of(peak: Result, across: float) -> tuple[str, float, float]:
    """The number of a peak, and from where to where it stands."""
    text, centre = place_label(peak["centre"], across), peak["centre"]["estimate"]
    half = PEAK_LETTER * len(text) * across
    return text, centre - half, centre + half


def shows_zero(low: float, high: float) -> bool:
    """Readings on a high ground, as of many spectra, would leave no height to themselves."""
    return low - NEAR_ZERO * (high - low) <= 0 <= high + NEAR_ZERO * (high - low)


def peaks_over(curves: list[Curve], fits: list[Result], zero: bool) -> float:
    """How far the peaks reach over the curves above and their zero lines, as wide as their
    numbers are, for each step between them."""
    across = max(float(x[-1]) for x, _ in curves) - min(float(x[0]) for x, _ in curves)
    most = -math.inf
    for index, (lower, fitted) in enumerate(zip(curves, fits, strict=True)):
        for peak in fitted.get("fit", {}).get("components", []):
            _, left, right = width_of(peak, across)
            if (own := ends(lower, left, right)) is None:
                continue
            for steps, upper in enumerate(curves[index + 1 :], 1):
                if above := ends(upper, left, right):
                    reach = own[1] - (min(above[0], 0.0) if zero else above[0])
                    most = max(most, reach / steps)
    return most


def found_step(curves: list[Curve], fits: list[Result] | None = None) -> float:
    """The smallest round step at which no curve touches one above it, with room for a line
    of numbers between them. Where peaks are fitted it has room for the number of each, unless
    that would leave little height to the curves."""
    low, high = min(float(y.min()) for _, y in curves), max(float(y.max()) for _, y in curves)
    height = high - low
    if height <= 0:
        return 1.0
    # Curves over different parts of the x axis let one further below reach a later one.
    apart = 0.0
    for (i, lower), (j, upper) in itertools.combinations(enumerate(curves), 2):
        apart = max(apart, reach_over(lower, upper) / (j - i))

    def whole(reach: float, room: float) -> float:
        # The drawing is as high as its steps and one curve, and the room is a part of all that.
        lifted = room * (len(curves) - 1)
        return (reach + room * height) / (1 - lifted) if lifted < 1 else math.inf

    step = min(whole(apart, ROOM), apart + MOST_ROOM * height)
    if fits:
        reach = max(apart, peaks_over(curves, fits, shows_zero(low, high)))
        numbered = whole(reach, PEAK_ROOM)
        if numbered <= reach + MOST_PEAK_ROOM * height:
            step = max(step, numbered)
    return round_number(step, up=True)


def peaks_of(members: list[Result], request: PeakFitSpec) -> Result:
    """The fit of one curve as the chart of that curve alone has it, or why there is none."""
    try:
        fitted = fitted_peaks(members, request)
    except PreparationError as error:
        if error.code not in UNFITTED:
            raise
        return {"refused": error.code}
    return {"fit": {name: value for name, value in fitted.items() if name not in DRAWN_ALONE}}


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
    for along in range(2):
        # Far above any measurement: neither a step nor an axis of such numbers can be reckoned.
        if max(float(np.abs(curve[along]).max()) for curve in curves) > LARGEST:
            raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    joined = any(
        len(x) < len(groups[group["label"]])
        for (x, _), group in zip(curves, result["groups"], strict=True)
    )
    step, request = spec.offset.step, spec.offset.peak_fit
    if step is not None and step > LARGEST:
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    fits = (
        [peaks_of(groups[group["label"]], request) for group in result["groups"]] if request else []
    )
    result["offsetCurves"] = {
        "step": found_step(curves, fits) if step is None else step,
        "chosen": step is not None,
        **({"means": True} if joined else {}),
        "curves": [
            {
                "group": group["label"],
                "x": x.tolist(),
                "y": y.tolist(),
                **({"peakFit": fits[index]} if fits else {}),
            }
            for index, ((x, y), group) in enumerate(zip(curves, result["groups"], strict=True))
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
    if request := result["spec"]["offset"].get("peakFit"):
        lines.append(fitted_by(request, zh))
        lines += [*doubtful(result, zh), *without_peaks(result, zh)]
    return sentence(("；" if zh else "; ").join(lines)) or None


def named_curve(group: str | None, zh: bool) -> str:
    return group if group is not None else "未声明分组" if zh else "Undeclared"


def without_peaks(result: Result, zh: bool) -> list[str]:
    names = [
        named_curve(curve["group"], zh)
        for curve in result["offsetCurves"]["curves"]
        if "peakFit" in curve and no_peaks(curve["peakFit"])
    ]
    if not names:
        return []
    return [
        ("未拟合出峰：" if zh else "no peaks were fitted to: ") + ("、" if zh else ", ").join(names)
    ]


def doubtful(result: Result, zh: bool) -> list[str]:
    """The curves whose fit leaves a pattern, as a chart of one of them says of itself."""
    rough = [
        named_curve(curve["group"], zh)
        for curve in result["offsetCurves"]["curves"]
        if (fit := curve["peakFit"].get("fit")) and fit["components"] and fit.get("patterned")
    ]
    if not rough:
        return []
    names = ("、" if zh else ", ").join(rough)
    if zh:
        return [f"以下曲线的残差有规律，峰的实际误差更大：{names}"]
    return [
        "the residuals of these curves have a pattern, so the errors of their peaks are larger "
        f"than stated: {names}"
    ]


def fitted_by(request: Result, zh: bool) -> str:
    """How the peaks were fitted, in the words of the chart of one curve."""
    limits = {end: request[end] for end in ("low", "high") if request.get(end) is not None}
    where, peaks = limits_text(limits, zh) if limits else "", named(request, zh)
    if zh:
        under = {"constant": "水平基线", "line": "直线基线", "curve": "曲线基线"}
        only = f"，只用 X 为 {where}的读数" if where else ""
        return f"每条曲线各自用最小二乘法拟合{peaks}与{under[request['baseline']]}{only}"
    under = {"constant": "a level", "line": "a straight", "curve": "a curved"}
    only = f", to the readings with X {where}" if where else ""
    return (
        f"{peaks} and {under[request['baseline']]} baseline, fitted to each curve by least "
        f"squares{only}"
    )


def told(result: Result) -> Result:
    """The step and the peaks, for the view of a chart; the curves are in its plan."""
    lifted = result["offsetCurves"]
    peaks = [
        {"group": curve["group"]}
        | ({"fit": told_peaks(found["fit"])} if "fit" in found else {"refused": found["refused"]})
        | ({"without": {"en": why.en, "zh": why.zh}} if (why := no_peaks(found)) else {})
        for curve in lifted["curves"]
        if (found := curve.get("peakFit"))
    ]
    shown = {"step": lifted["step"], "chosen": lifted["chosen"]}
    return {"offsetCurves": shown | ({"peakFit": peaks} if peaks else {})}


def numbers(
    curves: list[Mark], rules: list[Mark], fits: list[Result], across: float, height: float
) -> tuple[list[Result], int]:
    """The centre of each peak over it, and how many have no place that is clear of all curves,
    of their zero lines and of the other numbers."""
    placed: list[tuple[float, float, float, float]] = []
    notes, crowded = [], 0
    half = HALF_NUMBER * height
    drawn = [(np.asarray(mark["x"]), np.asarray(mark["y"])) for mark in [*curves, *rules]]

    for own, fitted in enumerate(fits):
        for peak in fitted.get("fit", {}).get("components", []):
            text, left, right = width_of(peak, across)
            reached = [ends(curve, left, right) for curve in drawn]
            if (over := reached[own]) is None:
                crowded += 1
                continue
            y = over[1] + NUMBER_GAP * height
            for _ in range(3):
                met = [b for b in placed if b[0] < right and left < b[1] and b[2] < y + half]
                met = [b for b in met if y - half < b[3]]
                if not met:
                    break
                y = max(b[3] for b in met) + half
            if met or any(
                span and span[0] <= y + half and span[1] >= y - half
                for index, span in enumerate(reached)
                if index != own
            ):
                crowded += 1
                continue
            placed.append((left, right, y - half, y + half))
            notes.append(
                {
                    "kind": "text",
                    "x": peak["centre"]["estimate"],
                    "y": y,
                    "text": text,
                    "at": "data",
                }
            )
    return notes, crowded


def left_out(crowded: int, zh: bool) -> list[str]:
    """How many numbers have no room."""
    if not crowded:
        return []
    if zh:
        return [f"有 {crowded} 个峰的位置因没有空位未标出"]
    one = crowded == 1
    return [
        f"{crowded} peak{' has' if one else 's have'} no room for {'its' if one else 'their'} "
        "number"
    ]


def scale_bar(
    curves: list[Mark], notes: list[Result], step: float, first: float, last: float, unit: str
) -> tuple[float, float, float, str]:
    """A bar over the curves at the left, how high it is and its number: the axis itself has
    none."""
    across = last - first
    everything = [value for curve in curves for value in curve["y"]]
    height = max(everything) - min(everything)
    lengths = [value for value in (step, height / 4) if value > 0]
    length = round_number(min(lengths, default=1.0), up=False)
    number = f"{length:.10g}" + (f" {unit}" if unit not in ("", "unspecified") else "")
    # What is below the bar and all of its number.
    reach = first + max(BAR_REACH, BAR_AT + BAR_GAP + 2 * HALF_LETTER * len(number)) * across
    drawn = [(np.asarray(curve["x"]), np.asarray(curve["y"])) for curve in curves]
    under = [span[1] for curve in drawn if (span := ends(curve, first, reach))]
    under += [
        note["y"] + HALF_NUMBER * height for note in notes if note["x"] <= reach + 0.05 * across
    ]
    foot = (max(under) if under else min(everything)) + ROOM / 2 * height
    at = first + BAR_AT * across
    return length, at, foot, number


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
    grounded = shows_zero(low, high)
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
    height = max(built.y_values) - min(built.y_values)
    fits = [curve.get("peakFit", {}) for curve in curves]
    notes, crowded = numbers(built.above, built.below, fits, last - first, height)
    built.y_values += [note["y"] + HALF_NUMBER * height for note in notes]
    unit = result["unit"]
    length, at, foot, number = scale_bar(built.above, notes, step, first, last, unit)
    top = foot + length
    built.above.append(
        line("offset:scale", "比例尺" if zh else "Scale", SCALE_COLOR, [at, at], [foot, top])
        | {"width": 1.6, "markerSize": 0}
    )
    low, high = min(built.y_values), max([*built.y_values, top])
    edge = 0.03 * (high - low or 1.0)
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
    built.notes = [
        *notes,
        {
            "kind": "text",
            "x": at + BAR_GAP * (last - first),
            "y": foot + length / 2,
            "text": number,
            "at": "data",
            "align": "left",
        },
    ]
    if lifted.get("means"):
        built.disclosures = [
            "同一 X 的多个读数取均值。" if zh else "Readings at the same X are averaged."
        ]
    if request := result["spec"]["offset"].get("peakFit"):
        built.disclosures += [
            sentence(text) + ("。" if zh else ".")
            for text in [
                fitted_by(request, zh),
                *doubtful(result, zh),
                *left_out(crowded, zh),
                *without_peaks(result, zh),
            ]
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
