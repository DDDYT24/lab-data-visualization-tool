"""Axis placement and ticks: the rules every plan builder shares. Nothing here reads a plan.

An axis states its scale, and both renderers place every coordinate with `axis_position`, so a
log panel is the same picture in preview and export.
"""

from __future__ import annotations

import itertools
import math
import sys
from typing import Any

from .dates import date_labels, date_ticks
from .refusals import PreparationError
from .render_contract import GEOMETRY

AXIS_NICE_RULE = GEOMETRY["axis"]["rule"]
# Matplotlib's default data margin, kept so new plans frame data as rc.2 charts did.
AXIS_MARGIN = GEOMETRY["axis"]["margin"]
AXIS_MAX_TICKS = GEOMETRY["axis"]["maxTicks"]
# The axes of a 3D chart are drawn short and at an angle, so they hold fewer labels.
AXIS_MAX_TICKS_3D = GEOMETRY["axis"]["maxTicks3d"]
AXIS_STEP_MULTIPLES = GEOMETRY["axis"]["stepMultiples"]
# Below this span, relative to the values, ticks cannot be told apart: treat them as one value.
AXIS_MIN_RELATIVE_SPAN = GEOMETRY["axis"]["minRelativeSpan"]
# Labels stay in plain digits for these powers of ten, where Matplotlib also leaves them plain.
AXIS_PLAIN_EXPONENTS = range(
    GEOMETRY["axis"]["plainExponents"][0], GEOMETRY["axis"]["plainExponents"][1] + 1
)
# Symlog is linear near zero: position = sign(v) * log10(1 + |v| / threshold).
SYMLOG_THRESHOLD: float = GEOMETRY["axis"]["symlogThreshold"]
# A tick set by hand at a third is written with this many digits more than its step needs.
CHOSEN_EXTRA_DIGITS = 6
PLAIN_CONTROL = {"scale": "linear", "domain": None, "ticks": None}


def tick_labels(values: list[float], step: float) -> list[str]:
    """Labels that stand alone; very large or small values carry their own exponent."""
    top = math.floor(math.log10(max(abs(value) for value in values)))
    if top in AXIS_PLAIN_EXPONENTS:
        digits = max(0, -math.floor(math.log10(step)))
        labels = [f"{value:.{digits}f}" for value in values]
    else:
        digits = max(0, top - math.floor(math.log10(step)))
        parts = [f"{value:.{digits}e}".split("e") for value in values]
        labels = [
            f"{mantissa}e{int(power)}" if value else "0"
            for value, (mantissa, power) in zip(values, parts, strict=True)
        ]
    # U+2212 is the minus sign Matplotlib prints, rather than a hyphen.
    return [label.replace("-", "\u2212") for label in labels]


def states(label: str, value: float, step: float) -> bool:
    """Whether a tick's label gives its value, up to what no reader of the axis could see."""
    return abs(float(label.replace("\u2212", "-")) - value) <= step * 1e-6


def chosen_labels(values: list[float]) -> list[str]:
    """Labels of ticks set by hand: as many digits as their distance needs, and more until each
    label gives its value. The steps of `axis_ticks` never need more; 2.5 or 12.5 do."""
    step = min(b - a for a, b in itertools.pairwise(values))
    for more in range(CHOSEN_EXTRA_DIGITS + 1):
        labels = tick_labels(values, step / 10**more)
        if all(states(label, value, step) for label, value in zip(labels, values, strict=True)):
            break
    return labels


def nice_axis(low: float, high: float) -> tuple[tuple[float, float], list[dict[str, Any]]]:
    """Frame the data as Matplotlib does; tick at the smallest 1/2/5 x 10^k step that fits."""
    if high - low <= max(abs(low), abs(high)) * AXIS_MIN_RELATIVE_SPAN:
        low -= abs(low) * AXIS_MARGIN or AXIS_MARGIN
        high += abs(high) * AXIS_MARGIN or AXIS_MARGIN
    margin = (high - low) * AXIS_MARGIN
    low, high = low - margin, high + margin
    if not sys.float_info.min <= high - low < math.inf:
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    return (low, high), axis_ticks(low, high)


def bar_domain(low: float, high: float) -> tuple[float, float]:
    """Bars grow from zero, so the axis starts there and only the far end gets a margin."""
    (start, end), _ = nice_axis(low, high)
    if low < high:
        start = 0.0 if low == 0 else start
        end = 0.0 if high == 0 else end
    return start, end


def axis_ticks(low: float, high: float, limit: int = AXIS_MAX_TICKS) -> list[dict[str, Any]]:
    """Tick a finished domain; a shared axis uses this after panels merge their domains."""
    magnitude = 10.0 ** math.floor(math.log10((high - low) / limit))
    # A 10x step always fits: the span is under `limit` of them.
    for multiple in AXIS_STEP_MULTIPLES:
        step = multiple * magnitude
        start = math.ceil(low / step - 1e-9)
        end = math.floor(high / step + 1e-9)
        if end - start + 1 <= limit:
            break
    digits = max(0, -math.floor(math.log10(step)))
    # Integer multiples avoid accumulated floating error; rounding removes representation noise.
    values = [round(i * step, digits) + 0.0 for i in range(start, end + 1)]
    labels = tick_labels(values, step)
    return [{"value": value, "label": label} for value, label in zip(values, labels, strict=True)]


def value_ticks(axis: dict[str, Any], low: float, high: float) -> list[dict[str, Any]]:
    """The ticks of a linear axis between new ends; no half on an axis that counts."""
    ticks = axis_ticks(low, high)
    if not axis.get("whole"):
        return ticks
    return [
        {**tick, "label": tick["label"].removesuffix(".0")}
        for tick in ticks
        if float(tick["value"]).is_integer()
    ]


def axis_position(scale: str, value: float) -> float:
    """Where a value sits along an axis, in the units the axis is linear in."""
    if scale == "log10":
        return math.log10(value)
    if scale == "symlog":
        return math.copysign(math.log10(1 + abs(value) / SYMLOG_THRESHOLD), value)
    return value


def axis_value(scale: str, position: float) -> float:
    if scale == "log10":
        return float(10.0**position)
    if scale == "symlog":
        return math.copysign((10.0 ** abs(position) - 1) * SYMLOG_THRESHOLD, position)
    return position


def scale_label(value: float) -> str:
    """One tick label that stands alone: plain digits where they stay short."""
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    if exponent in AXIS_PLAIN_EXPONENTS:
        text = f"{value:.10f}".rstrip("0").rstrip(".")
    else:
        mantissa = f"{value / 10.0**exponent:.6f}".rstrip("0").rstrip(".")
        text = f"{mantissa}e{exponent}"
    return text.replace("-", "−")


def thinned(values: list[float], limit: int = AXIS_MAX_TICKS) -> list[float]:
    return values[:: max(1, math.ceil(len(values) / limit))]


def decade_ticks(scale: str, low: float, high: float) -> list[float]:
    """Powers of ten inside the domain; 2 and 5 times them when under two decades fit.

    May return fewer than two values: the caller then falls back to evenly spaced ticks.
    """
    if scale == "symlog":
        first = math.ceil(math.log10(SYMLOG_THRESHOLD))
        top = math.ceil(math.log10(max(abs(low), abs(high), SYMLOG_THRESHOLD)))
        decades = [10.0**power for power in range(first, top + 1)]
        # Each side is thinned on its own, so the ticks stay mirrored and zero stays.
        side = (AXIS_MAX_TICKS - 1) // 2
        below = thinned([value for value in decades if low <= -value <= high], side)
        above = thinned([value for value in decades if low <= value <= high], side)
        zero = [0.0] if low <= 0 <= high else []
        return [-value for value in reversed(below)] + zero + above
    first, last = math.floor(math.log10(low)), math.ceil(math.log10(high))
    candidates = [10.0**power for power in range(first, last + 1)]
    if sum(low <= value <= high for value in candidates) < 2:
        candidates = sorted(
            multiple * 10.0**power for power in range(first - 1, last + 1) for multiple in (1, 2, 5)
        )
    return thinned([value for value in candidates if low <= value <= high])


#: A dose of 0 has no place on a log axis. It stands this many times below the lowest dose, and
#: the break of the axis halfway between. Only that dose counts, so panels of the same doses agree.
ZERO_DOSE_BELOW = 5.0


def zero_dose(lowest: float) -> dict[str, float]:
    return {"at": lowest / ZERO_DOSE_BELOW, "breakAt": lowest / math.sqrt(ZERO_DOSE_BELOW)}


def move_x(marks: list[dict[str, Any]], old: float, new: float) -> None:
    """Put what stands at one X at another: a dose of 0 has its place on a log axis only."""
    for mark in marks:
        if isinstance(mark.get("x"), list):
            mark["x"] = [new if x == old else x for x in mark["x"]]


def zero_dose_words(zero: dict[str, float]) -> tuple[str, str]:
    """Both places in three digits, rounded so that a limit or tick typed from them is taken."""
    words = []
    for key, whole in (("at", math.floor), ("breakAt", math.ceil)):
        digits = 2 - math.floor(math.log10(zero[key]))
        words.append(scale_label(whole(zero[key] * 10.0**digits) / 10.0**digits))
    return words[0], words[1]


def controlled_axis(
    axis: dict[str, Any], control: dict[str, Any], values: list[float]
) -> dict[str, Any]:
    """The axis a control asks for; the plain control leaves the axis as it was built."""
    if not control:
        return axis
    control = {**PLAIN_CONTROL, "scale": axis["scale"], **control}
    limits, chosen_ticks = control["domain"], control["ticks"]
    if (limits is not None and not limits[0] < limits[1]) or (
        chosen_ticks is not None
        and (
            len(chosen_ticks) < 2
            or any(a >= b for a, b in zip(chosen_ticks, chosen_ticks[1:], strict=False))
        )
    ):
        raise PreparationError(
            "axis-control-invalid", "Axis limits and ticks must increase, with at least two ticks."
        )
    if axis["scale"] == "category":
        raise PreparationError("axis-control-category", "A category axis has no scale or limits.")
    scale, zero = control["scale"], axis.get("zero")
    if zero:
        # Its place belongs to the axis, also where only the curve is drawn.
        values = [zero["at"], *values]
    if axis.get("dates") and scale != "linear":
        raise PreparationError("axis-date-scale", "An axis of dates keeps its even scale.")
    if scale == "log10" and any(value <= 0 for value in values):
        raise PreparationError(
            "axis-log-nonpositive", "A log axis cannot show zero or negative values."
        )
    if control["domain"] is not None:
        low, high = (float(value) for value in control["domain"])
    elif scale == "linear" or not values:
        low, high = axis["domain"]
    else:
        start, end = (axis_position(scale, edge) for edge in (min(values), max(values)))
        margin = (end - start) * AXIS_MARGIN or AXIS_MARGIN
        try:
            low, high = axis_value(scale, start - margin), axis_value(scale, end + margin)
        except OverflowError:
            low, high = -math.inf, math.inf
    # The same bound the built axes keep: a span that is not a finite, positive float has no ticks.
    if not sys.float_info.min <= high - low < math.inf:
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    if zero:
        # 0 is always told, so it may stand among the chosen ticks.
        chosen_ticks = chosen_ticks and [value for value in chosen_ticks if value != 0]
        if not 0 < low <= zero["at"] or min([high, *(chosen_ticks or [])]) <= zero["breakAt"]:
            at, break_at = zero_dose_words(zero)
            raise PreparationError(
                "axis-zero-dose",
                "Limits and ticks must leave the dose 0 and its break in sight.",
                at=at,
                breakAt=break_at,
            )
    elif scale == "log10" and low <= 0:
        raise PreparationError("axis-log-nonpositive", "A log axis needs limits above zero.")
    if axis.get("ticks") == [] and not axis.get("dates"):
        # Its heights are no values, so no number stands at them.
        ticks, rule = [], None
    elif chosen_ticks is not None:
        chosen = [float(value) for value in chosen_ticks]
        if any(not low <= value <= high for value in chosen):
            raise PreparationError("axis-ticks-outside", "Every tick must lie inside the axis.")
        if axis.get("dates"):
            labels = date_labels(chosen)
        elif scale == "linear":
            labels = chosen_labels(chosen)
        else:
            labels = [scale_label(value) for value in chosen]
        ticks = [{"value": v, "label": label} for v, label in zip(chosen, labels, strict=True)]
        rule = None
    elif axis.get("dates"):
        ticks, rule = date_ticks(low, high), None
    elif scale == "linear":
        # The rule names how the whole axis was framed; a manual domain was not framed by it.
        rule = AXIS_NICE_RULE if control["domain"] is None else None
        ticks = value_ticks(axis, low, high)
    else:
        start = zero["breakAt"] if zero else low
        decades = decade_ticks(scale, start, high)
        # A domain that holds under two round values gets evenly spaced ticks instead.
        ticks = (
            [{"value": value, "label": scale_label(value)} for value in decades]
            if len(decades) >= 2
            else axis_ticks(start, high)
        )
        rule = None
    if zero:
        ticks = [{"value": zero["at"], "label": "0"}, *ticks]
    return {**axis, "scale": scale, "domain": [low, high], "ticks": ticks, "niceRule": rule}
