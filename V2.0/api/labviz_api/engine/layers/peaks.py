"""The peaks of one curve on their baseline, with the residuals under them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ...refusals import PreparationError
from ..fit.peaks import MAX_PEAKS, Estimate, fit_peaks
from ..precision import canonical
from ..stats.units import fit_values
from ..text import Text
from .base import RESIDUALS, Groups, Layer, LayerPlan, Mark, PlanContext, Result
from .xy import observed_x, place_points

if TYPE_CHECKING:
    from ...research_charts import PeakFitSpec, ScientificChartSpec

SHAPES = {
    "gaussian": Text("Gaussian", "高斯"),
    "lorentzian": Text("Lorentzian", "洛伦兹"),
    "pseudo_voigt": Text("Pseudo-Voigt", "伪 Voigt"),
}
PATTERN = Text(
    "The residuals have a pattern: the baseline or the shape does not suit these data, a "
    "peak is missing, or the readings were smoothed, and the errors are larger than stated.",
    "残差有规律：基线或峰形不适合这些数据、漏了峰，或读数被平滑过，实际误差更大。",
)
NAMES = ("centre", "width", "height", "area", "mixture")
FIT_COLOR = "#17191b"
BASELINE_COLOR = "#7a858d"
POINTS = {"color": "#5b6670", "size": 2.2, "opacity": 0.6}
#: A peak is drawn where it is higher than this part of the range of the data.
VISIBLE = 0.002
#: In parts of that range: from a curve to the label over it, between two labels that would meet,
#: and from the data to the residuals. ``LABEL_WIDTH`` is a part of the x axis.
LABEL_GAP, LABEL_STEP, RESIDUAL_GAP, LABEL_WIDTH = 0.06, 0.07, 0.08, 0.06

#: Why the peaks of a curve cannot be fitted: beside others it is drawn without their numbers.
UNFITTED = {
    "fit-nonconvergent": Text("the fit did not converge", "拟合未收敛"),
    "fit-parameter-boundary": Text(
        "a peak or the baseline is not determined by the readings", "读数不足以确定某个峰或基线"
    ),
    "fit-too-few": Text("too few readings", "读数太少"),
    "peaks-indistinct": Text("a peak does not stand out", "某个峰不明显"),
    "peaks-many": Text("too many peaks", "峰太多"),
    "peaks-many-points": Text("too many readings", "读数太多"),
    "peaks-outside": Text("the top of a peak is outside the readings", "峰顶在读数范围之外"),
}
#: A curve that was fitted and has none.
NO_PEAK = Text("no peak stands out", "没有明显的峰")


def no_peaks(found: Result) -> Text | None:
    """Why a curve whose peaks were asked for has none."""
    if "refused" in found:
        return UNFITTED[found["refused"]]
    return None if found["fit"]["components"] else NO_PEAK


def check(spec: ScientificChartSpec) -> None:
    if spec.test is not None:
        raise PreparationError("stats-method-kind", "A chart of peaks compares no groups.")


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    if len(groups) != 1:
        raise PreparationError("peaks-one-curve", "Peaks are fitted to one curve; keep one group.")
    assert spec.peak_fit is not None
    place_points(result, observed_x(result))
    result["peakFit"] = fitted_peaks(next(iter(groups.values())), spec.peak_fit)


def fitted_peaks(members: list[Result], request: PeakFitSpec) -> Result:
    """The peaks of one curve, whatever chart it stands in."""
    x, y = fit_values(members)
    limits = {end: at for end in ("low", "high") if (at := getattr(request, end)) is not None}
    if limits:
        low, high = limits.get("low", -math.inf), limits.get("high", math.inf)
        inside = [(a, b) for a, b in zip(x, y, strict=True) if low <= a <= high]
        x, y = [a for a, _ in inside], [b for _, b in inside]
    fit = fit_peaks(x, y, request.shape, request.baseline, request.positions)
    total = sum(peak.area.value for peak in fit.peaks)

    def rounded(estimate: Estimate) -> Result:
        return {"estimate": canonical(estimate.value), "se": canonical(estimate.se)}

    order = np.argsort(x, kind="stable")
    return {
        "method": "peaks-least-squares-v1",
        "shape": request.shape,
        "baseline": request.baseline,
        "degree": fit.degree,
        # Absent where all of the curve is fitted, as in results stored before 2.9.
        **({"range": limits} if limits else {}),
        # Results stored before 2.9 lack it and keep their words.
        **({"straightCurve": True} if request.baseline == "curve" and fit.degree == 1 else {}),
        "n": fit.n,
        "df": fit.df,
        "rss": canonical(fit.rss),
        "residualSd": canonical(math.sqrt(fit.rss / fit.df)),
        "patterned": fit.patterned,
        "components": [
            {
                "position": canonical(peak.position),
                **{name: rounded(getattr(peak, name)) for name in NAMES},
                "share": canonical(peak.area.value / total),
            }
            for peak in fit.peaks
        ],
        "x": [canonical(value) for value in fit.x.tolist()],
        "baselineCurve": [canonical(value) for value in fit.baseline.tolist()],
        "curves": [[canonical(value) for value in curve.tolist()] for curve in fit.curves],
        "residuals": {
            "x": [x[index] for index in order],
            "y": [canonical(y[index] - float(fit.fitted[index])) for index in order],
        },
    }


def stated(estimate: Result) -> tuple[str, str]:
    """A value to the place of the second digit of its error, and that error."""
    value, se = estimate["estimate"], estimate["se"]
    if not se:
        return f"{value:.5g}", "0"
    places = 1 - math.floor(math.log10(se))
    if places > 6 or max(abs(value), se) >= 1e7:
        digits = max(2, math.floor(math.log10(max(abs(value), se))) + places + 1)
        return f"{value:.{min(digits, 10) - 1}e}", f"{se:.1e}"
    shown = max(0, places)
    return f"{round(value, places):.{shown}f}", f"{round(se, places):.{shown}f}"


def place_label(centre: Result, across: float) -> str:
    """The centre as it can be read off the axis, and no further than its error allows."""
    exact = stated(centre)[0]
    places = max(0, 3 - math.floor(math.log10(across)))
    shorter = f"{centre['estimate']:.{places}f}"
    return min(exact, shorter, key=len)


def told(fitted: Result) -> Result:
    """The numbers of the fit in the words of the figure, without its curves."""
    curves = {"x", "baselineCurve", "curves", "residuals"}

    def with_text(estimate: Result) -> Result:
        value, error = stated(estimate)
        # A mixture that is held at its bound has no error.
        return estimate | {"text": f"{value} ± {error}" if estimate["se"] else value}

    return {name: value for name, value in fitted.items() if name not in curves} | {
        "components": [
            peak | {name: with_text(peak[name]) for name in NAMES} for peak in fitted["components"]
        ]
    }


def named(fitted: Result, zh: bool) -> str:
    shape = getattr(SHAPES[fitted["shape"]], "zh" if zh else "en")
    if not zh:
        return f"{shape} peaks"
    return f"{shape} 峰" if shape[-1].isascii() else f"{shape}峰"


def table(fitted: Result, zh: bool) -> Result:
    return {
        "title": named(fitted, zh),
        "columns": ["峰", "中心 ± 标准误", "半高全宽 ± 标准误", "面积 ± 标准误"]
        if zh
        else ["Peak", "Centre ± SE", "FWHM ± SE", "Area ± SE"],
        "rows": [
            [str(index), *(" ± ".join(stated(peak[name])) for name in ("centre", "width", "area"))]
            for index, peak in enumerate(fitted["components"], 1)
        ],
    }


def fitted_range(fitted: Result, zh: bool) -> str:
    """The part of the x axis that was fitted, and how many readings lie in it."""
    if not (limits := fitted.get("range")):
        return ""
    n, where = fitted["n"], limits_text(limits, zh)
    return f"，只用 X 为 {where}的 {n} 个读数" if zh else f", to the {n} readings with X {where}"


def limits_text(limits: Result, zh: bool) -> str:
    low, high = (f"{limits[end]:.10g}" if end in limits else None for end in ("low", "high"))
    if zh:
        return f"{low} 至 {high}" if low and high else f"{low} 及以上" if low else f"{high} 及以下"
    return f"from {low} to {high}" if low and high else f"from {low} on" if low else f"up to {high}"


def method(fitted: Result, zh: bool) -> str:
    """What was fitted, as a caption and the lines under the chart say it."""
    degree = fitted["degree"]
    if zh:
        under = {0: "水平基线", 1: "直线基线"}.get(degree, f"{degree} 次多项式基线")
        if fitted.get("straightCurve"):
            under = "曲线基线（数据只支持直线）"
        join = " " if under[0].isascii() else ""
        return f"{named(fitted, zh)}与{join}{under}一起用最小二乘法拟合{fitted_range(fitted, zh)}"
    under = {0: "a level baseline", 1: "a straight baseline"}.get(
        degree, f"a polynomial baseline of degree {degree}"
    )
    if fitted.get("straightCurve"):
        under = "a curved baseline, which these data show to be straight"
    how = f"fitted together by least squares{fitted_range(fitted, zh)}"
    return f"{named(fitted, zh)} and {under}, {how}"


def disclosures(fitted: Result, zh: bool) -> list[str]:
    below = "。图下方为同一比例的残差。" if zh else ". Below: residuals on the same scale."
    lines = [method(fitted, zh) + below]
    if fitted["patterned"]:
        lines.append(getattr(PATTERN, "zh" if zh else "en"))
    return lines


def caption(fitted: Result, zh: bool) -> str:
    """The method, and what a reader of the errors has to know, without a full stop at the end."""
    lines = [method(fitted, zh)]
    if fitted["patterned"]:
        lines.append(getattr(PATTERN, "zh" if zh else "en").rstrip("。."))
    return ("。" if zh else ". ").join(lines)


def line(identifier: str, group: str, color: str, x: list[float], y: list[float]) -> Mark:
    return {
        "kind": "polyline",
        "id": identifier,
        "group": group,
        "color": color,
        "width": 1.4,
        "lineStyle": "solid",
        "markerSize": 0,
        "axis": "y",
        "x": x,
        "y": y,
        "decimation": None,
    }


def labels(centres: list[float], tops: list[float], across: float, high: float) -> list[float]:
    """How high each label stands, from left to right, so that no two lie over each other."""
    placed: list[tuple[float, float]] = []
    for centre, top in zip(centres, tops, strict=True):
        y = top + LABEL_GAP * high
        near = sorted(other for x, other in placed if centre - x < LABEL_WIDTH * across)
        for other in near:
            if abs(y - other) < LABEL_STEP * high:
                y = other + LABEL_STEP * high
        placed.append((centre, y))
    return [y for _, y in placed]


def plan(context: PlanContext) -> LayerPlan:
    result, fitted = context.result, context.result["peakFit"]
    zh = result["spec"]["locale"] == "zh"
    x, baseline, curves = fitted["x"], fitted["baselineCurve"], fitted["curves"]
    total = [sum(values) for values in zip(baseline, *curves, strict=True)]
    values = [point["y"] for point in result["points"]]
    # The readings beyond a chosen range are drawn as well.
    places = [point["x"] for point in result["points"]] if "range" in fitted else []
    first, last = min([x[0], *places]), max([x[-1], *places])
    low, high = min([*values, *total]), max([*values, *total])
    reach = high - low
    built = LayerPlan(
        x_axis={
            "scale": "linear",
            "domain": (first, last),
            "title": result.get("xField", "X"),
            "grid": True,
        },
        disclosures=disclosures(fitted, zh),
        points=POINTS,
    )
    centres = [peak["centre"]["estimate"] for peak in fitted["components"]]
    for index, curve in enumerate(curves):
        shown = [i for i, value in enumerate(curve) if value >= VISIBLE * reach]
        if not shown:
            continue
        part = slice(shown[0], shown[-1] + 1)
        built.below.append(
            {
                "kind": "band",
                "id": f"peak:{index}",
                "group": f"峰 {index + 1}" if zh else f"Peak {index + 1}",
                "color": context.series(index),
                "opacity": 0.3,
                "axis": "y",
                "x": x[part],
                "lower": baseline[part],
                "upper": [a + b for a, b in zip(baseline[part], curve[part], strict=True)],
            }
        )
    built.above.append(
        line("fit:baseline", "基线" if zh else "Baseline", BASELINE_COLOR, x, baseline)
        | {"lineStyle": "dashed", "width": 1.0}
    )
    built.above.append(line("fit:total", "拟合" if zh else "Fit", FIT_COLOR, x, total))
    residuals = fitted["residuals"]
    zero = low - RESIDUAL_GAP * reach - max(residuals["y"])
    name = "残差" if zh else "Residuals"
    moved = [zero + value for value in residuals["y"]]
    built.above.append(
        line("fit:zero", name, BASELINE_COLOR, [x[0], x[-1]], [zero, zero]) | {"width": 0.8}
    )
    built.above.append(line(RESIDUALS, name, FIT_COLOR, residuals["x"], moved) | {"width": 0.8})
    if curves:
        built.parameter_tables.append(table(fitted, zh))
    across = last - first
    points = [(point["x"], point["y"]) for point in result["points"]] + list(
        zip(x, total, strict=True)
    )
    tops = [
        max(y for at, y in points if abs(at - centre) <= LABEL_WIDTH / 4 * across)
        for centre in centres
    ]
    heights = labels(centres, tops, across, reach)
    built.notes = [
        {
            "kind": "text",
            "x": centre,
            "y": height,
            "text": place_label(peak["centre"], across),
            "at": "data",
        }
        for centre, height, peak in zip(centres, heights, fitted["components"], strict=True)
    ]
    built.y_values = [*total, *moved, *(height + LABEL_GAP * reach for height in heights)]
    return built


LAYER = Layer(
    kind="peaks",
    title=Text("Peaks", "寻峰"),
    short=Text("Peaks", "寻峰"),
    options=("peak_fit",),
    roles=("x",),
    x_axis="numeric",
    tests=False,
    geometry=(),
    limits={"maximumPeaks": MAX_PEAKS},
    check=check,
    compute=compute,
    plan=plan,
    told=lambda result: {"peakFit": told(result["peakFit"])},
    method=lambda result, zh: caption(result["peakFit"], zh),
    readings=True,
)
