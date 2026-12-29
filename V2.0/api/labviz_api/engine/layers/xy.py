"""Observed numeric coordinates, per-x summaries, and saved Pearson overlays."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from ...refusals import PreparationError
from ..fit import lines
from ..fit.nonlinear import LOGISTIC, METHOD, Model, fit_model
from ..stats.fit_comparison import (
    INTERVALS_METHOD,
    UNIT_METHOD,
    compare_ec50_by_unit,
    undetermined_mark,
)
from ..stats.methods import METHODS
from ..stats.units import (
    are_means,
    fit_values,
    given_errors,
    kind_of_weights,
    several_means,
    summarize,
)
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result
from .counts import weight_text

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec


X_POOLING_FAMILIES = {"two_groups", "groups", "two_factor", "one_sample"}


BAND_OPACITY = 0.18
#: The line of a fit in the legend where no group and no number names it.
MICHAELIS_MENTEN = Text("Michaelis–Menten", "Michaelis–Menten")
UNNAMED = {
    "linear": Text("Linear fit", "线性拟合"),
    "quadratic": Text("Quadratic fit", "二次拟合"),
    "cubic": Text("Cubic fit", "三次拟合"),
    "logarithmic": Text("Logarithmic fit", "对数拟合"),
    "power": Text("Power fit", "幂函数拟合"),
}


def observed_x(result: Result) -> list[float]:
    x_values = [point["observation"].get("xValue") for point in result["points"]]
    if any(x is None or not math.isfinite(x) for x in x_values):
        raise PreparationError("chart-xy-x-missing", "Map finite numeric X for every observation.")
    return x_values


def place_points(result: Result, x_values: list[float]) -> None:
    result["jitterMethod"] = "none"
    for point, x in zip(result["points"], x_values, strict=True):
        point.update(x=x, jitterOffset=0.0)


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    if spec.summary not in {"none", "mean", "mean_sd", "mean_sem", "mean_ci95"}:
        raise PreparationError("chart-xy-summary", "Choose a mean summary or raw points for XY.")
    if (
        not spec.show_points
        and spec.summary == "none"
        and spec.fit is None
        and (spec.test is None or spec.test.method != "pearson")
    ):
        raise PreparationError("chart-xy-empty", "Show raw points, means, or a Pearson fit.")
    x_values = observed_x(result)
    single_x_test = (
        spec.test is not None
        and spec.auc is None
        and METHODS[spec.test.method].family in X_POOLING_FAMILIES
    )
    if spec.fit is None and len(set(x_values)) < 2 and not single_x_test:
        raise PreparationError("chart-xy-x-distinct", "XY needs at least two distinct X values.")
    place_points(result, x_values)
    if spec.fit is not None:
        fit_curves(result, groups, spec)
    for group in result["groups"]:
        if spec.summary == "none":
            continue
        by_x: dict[float, list[Result]] = defaultdict(list)
        for item in groups[group["label"]]:
            by_x[item["xValue"]].append(item)
        group["xySummaries"] = [
            {"x": x, **summarize(items, spec.summary, spec.summary_unit)}
            for x, items in sorted(by_x.items())
        ]


def r2_text(value: float) -> str:
    """Four digits, but never a whole 1 for a line that misses its points."""
    text = f"{value:.4g}"
    return "> 0.9999" if text == "1" and value < 1 else text


def fit_curves(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    request = spec.fit
    assert request is not None
    if request.compare_ec50 and len(groups) != 2:
        raise PreparationError(
            "fit-comparison-kind", "EC50 comparison needs exactly two 4PL curves."
        )
    if request.model == LOGISTIC:
        result["xScale"] = "log10"
    frozen = []
    weighed = kind_of_weights(groups) if request.weights else None
    for group in result["groups"]:
        label = group["label"]
        members = groups[label]
        x, y = fit_values(members)
        if len(x) < len(members) and are_means(members):
            # Means named as repeats of one sample would be averaged without their errors and n.
            most = max(Counter(item["xValue"] for item in members).values())
            raise several_means(most)
        if request.model in lines.LINE_MODELS:
            errors = given_errors(members, weighed) if weighed else None
            fit = asdict(
                lines.fit_line(request.model, x, y, request.confidence, request.band, errors)
            )
            if request.band is None:
                del fit["lower"], fit["upper"]
        else:
            fit = asdict(fit_model(cast(Model, request.model), x, y, request.confidence))
            if not fit["undetermined"]:
                # Absent as in the charts of earlier versions, whose results stay byte for byte.
                del fit["undetermined"]
        frozen.append(
            {
                **fit,
                "group": label,
                "inputObservationIds": sorted(item["id"] for item in members),
            }
        )
    result["fits"] = {
        "method": lines.METHOD if request.model in lines.LINE_MODELS else METHOD,
        **request.model_dump(),
        **({"weightedBy": weighed} if weighed else {}),
        "curves": frozen,
    }
    if request.compare_ec50:
        order = spec.comparison_order or [curve["group"] for curve in frozen]
        ordered = {group: groups[group] for group in order}
        per_unit, reason = compare_ec50_by_unit(ordered, request.confidence)
        if per_unit is not None:
            result["fitComparison"] = {
                "method": UNIT_METHOD,
                "methodVersion": "ec50-per-unit-welch-v1",
                "analysisUnit": "experimental_unit",
                "result": per_unit,
            }
        else:
            result["fitComparison"] = {
                "method": INTERVALS_METHOD,
                "methodVersion": "ec50-intervals-v1",
                "analysisUnit": "observation",
                "result": {
                    **dict.fromkeys(("statistic", "df", "p", "exact", "estimate")),
                    "curveEc50s": curve_ec50s(frozen, order, request.confidence),
                },
                "ec50NotCompared": reason,
            }


def curve_ec50s(curves: list[Result], order: list[str | None], confidence: float) -> list[Result]:
    """The EC50 of each group's own curve with the interval of that fit."""
    by_group = {
        curve["group"]: next(row for row in curve["parameters"] if row["name"] == "EC50")
        for curve in curves
    }
    doubtful = {curve["group"] for curve in curves if "EC50" in curve.get("undetermined", ())}
    return [
        {
            "group": group,
            "ec50": by_group[group]["estimate"],
            "lower": by_group[group]["lower"],
            "upper": by_group[group]["upper"],
            "level": confidence,
            **({"undetermined": True} if group in doubtful else {}),
        }
        for group in order
    ]


def notices(
    result: Result, zh: bool, name: Callable[[str | None], str | None] = lambda group: group
) -> list[str]:
    """What a reader of the fitted numbers has to know: which of them the data do not determine."""
    comma, stop = ("、", "；") if zh else (", ", "; ")
    found, numbers = [], 0
    for curve in (result.get("fits") or {}).get("curves", []):
        if names := curve.get("undetermined"):
            group = name(curve["group"]) if curve["group"] is not None else None
            around = "" if group is None else f"（{group}）" if zh else f" ({group})"
            found.append(comma.join(names) + around)
            numbers += len(names)
    lines = []
    if found:
        these, errors = (
            ("this number", "Its error is too large for it")
            if numbers == 1
            else ("these numbers", "Their errors are too large for them")
        )
        lines.append(
            f"数据定不出拟合曲线的这些数值：{stop.join(found)}。误差太大，不宜引用。"
            if zh
            else f"The data do not determine {these} of the fitted curve"
            f"{'s' if len(found) > 1 else ''}: {stop.join(found)}. {errors} to be quoted."
        )
    compared = (result.get("analysis") or {}).get("result") or {}
    if count := sum(unit.get("undetermined", False) for unit in compared.get("unitEc50s", [])):
        units = "experimental unit" if count == 1 else "experimental units"
        lines.append(
            f"组间比较用到的 EC50 中，有 {count} 个实验单位的数据定不出自己的 EC50。"
            if zh
            else f"The comparison uses the EC50 of every unit, and the data of {count} {units} "
            "do not determine it."
        )
    return lines


def fit_table(fits: Result, context: PlanContext) -> Result:
    zh = context.result["spec"]["locale"] == "zh"
    level = f"{fits['confidence'] * 100:g}%"
    rows = []
    for curve in fits["curves"]:
        for parameter in curve["parameters"]:
            doubtful = parameter["name"] in curve.get("undetermined", ())
            rows.append(
                [
                    context.name(curve["group"])
                    if curve["group"] is not None
                    else ("全部" if zh else "All"),
                    parameter["name"] + (undetermined_mark(zh) if doubtful else ""),
                    f"{parameter['estimate']:.5g} ± {parameter['se']:.5g}",
                    f"[{parameter['lower']:.5g}, {parameter['upper']:.5g}]",
                ]
            )
        if curve.get("r2") is not None:
            told = r2_text(curve["r2"]) if fits["model"] in lines.LINE_MODELS else None
            rows.append([rows[-1][0], "R²", told or f"{curve['r2']:.4g}", ""])
    title = "拟合参数" if zh else "Fit parameters"
    if fits["model"] in lines.EQUATIONS:
        title += ("：" if zh else ": ") + lines.EQUATIONS[fits["model"]]
    return {
        "title": title,
        "columns": [
            "分组" if zh else "Group",
            "参数" if zh else "Parameter",
            "估计 ± 标准误" if zh else "Estimate ± SE",
            f"{level} 置信区间" if zh else f"{level} CI",
        ],
        "rows": rows,
    }


#: Places from left to right and the values there.
Curve = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def ends(curve: Curve, left: float, right: float) -> tuple[float, float] | None:
    """How low and high a curve is between two places."""
    x, y = curve
    left, right = max(left, float(x[0])), min(right, float(x[-1]))
    if left > right:
        return None
    inside = np.concatenate([np.interp([left, right], x, y), y[(x >= left) & (x <= right)]])
    return float(inside.min()), float(inside.max())


def line(
    identifier: str, label: str, color: str, x: list[float], y: list[float], *, fit: bool = False
) -> Mark:
    return {
        "kind": "polyline",
        "id": identifier,
        "group": label,
        "color": color,
        "width": 1.5,
        "lineStyle": "dashed" if fit else "solid",
        "markerSize": 0 if fit else 4,
        "axis": "y",
        "x": x,
        "y": y,
        "decimation": None,
    }


def plan(context: PlanContext) -> LayerPlan:
    result = context.result
    points = result["points"]
    built = LayerPlan(
        x_axis={
            "scale": result.get("xScale", "linear"),
            "domain": (min(p["x"] for p in points), max(p["x"] for p in points)),
            "title": result.get("xField", "X"),
            "grid": True,
            **({"dates": True} if result.get("xKind") == "date" else {}),
        }
    )
    fits = result.get("fits")
    if fits:
        locale = result["spec"]["locale"]
        zh = locale == "zh"
        built.parameter_tables.append(fit_table(fits, context))
        built.disclosures += notices(result, zh, context.name)
        if shaded := band_text(fits, zh):
            built.disclosures.append(shaded + ("。" if zh else "."))
        for position, curve in enumerate(fits["curves"]):
            group = curve["group"]
            color = context.colors[group]
            legend_parameters = ", ".join(
                f"{row['name']} {'未确定' if zh else 'not determined'}"
                if row["name"] in curve.get("undetermined", ())
                else f"{row['name']} = {row['estimate']:.4g}"
                for row in curve["parameters"]
                if row["name"] in {"k", "t½", "EC50"}
            )
            if fits.get("equation"):
                told = {row["name"]: row["estimate"] for row in curve["parameters"]}
                legend_parameters = lines.equation(fits["model"], told, curve["x"], curve["y"])
                if curve["r2"] is not None:
                    told_r2 = r2_text(curve["r2"])
                    legend_parameters += f", R² {'' if told_r2[0] == '>' else '= '}{told_r2}"
            name = context.name(group) if group is not None else ""
            label = " · ".join(part for part in (name, legend_parameters) if part)
            if not label:
                label = str(getattr(UNNAMED.get(fits["model"], MICHAELIS_MENTEN), locale))
            built.legend.append({"label": label, "color": color, "symbol": "dashed"})
            built.below.append(
                line(f"xy-fit:{position}", label, color, curve["x"], curve["y"], fit=True)
            )
            built.y_values.extend(curve["y"])
            if "lower" in curve:
                built.below.insert(
                    position,
                    {
                        "kind": "band",
                        "id": f"xy-band:{position}",
                        "group": label,
                        "color": color,
                        "opacity": BAND_OPACITY,
                        "axis": "y",
                        "x": curve["x"],
                        "lower": curve["lower"],
                        "upper": curve["upper"],
                    },
                )
                built.y_values.extend((min(curve["lower"]), max(curve["upper"])))
    for group in result["groups"]:
        label = group["label"]
        name, color = context.name(label), context.colors[label]
        cells = group.get("xySummaries", [])
        joined = result["spec"].get("joinMeans", True)
        if cells:
            x = [cell["x"] for cell in cells]
            y = [cell["summary"] for cell in cells]
            means = line(f"xy-mean:{group['position']}", name, color, x, y)
            if not joined and len(x) > 1:
                means["breaks"] = list(range(1, len(x)))
            elif result.get("xScale") == "log10" and x[0] == 0 and len(x) > 1:
                # A dose of 0 stands apart on a log axis.
                means["breaks"] = [1]
            built.above.append(means)
            built.y_values.extend(y)
            barred = [cell for cell in cells if "error" in cell]
            if barred:
                built.above.append(
                    {
                        "kind": "errorbar",
                        "id": f"xy-error:{group['position']}",
                        "group": name,
                        "color": color,
                        "width": 1.2,
                        "capSize": 3,
                        "opacity": 1.0,
                        "axis": "y",
                        "x": [cell["x"] for cell in barred],
                        "y": [cell["summary"] for cell in barred],
                        "error": [cell["error"] for cell in barred],
                    }
                )
                built.y_values.extend(bound for cell in barred for bound in cell["interval"])
        if (
            fits is None
            and (cells or result["spec"]["showPoints"])
            and (label is not None or len(result["groups"]) > 1)
        ):
            built.legend.append(
                {
                    "label": name,
                    "color": color,
                    "symbol": "line" if cells and joined else "marker",
                }
            )
    regression = result.get("xyRegression")
    # On a log axis a line that begins at a dose of 0 has no place to begin.
    if regression and not (result.get("xScale") == "log10" and regression["x"][0] == 0):
        analysis = result["analysis"]
        estimate = analysis["result"]["estimate"]
        label = f"Pearson r = {estimate['value']:.4g}"
        if estimate["lower"] is not None and estimate["upper"] is not None:
            level = estimate["level"] * 100
            confidence = "CI" if result["spec"]["locale"] == "en" else "置信区间"
            label += (
                f" ({level:g}% {confidence} [{estimate['lower']:.4g}, {estimate['upper']:.4g}])"
            )
        built.result_text = label
        if fits and fits["model"] == "linear" and len(fits["curves"]) == 1:
            # One line is enough: the fitted one, whose numbers stand in the table.
            return built
        group = analysis["groups"][0]["group"]
        built.below.append(
            line(
                "xy-regression",
                context.name(group),
                context.colors[group],
                regression["x"],
                regression["y"],
                fit=True,
            )
        )
        built.y_values.extend(regression["y"])
    return built


def band_text(fits: Result, zh: bool) -> str | None:
    """What is shaded around the curves, without a full stop."""
    band = fits.get("band")
    if band is None:
        return None
    level = f"{fits['confidence'] * 100:g}%"
    if zh:
        what = "均值的置信带" if band == "mean" else "单个新值的预测带"
        return f"阴影为{what}（{level}），逐个 X 计算"
    what = "confidence band of the mean" if band == "mean" else "band for one new value"
    return f"Shaded: {level} {what} at each X"


def method(result: Result, zh: bool) -> str | None:
    """The line and its band; of the other curves the captions of 2.5 to 2.8 say nothing."""
    fits = result.get("fits")
    if not fits or fits["method"] != lines.METHOD:
        return None
    name = getattr(UNNAMED[fits["model"]], "zh" if zh else "en")
    weights = weight_text(fits, zh)
    fitted = (
        f"{name}（最小二乘{f'，{weights}' if weights else ''}）"
        if zh
        else f"{name} by least squares{f', {weights}' if weights else ''}"
    )
    return ("。" if zh else ". ").join(filter(None, (fitted, band_text(fits, zh))))


LAYER = Layer(
    kind="xy",
    first_for="curve",
    title=Text("XY", "XY 图"),
    short=Text("XY", "XY 图"),
    options=("summary", "show_points", "fit", "auc", "join_means"),
    roles=("x",),
    x_axis="numeric",
    geometry=(),
    compute=compute,
    plan=plan,
    method=method,
)
