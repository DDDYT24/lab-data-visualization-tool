"""Observed numeric coordinates, per-x summaries, and saved Pearson overlays."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING

from ...refusals import PreparationError
from ..fit.nonlinear import LOGISTIC, METHOD, fit_model
from ..stats.fit_comparison import (
    INTERVALS_METHOD,
    UNIT_METHOD,
    compare_ec50_by_unit,
    undetermined_mark,
)
from ..stats.methods import METHODS
from ..stats.units import fit_values, summarize
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec


X_POOLING_FAMILIES = {"two_groups", "groups", "two_factor", "one_sample"}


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
    for group in result["groups"]:
        label = group["label"]
        members = groups[label]
        x, y = fit_values(members)
        fit = asdict(fit_model(request.model, x, y, request.confidence))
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
        "method": METHOD,
        **request.model_dump(),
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
    return {
        "title": "拟合参数" if zh else "Fit parameters",
        "columns": [
            "分组" if zh else "Group",
            "参数" if zh else "Parameter",
            "估计 ± 标准误" if zh else "Estimate ± SE",
            f"{level} 置信区间" if zh else f"{level} CI",
        ],
        "rows": rows,
    }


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
        zh = result["spec"]["locale"] == "zh"
        built.parameter_tables.append(fit_table(fits, context))
        built.disclosures += notices(result, zh, context.name)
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
            name = context.name(group) if group is not None else ""
            label = " · ".join(part for part in (name, legend_parameters) if part)
            if not label:
                label = "Michaelis–Menten"
            built.legend.append({"label": label, "color": color, "symbol": "dashed"})
            built.below.append(
                line(f"xy-fit:{position}", label, color, curve["x"], curve["y"], fit=True)
            )
            built.y_values.extend(curve["y"])
    for group in result["groups"]:
        label = group["label"]
        name, color = context.name(label), context.colors[label]
        cells = group.get("xySummaries", [])
        if cells:
            x = [cell["x"] for cell in cells]
            y = [cell["summary"] for cell in cells]
            means = line(f"xy-mean:{group['position']}", name, color, x, y)
            if result.get("xScale") == "log10" and x[0] == 0 and len(x) > 1:
                # A dose of 0 stands apart on a log axis.
                means["breaks"] = [1]
            built.above.append(means)
            built.y_values.extend(y)
            if "error" in cells[0]:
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
                        "x": x,
                        "y": y,
                        "error": [cell["error"] for cell in cells],
                    }
                )
                built.y_values.extend(bound for cell in cells for bound in cell["interval"])
        if (
            fits is None
            and (cells or result["spec"]["showPoints"])
            and (label is not None or len(result["groups"]) > 1)
        ):
            built.legend.append(
                {"label": name, "color": color, "symbol": "line" if cells else "marker"}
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


LAYER = Layer(
    kind="xy",
    first_for="curve",
    title=Text("XY", "XY 图"),
    short=Text("XY", "XY 图"),
    options=("summary", "show_points", "fit", "auc"),
    roles=("x",),
    x_axis="numeric",
    geometry=(),
    compute=compute,
    plan=plan,
)
