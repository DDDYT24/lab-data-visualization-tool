"""Observed numeric coordinates, per-x summaries, and saved Pearson overlays."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

from ...refusals import PreparationError
from ..stats.units import summarize
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    if spec.summary not in {"none", "mean", "mean_sd", "mean_sem", "mean_ci95"}:
        raise PreparationError("chart-xy-summary", "Choose a mean summary or raw points for XY.")
    if (
        not spec.show_points
        and spec.summary == "none"
        and (spec.test is None or spec.test.method != "pearson")
    ):
        raise PreparationError("chart-xy-empty", "Show raw points, means, or a Pearson fit.")
    x_values = [point["observation"].get("xValue") for point in result["points"]]
    if any(x is None or not math.isfinite(x) for x in x_values):
        raise PreparationError("chart-xy-x-missing", "Map finite numeric X for every observation.")
    if len(set(x_values)) < 2:
        raise PreparationError("chart-xy-x-distinct", "XY needs at least two distinct X values.")
    result["jitterMethod"] = "none"
    for point, x in zip(result["points"], x_values, strict=True):
        point.update(x=x, jitterOffset=0.0)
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
            "scale": "linear",
            "domain": (min(p["x"] for p in points), max(p["x"] for p in points)),
            "title": result.get("xField", "X"),
            "grid": True,
        }
    )
    for group in result["groups"]:
        label = group["label"]
        name, color = context.name(label), context.colors[label]
        cells = group.get("xySummaries", [])
        if cells:
            x = [cell["x"] for cell in cells]
            y = [cell["summary"] for cell in cells]
            built.above.append(line(f"xy-mean:{group['position']}", name, color, x, y))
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
        if (cells or result["spec"]["showPoints"]) and (
            label is not None or len(result["groups"]) > 1
        ):
            built.legend.append(
                {"label": name, "color": color, "symbol": "line" if cells else "marker"}
            )
    if regression := result.get("xyRegression"):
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
    title=Text("XY", "XY 图"),
    short=Text("XY", "XY 图"),
    options=("summary", "show_points"),
    roles=("x",),
    x_axis="numeric",
    geometry=(),
    compute=compute,
    plan=plan,
)
