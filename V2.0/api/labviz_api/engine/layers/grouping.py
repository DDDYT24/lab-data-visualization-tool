"""The category axis of groups, with their summary marks, shared by the kinds that use it."""

from __future__ import annotations

from .base import LayerPlan, PlanContext, Result
from .counts import count_text, unit_counts


def group_domain(count: int) -> tuple[float, float]:
    """The ends of the category axis of so many groups."""
    return -0.65, max(count - 0.35, 0.65)


def axis_name(result: Result, labels: list[str | None], column: str) -> str:
    """The name of the column whose labels stand on an axis, where they are only numbers: "0" and
    "1" say nothing without it."""
    try:
        for label in labels:
            float(label or "")
    except ValueError:
        return ""
    return str(result.get("columns", {}).get(column, ""))


def grouped(context: PlanContext) -> LayerPlan:
    groups = context.result["groups"]
    built = LayerPlan(
        x_axis={
            "scale": "category",
            "domain": group_domain(len(groups)),
            "ticks": [],
            "title": axis_name(context.result, [group["label"] for group in groups], "group"),
            "niceRule": None,
            "grid": False,
        }
    )
    spec = context.result["spec"]
    labels = spec.get("countLabels")
    counts = unit_counts(context.result) if labels == "n" and context.category_counts else {}
    for group in groups:
        count = "?" if group["independentUnits"] is None else str(group["independentUnits"])
        label = context.name(group["label"])
        if counts and (told := count_text(counts[group["label"]], spec["locale"])):
            label += "\n" + told
        elif labels is None and context.category_counts:
            label += f"\nobs={group['observations']}, units={count}"
        built.x_axis["ticks"].append({"value": float(group["position"]), "label": label})
        cells = group.get("cells", [group])
        count_levels = len(context.result.get("factorLevels", [None]))
        for cell in cells:
            add_summary(built, context, cell, 0.25 / count_levels)
    return built


def add_summary(built: LayerPlan, context: PlanContext, cell: Result, half: float) -> None:
    if cell["summary"] is None:
        return
    spec = context.result["spec"]
    pos = cell["position"]
    center = float(cell["summary"])
    name = context.name(cell["label"])
    color = (
        context.colors[cell["label"]]
        if "factorLevels" in context.result
        else "#303030"
        if context.use_grayscale
        else "#192d40"
    )
    if "interval" in cell:
        low, high = cell["interval"]
        if "error" in cell:
            built.above.append(
                {
                    "kind": "errorbar",
                    "id": f"interval:{pos}",
                    "group": name,
                    "color": color,
                    "width": 1.4,
                    "capSize": 3.0,
                    "opacity": 1.0,
                    "axis": "y",
                    "x": [pos],
                    "y": [center],
                    "error": [cell["error"]],
                }
            )
        else:
            # Actual quartiles, with a separate median mark. Neither endpoint implies a midpoint.
            built.above.append(
                {
                    "kind": "polyline",
                    "id": f"interval:{pos}",
                    "group": name,
                    "color": color,
                    "width": 2.0,
                    "lineStyle": "solid",
                    "markerSize": 0.0,
                    "axis": "y",
                    "x": [pos, pos],
                    "y": [low, high],
                    "decimation": None,
                }
            )
        built.y_values.extend((low, high))
    built.above.append(
        {
            "kind": "summary",
            "id": f"summary:{pos}",
            "group": name,
            "color": color,
            "width": 2.4,
            "x0": pos - half,
            "x1": pos + half,
            "y": center,
            "statistic": spec["summary"],
            "summaryUnit": spec["summaryUnit"],
            "n": cell["summaryN"],
        }
    )
    built.y_values.append(center)
