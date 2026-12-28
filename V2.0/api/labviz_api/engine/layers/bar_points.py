"""Bars rising from zero to the chosen summary, behind the observations."""

from __future__ import annotations

from ..text import Text
from .base import Layer, LayerPlan, PlanContext
from .grouping import grouped


def bars(context: PlanContext) -> LayerPlan:
    built = grouped(context)
    levels = context.result.get("factorLevels")
    jitter = context.result["spec"]["jitterWidth"]
    half = max(0.32, jitter * 0.8) / len(levels) if levels else max(0.32, jitter)
    for group in context.result["groups"]:
        for cell in group.get("cells", [group]):
            pos = cell["position"]
            built.below.append(
                {
                    "kind": "rects",
                    "id": f"bar:{pos}",
                    "group": context.name(cell["label"]),
                    "color": context.colors[cell["label"]],
                    "opacity": 0.35,
                    "width": 1.0,
                    "shape": "bars",
                    "axis": "y",
                    "x0": [pos - half],
                    "x1": [pos + half],
                    "y0": [0.0],
                    "y1": [cell["summary"]],
                    "decimation": None,
                }
            )
    built.y_values.append(0.0)
    return built


LAYER = Layer(
    kind="bar_points",
    first_for="means",
    title=Text("Bar with points", "柱状图叠加原始点"),
    short=Text("Bar with points", "柱状图叠加原始点"),
    options=("summary", "conditions", "orientation"),
    default_summary="mean_sd",
    limits={"minimumSummaries": 1},
    plan=bars,
)
