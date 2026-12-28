"""Classic observation quartiles and whiskers with each observation drawn once."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...render_contract import GEOMETRY
from ..stats.summaries import quartiles
from ..text import Text
from .base import Groups, Layer, LayerPlan, PlanContext, Result
from .grouping import grouped

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    for group in result["groups"]:
        values = [float(item["value"]) for item in groups[group["label"]]]
        q1, middle, q3 = quartiles(values)
        fence = (q3 - q1) * GEOMETRY["quantile"]["whiskerIqr"]
        inside = [value for value in values if q1 - fence <= value <= q3 + fence]
        group["box"] = {
            "low": min(inside),
            "q1": q1,
            "median": middle,
            "q3": q3,
            "high": max(inside),
        }


def plan(context: PlanContext) -> LayerPlan:
    built = grouped(context)
    for group in context.result["groups"]:
        built.below.append(
            {
                "kind": "box",
                "id": f"box:{group['position']}",
                "group": context.name(group["label"]),
                "color": context.colors[group["label"]],
                "medianColor": "#303030",
                "width": 1.2,
                "position": group["position"],
                "halfWidth": 0.3,
                **group["box"],
                "outliers": [],
            }
        )
        built.y_values.extend(group["box"].values())
    return built


LAYER = Layer(
    kind="box_points",
    single_values=True,
    title=Text("Box with points", "箱线图叠加原始点"),
    short=Text("Box with points", "箱线图叠加原始点"),
    options=("summary", "conditions", "orientation"),
    geometry=("jitter", "quantile"),
    compute=compute,
    plan=plan,
    plain_note=Text(
        "Box: median and quartiles; whiskers to the furthest reading within 1.5 IQR",
        "箱：中位数和四分位数；须线到 1.5 倍四分位距内最远的读数",
    ),
    output_note=Text(
        "Quartiles interpolate at rank 1 + (n - 1)p (R type 7); Prism uses (n + 1)p.",
        "四分位数在秩 1 + (n − 1)p 处插值（R 的类型 7）；Prism 用 (n + 1)p。",
    ),
)
