"""Side-by-side factor B levels within the existing group axis."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from ..stats.units import summarize
from ..text import Text
from .base import Groups, Layer, LayerPlan, PlanContext, Result
from .grouping import grouped

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    ordered = result["factorLevels"]
    count = len(ordered)
    positions = {}
    for group in result["groups"]:
        members: dict[str, list[Result]] = defaultdict(list)
        for item in groups[group["label"]]:
            members[item["factorB"]].append(item)
        cells = []
        for i, label in enumerate(ordered):
            if label in members:
                pos = group["position"] + 0.8 * ((i + 0.5) / count - 0.5)
                cells.append(
                    {
                        "label": label,
                        "position": pos,
                        **summarize(members[label], spec.summary, spec.summary_unit),
                    }
                )
                positions[group["label"], label] = pos
        group["cells"] = cells
    for point in result["points"]:
        obs = point["observation"]
        point["jitterOffset"] *= 0.8 / count
        point["x"] = positions[obs["group"], obs["factorB"]] + point["jitterOffset"]


def legend(context: PlanContext, built: LayerPlan) -> LayerPlan:
    built.legend = [
        {"label": label, "color": context.colors[label], "symbol": "marker"}
        for label in context.result["factorLevels"]
    ]
    return built


def plan(context: PlanContext) -> LayerPlan:
    return legend(context, grouped(context))


LAYER = Layer(
    kind="factor_strip",
    first_for="conditions",
    title=Text("Grouped strip", "双因素分组散点图"),
    short=Text("Grouped strip", "双因素分组散点图"),
    options=("summary", "conditions", "orientation"),
    default_summary="mean_sd",
    roles=("factorB",),
    x_axis="groupFactorB",
    compute=compute,
    plan=plan,
)
