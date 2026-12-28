"""Summary bars and observations side by side for each level of factor B."""

from ..text import Text
from .bar_points import bars
from .base import Layer, LayerPlan, PlanContext
from .factor_strip import compute, legend


def plan(context: PlanContext) -> LayerPlan:
    return legend(context, bars(context))


LAYER = Layer(
    kind="factor_bar",
    first_for="one value each",
    title=Text("Grouped bar", "双因素分组柱状图"),
    short=Text("Grouped bar", "双因素分组柱状图"),
    options=("summary", "conditions", "orientation"),
    default_summary="mean_sd",
    roles=("factorB",),
    x_axis="groupFactorB",
    limits={"minimumSummaries": 1},
    compute=compute,
    plan=plan,
)
