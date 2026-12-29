"""What a research chart kind brings to the registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ..text import Text

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec

#: The line of residuals that a layer draws below its data, on their scale.
RESIDUALS = "fit:residuals"
#: The line around the bins of one group; it stands on the axis as they do.
OUTLINE = "bins-outline"
#: The bins of one group in a histogram.
BINS = "bins:"
Mark = dict[str, Any]
Result = dict[str, Any]
# Included observations by group label.
Groups = dict[str | None, list[dict[str, Any]]]


@dataclass(frozen=True)
class PlanContext:
    """One computed result and the presentation its plan is built with."""

    result: Result
    colors: Mapping[Any, str]
    use_grayscale: bool
    category_counts: bool
    #: The colours of parts that are no group, in the order they are given out.
    series: Callable[[int], str]

    def name(self, group: str | None) -> str:
        if group is not None:
            return group
        return "未声明分组" if self.result["spec"]["locale"] == "zh" else "Undeclared"


@dataclass
class LayerPlan:
    """The marks under and over the points, the x axis, and the y values they reach."""

    #: With `edges` its domain is kept, so that what is drawn goes from side to side.
    x_axis: dict[str, Any]
    below: list[Mark] = field(default_factory=list)
    above: list[Mark] = field(default_factory=list)
    legend: list[dict[str, Any]] = field(default_factory=list)
    y_values: list[float] = field(default_factory=list)
    # Text computed from the saved result, placed inside the numeric axes.
    result_text: str | None = None
    parameter_tables: list[Result] = field(default_factory=list)
    # Texts at places of the axes, and lines under the chart.
    notes: list[Mark] = field(default_factory=list)
    disclosures: list[str] = field(default_factory=list)
    # The title of a y axis that counts, from 0, and whether only whole numbers are marked on it;
    # or a whole axis with its own domain and ticks, as of names; without one the axis is that of
    # the values.
    y_axis: dict[str, Any] | None = None
    # How the points look where they are only the ground of what the kind draws.
    points: Mark = field(default_factory=dict)


def nothing(*_: Any) -> None:
    return None


def measured(result: Result) -> list[Any]:
    return [result["points"][0]["observation"]["measurementType"], result["unit"]]


def no_numbers(_: Result) -> Result:
    return {}


#: What there is to be seen of a new table: groups or too many values for points, a curve, groups
#: under several conditions (with one value each), a grid of them, or one column of values.
FirstOf = Literal[
    "groups", "crowded", "curve", "conditions", "one value each", "matrix", "values", "means"
]


@dataclass(frozen=True)
class Layer:
    kind: str
    # The default chart title, and the name in the chart family picker.
    title: Text
    # The name of an untitled chart in a figure's lists.
    short: Text
    # ScientificChartSpec fields that are refused on the kinds that do not list them. A field every
    # kind accepts and only some use (the jitter, the density scale) is not listed.
    options: tuple[str, ...]
    plan: Callable[[PlanContext], LayerPlan]
    # What of a new table it is the first chart for, before anybody chose one.
    first_for: FirstOf | None = None
    # Column roles the data must map.
    roles: tuple[str, ...] = ()
    x_axis: Literal["group", "pairTimes", "groupFactorB", "numeric", "value"] = "group"
    # Geometry rules of chart-render-v2 that the plan names.
    geometry: tuple[str, ...] = ("jitter",)
    limits: Mapping[str, int] = field(default_factory=dict)
    # The summary of a new chart that names none, where the data hold enough values for it.
    default_summary: str = "none"
    # Whether its values can be compared by a test.
    tests: bool = True
    # Whether it shows how single values lie, which their mean cannot tell.
    single_values: bool = False
    # Whether its values can be drawn as points.
    points: bool = True
    # Further rules of the spec; raises PreparationError.
    check: Callable[[ScientificChartSpec], None] = nothing
    # Adds the kind's own numbers to the shared result.
    compute: Callable[[Result, Groups, ScientificChartSpec], None] = nothing
    # The kind's own numbers in the words of the figure, for the view of a saved chart.
    told: Callable[[Result], Result] = no_numbers
    # The method that gave them, in Chinese or not, without a full stop at the end.
    method: Callable[[Result, bool], str | None] = nothing
    # Whether its values are readings along one curve, so that they are never counted as units.
    readings: bool = False
    # What its y axis counts, where that is not the measurement.
    y_unit: Callable[[Result], list[Any]] | None = None
    # Method disclosures: on the chart, under a figure panel, in an output's methods text.
    plan_note: str | None = None
    # What its shapes show, under a chart worded for a paper.
    plain_note: Text | None = None
    footer_note: str | None = None
    output_note: Text | None = None

    def y_signature(self, result: Result) -> list[Any]:
        """Charts can share a y axis when these are equal."""
        return self.y_unit(result) if self.y_unit else ["numeric", *measured(result)]

    def x_signature(self, result: Result) -> list[Any]:
        """Charts can share an x axis when these are equal."""
        if self.x_axis == "pairTimes":
            return ["paired", result["spec"]["pairTimes"]]
        if self.x_axis == "value":
            return ["value", *measured(result)]
        if self.x_axis == "numeric":
            if result.get("xScale") == "log10":
                return [self.x_axis, result.get("xField", ""), "log10"]
            if result.get("xKind"):
                return [self.x_axis, result.get("xField", ""), result["xKind"]]
            return [self.x_axis, result.get("xField", "")]
        labels = [group["label"] for group in result["groups"]]
        if self.x_axis == "groupFactorB":
            return [self.x_axis, labels, result["factorLevels"]]
        return ["group", labels]
