"""How many values of each group fall into bins that all groups share."""

from __future__ import annotations

import math
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np

from ...refusals import PreparationError
from ...render_contract import GEOMETRY, HISTOGRAM_FILL_OPACITY
from ..precision import canonical
from ..text import Text
from .base import BINS, OUTLINE, Groups, Layer, LayerPlan, PlanContext, Result

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec

RULE = GEOMETRY["histogram"]
#: Where several groups lie over each other, their outlines tell them apart.
BEHIND_OUTLINE = 0.25


def class_width(values: list[float]) -> float | None:
    """The width NumPy's "auto" rule asks for: the smaller of Sturges' and Freedman-Diaconis'."""
    spread = max(values) - min(values)
    if spread == 0:
        return None
    low, high = np.percentile(values, [25, 75])
    by_quartiles = 2 * float(high - low) / len(values) ** (1 / 3)
    return min(spread / (math.log2(len(values)) + 1), by_quartiles or math.inf)


def chosen_width(groups: list[list[float]]) -> float:
    """A width of 1, 2 or 5 times a power of ten, for groups that may lie far apart."""
    everything = [value for values in groups for value in values]
    whole = all(value.is_integer() for value in everything)
    widths = [width for values in groups if (width := class_width(values))]
    if widths:
        spread = max(everything) - min(everything)
        wanted = max(median(widths), spread / RULE["mostChosen"])
    else:
        # Every group holds one value only: the bin says no more than where it lies.
        wanted = max(abs(value) for value in everything) / 10 or 1.0
    power = math.floor(math.log10(wanted))
    steps = [canonical(step * 10.0**at) for at in (power, power + 1) for step in (1, 2, 5)]
    width = min(steps, key=lambda step: abs(math.log(step / wanted)))
    return max(width, 1.0) if whole else width


def limits(values: list[float], width: float) -> list[float]:
    """The ends of the bins, at multiples of the width; whole numbers one apart stand inside."""
    offset = 0.5 if width == 1 and all(value.is_integer() for value in values) else 0.0
    # Rounded, as 0.3 / 0.1 is a little less than 3.
    first = canonical(min(values) / width + offset)
    last = canonical(max(values) / width + offset)
    if not (math.isfinite(first) and math.isfinite(last)):
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    start, end = math.floor(first), math.floor(last) + 1
    if end - start > RULE["most"]:
        raise PreparationError(
            "histogram-many-bins",
            f"Bins {width:g} wide would be {end - start}; at most {RULE['most']} can be drawn.",
            n=end - start,
            limit=RULE["most"],
        )
    edges = [canonical((index - offset) * width) for index in range(start, end + 1)]
    if any(a >= b for a, b in zip(edges, edges[1:], strict=False)) or edges[0] > min(values):
        # The values differ only in digits that the limits do not have.
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    return edges


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    assert spec.bins is not None
    members = {
        group["label"]: [float(item["value"]) for item in groups[group["label"]]]
        for group in result["groups"]
    }
    width = spec.bins.width or chosen_width(list(members.values()))
    edges = limits([value for values in members.values() for value in values], width)
    result["bins"] = {
        "rule": RULE["niceRule"],
        "width": width,
        "edges": edges,
        "series": [
            {
                "group": label,
                "n": len(values),
                # A value at a limit belongs to the bin above it.
                "counts": np.histogram(values, bins=edges)[0].tolist(),
            }
            for label, values in members.items()
        ],
    }


def percent(result: Result) -> bool:
    return bool(result["spec"]["bins"]["height"] == "percent")


def method(result: Result, zh: bool) -> str:
    width = f"{result['bins']['width']:.10g}"
    if zh:
        return f"按 {width} 宽的区间统计读数，恰在边界上的值计入右边的区间"
    return f"Readings counted in bins {width} wide; a value on a limit counts in the bin above it"


def outline(edges: list[float], heights: list[float]) -> dict[str, Any]:
    """The line around the bins that hold values, a run for each stretch of them."""
    x: list[float] = []
    y: list[float] = []
    breaks: list[int] = []
    for index, height in enumerate(heights):
        if not height:
            continue
        if not index or not heights[index - 1]:
            if x:
                breaks.append(len(x))
            x.append(edges[index])
            y.append(0.0)
        x += edges[index : index + 2]
        y += [height, height]
        if index + 1 == len(heights) or not heights[index + 1]:
            x.append(edges[index + 1])
            y.append(0.0)
    return {"x": x, "y": y, **({"breaks": breaks} if breaks else {})}


def plan(context: PlanContext) -> LayerPlan:
    result, counted = context.result, context.result["bins"]
    zh = result["spec"]["locale"] == "zh"
    edges, shares = counted["edges"], percent(result)
    several = len(counted["series"]) > 1
    built = LayerPlan(
        x_axis={
            "scale": "linear",
            "domain": (edges[0], edges[-1]),
            "title": result.get("valueField", result["unit"]),
            "grid": False,
        },
        y_axis={
            "title": ("占本组的百分比" if zh else "Percent of group")
            if shares and several
            else ("百分比" if zh else "Percent")
            if shares
            else ("个数" if zh else "Count"),
            "whole": not shares,
        },
        disclosures=[method(result, zh)],
    )
    for index, series in enumerate(counted["series"]):
        heights = [
            canonical(100 * count / series["n"]) if shares else float(count)
            for count in series["counts"]
        ]
        name, color = context.name(series["group"]), context.colors[series["group"]]
        built.below.append(
            {
                "kind": "rects",
                "id": f"{BINS}{index}",
                "group": name,
                "color": color,
                "opacity": BEHIND_OUTLINE if several else HISTOGRAM_FILL_OPACITY,
                "width": 1.0,
                "shape": "stairs",
                "axis": "y",
                "x0": edges[:-1],
                "x1": edges[1:],
                "y0": [0.0] * len(heights),
                "y1": heights,
                "decimation": None,
            }
        )
        if several:
            built.above.append(
                {
                    "kind": "polyline",
                    "id": f"{OUTLINE}:{index}",
                    "group": name,
                    "color": color,
                    "width": 1.4,
                    "lineStyle": "solid",
                    "markerSize": 0,
                    "axis": "y",
                    **outline(edges, heights),
                    "decimation": None,
                }
            )
        if series["group"] is not None or several:
            built.legend.append({"label": name, "color": color, "symbol": "marker"})
        built.y_values += heights
    return built


LAYER = Layer(
    kind="frequency",
    single_values=True,
    first_for="values",
    title=Text("Histogram", "直方图"),
    short=Text("Histogram", "直方图"),
    options=("bins",),
    x_axis="value",
    points=False,
    tests=False,
    geometry=("histogram",),
    limits={"maximumBins": RULE["most"]},
    compute=compute,
    plan=plan,
    told=lambda result: {"bins": {"width": result["bins"]["width"]}},
    method=method,
    # A percentage of all is not one of each group.
    y_unit=lambda result: (
        ["percent", *(["group"] if len(result["bins"]["series"]) > 1 else [])]
        if percent(result)
        else ["count"]
    ),
)
