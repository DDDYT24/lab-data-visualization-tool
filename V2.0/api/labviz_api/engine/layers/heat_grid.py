"""Values on a grid of two factors as colours, or how the groups correlate over the rows."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ...render_contract import CORRELATION_PALETTE, SURFACE_GRAYSCALE_PALETTE, SURFACE_PALETTE
from ...scientific_imports import scientific_module
from ..levels import ordered_levels, table_levels
from ..precision import canonical
from ..stats.units import summarize
from ..text import Text
from .base import Groups, Layer, LayerPlan, Mark, PlanContext, Result
from .counts import averages_repeats, holds_means

if TYPE_CHECKING:
    from scipy import stats

    from ...research_charts import ScientificChartSpec
else:
    stats = scientific_module("scipy.stats")

MAXIMUM_ROWS = 100
#: Two pairs always lie on a line, so their correlation says nothing.
MINIMUM_PAIRS = 3
COEFFICIENTS = {"pearson": "Pearson r", "spearman": "Spearman ρ"}
#: Half the size of the cross in a cell without a value.
CROSS = 0.28
CROSS_COLOR = "#8a8a8a"

#: Numbers stand in the cells of a grid of at most so many rows, and letters across it.
NUMBERED_ROWS = 20
NUMBERED_LETTERS = 45
#: From this relative luminance (WCAG 2) on dark letters stand out more than white ones.
LIGHT = 0.22

Grid = list[list[float | None]]
Column = npt.NDArray[np.float64]


def rows_of(groups: Groups, order: Any) -> list[str]:
    """The levels of factor B from the top: as chosen, else as the table has them."""
    items = [item for members in groups.values() for item in members]
    if any(item.get("factorB") is None for item in items):
        raise PreparationError(
            "chart-missing-factor", "Map factor B for every included observation."
        )
    table = table_levels(items)
    if isinstance(order, str):
        return [str(level) for level in ordered_levels(table, order)]
    return list(dict.fromkeys([*(level for level in order or [] if level in table), *table]))


def correlation(x: Column, y: Column, show: str) -> tuple[float | None, int]:
    """The coefficient over the rows where both have a value, and how many those are."""
    both = np.flatnonzero(~(np.isnan(x) | np.isnan(y)))
    pairs = np.column_stack((x[both], y[both]))
    if len(pairs) < MINIMUM_PAIRS or np.any(np.ptp(pairs, axis=0) == 0):
        return None, len(pairs)
    if show == "spearman":
        pairs = np.apply_along_axis(stats.rankdata, 0, pairs)
    apart = pairs - pairs.mean(axis=0)
    # Squares of very large or small values would leave the range of numbers.
    x, y = (apart / np.abs(apart).max(axis=0)).T
    return canonical(float(x @ y / math.sqrt((x @ x) * (y @ y)))), len(pairs)


def compute(result: Result, groups: Groups, spec: ScientificChartSpec) -> None:
    assert spec.heat is not None
    show = spec.heat.show
    columns = [group["label"] for group in result["groups"]]
    rows = rows_of(groups, spec.level_order)
    cells: dict[tuple[str | None, str], list[Result]] = defaultdict(list)
    for label, members in groups.items():
        for item in members:
            cells[label, item["factorB"]].append(item)
    means: Grid = []
    counts: list[list[int]] = []
    for row in rows:
        told: list[Result] = [
            summarize(cells[column, row], "mean", spec.summary_unit)
            if (column, row) in cells
            else {"summary": None, "summaryN": 0}
            for column in columns
        ]
        means.append([None if cell["summary"] is None else float(cell["summary"]) for cell in told])
        counts.append([cell["summaryN"] for cell in told])
    if show == "mean":
        if len(rows) > MAXIMUM_ROWS:
            raise PreparationError(
                "chart-many-levels",
                f"Filter to at most {MAXIMUM_ROWS} factor B levels.",
                limit=MAXIMUM_ROWS,
            )
        result["heat"] = {"columns": columns, "rows": rows, "values": means, "n": counts}
        return
    if len(columns) < 2:
        raise PreparationError("heat-one-group", "A correlation needs at least two groups.")
    series = np.array(means, dtype=np.float64).T
    size = len(columns)
    values: Grid = [[None] * size for _ in columns]
    pairs = [[0] * size for _ in columns]
    for one in range(size):
        checkpoint()
        for other in range(one, size):
            value, count = correlation(series[one], series[other], show)
            values[one][other] = values[other][one] = value
            pairs[one][other] = pairs[other][one] = count
    result["heat"] = {"columns": columns, "rows": columns, "values": values, "n": pairs}


def gaps(result: Result) -> int:
    return sum(value is None for row in result["heat"]["values"] for value in row)


def counted(result: Result) -> str:
    """How many units or pairs the cells with a value have; a column with itself is no pair."""
    heat = result["heat"]
    itself = result["spec"]["heat"]["show"] != "mean"
    found = {
        n
        for y, (values, counts) in enumerate(zip(heat["values"], heat["n"], strict=True))
        for x, (value, n) in enumerate(zip(values, counts, strict=True))
        if value is not None and not (itself and x == y)
    }
    if None in found:
        # Means whose table does not say of how many values.
        return ""
    if not found:
        return "0"
    low, high = min(found), max(found)
    return str(low) if low == high else f"{low}–{high}"


def one_value_each(result: Result) -> bool:
    items = [point["observation"] for point in result["points"]]
    return len({(item["group"], item["factorB"]) for item in items}) == len(items)


def method(result: Result, zh: bool) -> str:
    show, n = result["spec"]["heat"]["show"], counted(result)
    single = one_value_each(result)
    if show == "mean" and holds_means(result):
        text = "每格为数据给出的均值" if zh else "Each cell is a mean given in the data"
        if n:
            text += f"（n = {n}）" if zh else f" (n = {n})"
    elif show == "mean" and single:
        text = "每格为一个值" if zh else "Each cell is one value"
    elif show == "mean":
        text = f"每格为均值（n = {n}）" if zh else f"Each cell is a mean (n = {n})"
    elif zh:
        text = f"每格为两列在两者都有值的行上的 {COEFFICIENTS[show]}（n = {n}）"
    else:
        text = (
            f"Each cell is {COEFFICIENTS[show]} of two columns over the rows where both have "
            f"a value (n = {n})"
        )
    if show != "mean" and not single:
        text += "；同一格的读数先取平均" if zh else "; the readings of a cell are averaged first"
    elif averages_repeats(result):
        text += (
            "；同一单位的重复读数先取平均"
            if zh
            else "; repeated readings of a unit are averaged first"
        )
    if gaps(result):
        text += "；打叉的格没有值" if zh else "; crossed cells have no value"
    return text


def colours(result: Result, use_grayscale: bool) -> tuple[tuple[float, float], tuple[str, ...]]:
    """The values at the ends of the colours, and the colours."""
    found = [value for row in result["heat"]["values"] for value in row if value is not None]
    low, high = min(found, default=0.0), max(found, default=0.0)
    if result["spec"]["heat"]["show"] != "mean":
        low, high, middle = -1.0, 1.0, True
    elif middle := low < 0 < high:
        low, high = -max(-low, high), max(-low, high)
    elif low == high:
        # One value only: the middle colour, with room at both sides.
        room = abs(low) / 10 or 1.0
        low, high = low - room, high + room
    palette = CORRELATION_PALETTE if middle else SURFACE_PALETTE
    return (low, high), SURFACE_GRAYSCALE_PALETTE if use_grayscale else palette


def is_dark(share: float, palette: tuple[str, ...]) -> bool:
    """Whether white letters are read better than dark ones at this share of the scale."""
    place = min(max(share, 0.0), 1.0) * (len(palette) - 1)
    at = min(int(place), len(palette) - 2)
    ends = [[int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)] for color in palette[at : at + 2]]
    mixed = [low + (high - low) * (place - at) for low, high in zip(*ends, strict=True)]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in mixed)
    return bool(0.2126 * red + 0.7152 * green + 0.0722 * blue < LIGHT)


def numbers(result: Result, domain: tuple[float, float], palette: tuple[str, ...]) -> list[Mark]:
    """The value of each cell, all with the same decimals, where the grid is small enough."""
    heat = result["heat"]
    cells = [
        (x, y, value)
        for y, row in enumerate(heat["values"])
        for x, value in enumerate(row)
        if value is not None
    ]
    largest = max((abs(value) for *_, value in cells), default=0.0)
    decimals = 2
    if result["spec"]["heat"]["show"] == "mean" and largest:
        decimals = max(0, 2 - math.floor(math.log10(largest)))
    shown = (round(value, decimals) + 0.0 for *_, value in cells)
    texts = [f"{value:.{decimals}f}".replace("-", "−") for value in shown]
    across = len(heat["columns"]) * max(map(len, texts), default=0)
    if len(heat["rows"]) > NUMBERED_ROWS or across > NUMBERED_LETTERS:
        return []
    low, high = domain
    return [
        {"kind": "text", "x": float(x), "y": float(y), "text": text, "at": "data"}
        | ({"tone": "light"} if is_dark((value - low) / (high - low), palette) else {})
        for (x, y, value), text in zip(cells, texts, strict=True)
    ]


def names(labels: list[str], *, down: bool = False) -> dict[str, Any]:
    ends = (-0.5, len(labels) - 0.5)
    return {
        "scale": "category",
        "domain": ends[::-1] if down else ends,
        "ticks": [{"value": float(at), "label": label} for at, label in enumerate(labels)],
        "title": "",
        "niceRule": None,
        "grid": False,
    }


def plan(context: PlanContext) -> LayerPlan:
    result, heat = context.result, context.result["heat"]
    show, zh = result["spec"]["heat"]["show"], result["spec"]["locale"] == "zh"
    domain, palette = colours(result, context.use_grayscale)
    columns = [context.name(label) for label in heat["columns"]]
    rows = columns if show != "mean" else heat["rows"]
    full = result["spec"].get("notes") == "full"
    unnamed = ("值", "Value") if full and one_value_each(result) else ("均值", "Mean")
    measured = result.get("valueField", result["unit"]) or unnamed[0 if zh else 1]
    built = LayerPlan(
        x_axis=names(columns),
        y_axis=names(rows, down=True),
        disclosures=[method(result, zh)],
        notes=numbers(result, domain, palette) if full else [],
    )
    title = measured if show == "mean" else COEFFICIENTS[show]
    built.below.append(
        {
            "kind": "mesh",
            "id": "cells",
            "group": title,
            "shape": "cells",
            "x": [float(at) for at in range(len(columns))],
            "y": [float(at) for at in range(len(rows))],
            "values": heat["values"],
            "colorDomain": domain,
            "palette": list(palette),
            "colorTitle": title,
            "decimation": None,
        }
    )
    empty = [
        (float(x), float(y))
        for y, row in enumerate(heat["values"])
        for x, value in enumerate(row)
        if value is None
    ]
    if empty:
        built.above.append(
            {
                "kind": "segments",
                "id": "gaps",
                "group": "无值" if zh else "No value",
                "color": CROSS_COLOR,
                "width": 0.8,
                "opacity": 1.0,
                "x0": [x - CROSS for x, _ in empty for _ in range(2)],
                "x1": [x + CROSS for x, _ in empty for _ in range(2)],
                "y0": [y + side * CROSS for _, y in empty for side in (-1, 1)],
                "y1": [y - side * CROSS for _, y in empty for side in (-1, 1)],
                "sourceRefs": [],
            }
        )
    return built


def told(result: Result) -> Result:
    return {"heat": {"rows": result["heat"]["rows"], "gaps": gaps(result)}}


LAYER = Layer(
    kind="heat_grid",
    first_for="matrix",
    title=Text("Heat map", "热图"),
    short=Text("Heat map", "热图"),
    options=("heat",),
    roles=("factorB",),
    points=False,
    tests=False,
    geometry=(),
    limits={"maximumRows": MAXIMUM_ROWS, "minimumPairs": MINIMUM_PAIRS},
    compute=compute,
    plan=plan,
    told=told,
    method=method,
    y_unit=lambda result: ["rows", result["heat"]["rows"]],
)
