"""Values on a grid of two factors as colours, or how the groups correlate over the rows."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from ...refusals import PreparationError
from ...render_contract import CORRELATION_PALETTE, SURFACE_GRAYSCALE_PALETTE, SURFACE_PALETTE
from ..levels import ordered_levels
from ..stats.units import summarize
from ..text import Text
from .base import Groups, Layer, LayerPlan, PlanContext, Result

if TYPE_CHECKING:
    from ...research_charts import ScientificChartSpec

MAXIMUM_ROWS = 100
#: Two pairs always lie on a line, so their correlation says nothing.
MINIMUM_PAIRS = 3
COEFFICIENTS = {"pearson": "Pearson r", "spearman": "Spearman ρ"}
#: Half the size of the cross in a cell without a value.
CROSS = 0.28
CROSS_COLOR = "#8a8a8a"

Grid = list[list[float | None]]


def rows_of(groups: Groups, order: Any) -> list[str]:
    """The levels of factor B from the top: as chosen, else as the table has them."""
    items = [item for members in groups.values() for item in members]
    if any(item.get("factorB") is None for item in items):
        raise PreparationError(
            "chart-missing-factor", "Map factor B for every included observation."
        )
    # One group after the other would put a level that the first group lacks last.
    items.sort(key=lambda item: item["lineage"][0]["row"])
    table = list(dict.fromkeys(item["factorB"] for item in items))
    if order == "natural":
        return [str(level) for level in ordered_levels(set(table), order)]
    return list(dict.fromkeys([*(level for level in order or [] if level in table), *table]))


def correlation(x: list[float | None], y: list[float | None], show: str) -> tuple[Any, int]:
    """The coefficient over the rows where both have a value, and how many those are."""
    pairs = np.array(
        [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    ).reshape(-1, 2)
    if len(pairs) < MINIMUM_PAIRS or np.any(np.ptp(pairs, axis=0) == 0):
        return None, len(pairs)
    if show == "spearman":
        pairs = np.apply_along_axis(stats.rankdata, 0, pairs)
    # Equal columns give 1 but for the last digit.
    return float(np.clip(np.corrcoef(pairs.T)[0, 1], -1, 1)), len(pairs)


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
    series = [[row[index] for row in means] for index in range(len(columns))]
    found = [[correlation(x, y, show) for x in series] for y in series]
    result["heat"] = {
        "columns": columns,
        "rows": columns,
        "values": [[value for value, _ in row] for row in found],
        "n": [[count for _, count in row] for row in found],
    }


def gaps(result: Result) -> int:
    return sum(value is None for row in result["heat"]["values"] for value in row)


def counted(result: Result) -> str:
    """How many readings or pairs the cells with a value have."""
    heat = result["heat"]
    found = {
        n
        for values, counts in zip(heat["values"], heat["n"], strict=True)
        for value, n in zip(values, counts, strict=True)
        if value is not None
    }
    if not found:
        return "0"
    low, high = min(found), max(found)
    return str(low) if low == high else f"{low}–{high}"


def method(result: Result, zh: bool) -> str:
    show, n = result["spec"]["heat"]["show"], counted(result)
    if show == "mean" and n == "1":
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
    measured = result.get("valueField", result["unit"]) or ("均值" if zh else "Mean")
    built = LayerPlan(
        x_axis=names(columns),
        y_axis=names(rows, down=True),
        disclosures=[method(result, zh)],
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
