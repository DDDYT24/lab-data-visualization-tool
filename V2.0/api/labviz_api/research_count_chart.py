"""Build the common preview and export plan for a research count grid."""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Literal

from .engine.stats.methods import METHODS, Inputs
from .refusals import PreparationError
from .render_plan import AXIS_NICE_RULE, CONTRACT, axis_ticks, plan_hash
from .research_charts import MAX_GROUPS
from .research_contract import ResearchModel
from .research_styles import COLORS
from .research_tables import GridCells, TableRequest, count_table, grid


class CountChartRequest(ResearchModel):
    cells: GridCells
    style: Literal["stacked", "percent_stacked"] = "stacked"
    locale: Literal["en", "zh"] = "en"
    method: Literal["chi_square", "fisher_exact"] = "chi_square"


def count_chart(request: CountChartRequest) -> dict[str, Any]:
    zh = request.locale == "zh"
    grid_request = TableRequest(table_type="contingency", cells=request.cells)
    table = count_table(grid(grid_request), "结果" if zh else "Outcome")["table"]
    groups, outcomes, counts = table["groups"], table["outcomes"], table["counts"]
    if len(groups) > MAX_GROUPS:
        raise PreparationError("chart-many-groups", f"Filter to at most {MAX_GROUPS} groups.")
    if len(outcomes) > MAX_GROUPS:
        raise PreparationError(
            "chart-many-levels", f"Filter to at most {MAX_GROUPS} outcomes.", limit=MAX_GROUPS
        )
    method = METHODS[request.method]
    analysis = method.compute(Inputs([], counts=counts))

    percent = request.style == "percent_stacked"
    totals = [sum(row) for row in counts]
    maximum = 100 if percent else max(totals)
    positions = range(len(groups))
    # Scale cumulative counts so neighbouring rectangles share an edge and stacks end at 100%.
    bounds = [
        [100 * value / total if percent else value for value in accumulate(row, initial=0)]
        for row, total in zip(counts, totals, strict=True)
    ]
    colors = [COLORS[index % len(COLORS)] for index in range(len(outcomes))]
    marks = [
        {
            "kind": "rects",
            "id": f"outcome:{index}",
            "group": outcome,
            "color": color,
            "opacity": 1,
            "width": 0,
            "shape": "bars",
            "axis": "y",
            "x0": [position - 0.35 for position in positions],
            "x1": [position + 0.35 for position in positions],
            "y0": [edges[index] for edges in bounds],
            "y1": [edges[index + 1] for edges in bounds],
            "decimation": None,
        }
        for index, (outcome, color) in enumerate(zip(outcomes, colors, strict=True))
    ]
    # Leave headroom above the tallest bar for the count label. Percentage ticks stop at 100%.
    top = 1.12 * maximum
    ticks = (
        [{"value": value, "label": f"{value}%"} for value in range(0, 101, 20)]
        if percent
        else axis_ticks(0, maximum)
    )
    counts_order = (
        "柱上计数按图例顺序排列。" if zh else "Counts above each bar follow the legend order."
    )
    plan = {
        "schemaVersion": 1,
        "contract": CONTRACT,
        "source": {
            "kind": "contingency",
            "resultSha256": plan_hash(table),
            "algorithmVersion": "1",
        },
        "geometry": {
            "contract": "chart-render-v2",
            "axis": AXIS_NICE_RULE,
            **dict.fromkeys(("jitter", "density", "histogram", "quantile", "decimation")),
        },
        "rendering": {"pointRendering": "vector", "rasterizePoints": False},
        "panels": [
            {
                "id": "A",
                "title": ("百分比堆叠柱" if zh else "100% stacked bars")
                if percent
                else ("堆叠柱" if zh else "Stacked bars"),
                "axes": {
                    "x": {
                        "scale": "category",
                        "domain": [-0.5, len(groups) - 0.5],
                        "ticks": [{"value": i, "label": group} for i, group in enumerate(groups)],
                        "title": "分组" if zh else "Group",
                        "niceRule": None,
                        "grid": False,
                    },
                    "y": {
                        "scale": "linear",
                        "domain": [0, top],
                        "ticks": ticks,
                        "title": ("比例 (%)" if zh else "Percentage (%)")
                        if percent
                        else ("计数" if zh else "Count"),
                        "niceRule": AXIS_NICE_RULE,
                        "grid": True,
                    },
                    "y2": None,
                    "z": None,
                },
                "marks": marks,
                "legend": [
                    {"label": outcome, "color": color, "symbol": "marker"}
                    for outcome, color in zip(outcomes, colors, strict=True)
                ],
                "notes": [
                    {
                        "kind": "text",
                        "x": i,
                        "y": edges[-1] + maximum * 0.045,
                        "text": " / ".join(map(str, row)),
                    }
                    for i, (row, edges) in enumerate(zip(counts, bounds, strict=True))
                ],
            }
        ],
        "disclosures": [counts_order],
    }
    plan["planHash"] = plan_hash(plan)
    return {
        "plan": plan,
        "analysis": {"method": method.key, "methodVersion": method.version, **analysis},
    }
