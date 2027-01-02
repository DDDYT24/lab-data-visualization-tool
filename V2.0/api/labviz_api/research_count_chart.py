"""Build the common preview and export plan for a research count grid."""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Literal, Self

from pydantic import Field

from .chart_notes import found_text
from .engine.stats.methods import METHODS, Inputs
from .engine.text import Text
from .plan_ticks import AXIS_NICE_RULE, axis_ticks
from .refusals import PreparationError
from .render_contract import GEOMETRY
from .render_plan import CONTRACT, plan_hash
from .research_charts import MAX_GROUPS
from .research_contract import ResearchModel
from .research_styles import NEW_PALETTE, PaletteName, series_color
from .research_tables import GridCells, TableRequest, grid, short_list
from .table_rules import StruckCells, count_table

COUNTS_ORDER = Text("Counts above each bar follow the legend order.", "柱上计数按图例顺序排列。")


class CountChartRequest(ResearchModel):
    cells: GridCells
    style: Literal["stacked", "percent_stacked"] = "stacked"
    locale: Literal["en", "zh"] = "en"
    method: Literal["chi_square", "fisher_exact"] = "chi_square"
    #: Requests stored before 2.7 have none and are drawn with `COLORS`.
    palette: PaletteName | None = Field(default=None, exclude_if=lambda value: value is None)

    #: Absent when empty, so a chart without struck counts is stored as before.
    struck: StruckCells = Field(default_factory=list, exclude_if=lambda value: not value)
    #: A bar for each row of the table, parted by its columns; absent for a bar for each column.
    bars: Literal["rows"] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The test is told under the chart. Absent in requests stored before 2.9, which do not.
    notes: Literal["full"] | None = Field(default=None, exclude_if=lambda value: value is None)

    def new(self) -> Self:
        """The request of a chart made now, as such charts look today unless it says otherwise."""
        if "palette" in self.model_fields_set:
            return self
        return self.model_copy(update={"palette": NEW_PALETTE, "notes": "full"})


def counted(request: CountChartRequest) -> dict[str, Any]:
    """The grid's groups, outcomes and counts by group."""
    grid_request = TableRequest(table_type="contingency", cells=request.cells)
    header = "结果" if request.locale == "zh" else "Outcome"
    table: dict[str, Any] = count_table(grid(grid_request), header, request.struck)["table"]
    if request.bars is None:
        return table
    return {
        "groups": table["outcomes"],
        "outcomes": table["groups"],
        "counts": [list(row) for row in zip(*table["counts"], strict=True)],
    }


def count_test(request: CountChartRequest, analysis: dict[str, Any]) -> str:
    """The test between the bars with its result, as the line under a new chart tells it."""
    zh = request.locale == "zh"
    name = getattr(METHODS[request.method].label, request.locale)
    if analysis.get("yatesApplied"):
        name += "（Yates 校正）" if zh else " with Yates's correction"
    return f"{name}{'：' if zh else ': '}{found_text(analysis, zh)}"


def count_chart(request: CountChartRequest) -> dict[str, Any]:
    zh = request.locale == "zh"
    table = counted(request)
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
    colors = [series_color(request.palette, index) for index in range(len(outcomes))]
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
    x_title = ("分组" if zh else "Group") if request.bars is None else ("结果" if zh else "Outcome")
    ticks = (
        [{"value": value, "label": f"{value}%"} for value in range(0, 101, 20)]
        if percent
        else axis_ticks(0, maximum)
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
            # As with the palette: what was stored before 2.7 keeps its look.
            **({"layout": GEOMETRY["layout"]["rule"]} if request.palette is not None else {}),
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
                        "title": x_title,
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
        "disclosures": [
            getattr(COUNTS_ORDER, request.locale),
            *([count_test(request, analysis)] if request.notes else []),
        ],
    }
    plan["planHash"] = plan_hash(plan)
    return {
        "plan": plan,
        "analysis": {"method": method.key, "methodVersion": method.version, **analysis},
    }


def table_name(table: dict[str, Any], *, percent: bool) -> str:
    """What tells a captured count chart from the others in the list of a figure's charts."""
    outcomes = short_list(table["outcomes"], " / ") + (", %" if percent else "")
    return f"{outcomes} ({short_list(table['groups'], ', ')})"


def count_source(request: CountChartRequest) -> dict[str, Any]:
    """Freeze a count chart as a figure panel. Its rows are the table's cells, not observations."""
    chart = count_chart(request)
    panel = chart["plan"]["panels"][0]
    table = counted(request)
    groups = table["groups"]
    rows: list[dict[str, Any]] = []
    marks: list[dict[str, Any]] = []
    for column, mark in enumerate(panel["marks"]):
        for index, group in enumerate(groups):
            count = table["counts"][index][column]
            identifier = f"cell:{index}:{column}"
            rows.append(
                {
                    "id": identifier,
                    "sampleId": None,
                    "sampleLabel": f"{group} / {mark['group']}",
                    "value": count,
                    "unit": "count",
                    "values": {"group": group, "outcome": mark["group"], "count": count},
                    "lineage": [],
                }
            )
            marks.append(
                {
                    "kind": "aggregate",
                    "x": index,
                    "y": (mark["y0"][index] + mark["y1"][index]) / 2,
                    "rowIds": [identifier],
                    "label": f"{group} / {mark['group']}: {count}",
                }
            )
    digest = plan_hash(chart)
    return {
        "kind": "contingency",
        "title": table_name(table, percent=request.style == "percent_stacked"),
        "countChart": {"request": request.model_dump(), **chart},
        "revisionId": f"counts:{digest[:12]}",
        "unit": "%" if request.style == "percent_stacked" else "count",
        "rows": rows,
        "marks": marks,
        "observations": sum(row["values"]["count"] for row in rows),
        "resultSha256": digest,
        "sampled": False,
        "xSignature": ["count-groups", *groups],
        "ySignature": ["count", request.style],
    }
