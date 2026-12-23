"""Build the Kaplan–Meier plan shared by survival preview and export."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any, Literal, Self

from pydantic import Field

from .engine.stats.methods import METHODS, Inputs
from .plan_ticks import AXIS_NICE_RULE, axis_ticks, bar_domain
from .refusals import PreparationError
from .render_contract import GEOMETRY
from .render_plan import CONTRACT, plan_hash
from .research_charts import MAX_GROUPS
from .research_contract import ResearchModel
from .research_preparation import StruckCells
from .research_styles import NEW_PALETTE, PaletteName, series_color
from .research_tables import GridCells, TableRequest, grid, survival_table


class SurvivalChartRequest(ResearchModel):
    table_type: Literal["survival"]
    cells: GridCells
    #: Absent when empty, as in the request of a count chart.
    struck: StruckCells = Field(default_factory=list, exclude_if=lambda value: not value)
    confidence: float = Field(default=0.95, ge=0.5, le=0.999)
    confidence_band: bool = True
    locale: Literal["en", "zh"] = "en"
    #: Requests stored before 2.7 have none and are drawn with `COLORS`.
    palette: PaletteName | None = Field(default=None, exclude_if=lambda value: value is None)

    def new(self) -> Self:
        """The request of a chart made now, with today's palette unless it names one."""
        if "palette" in self.model_fields_set:
            return self
        return self.model_copy(update={"palette": NEW_PALETTE})


def _step_vertices(
    times: Sequence[float], values: Sequence[float | None]
) -> tuple[list[float], list[float]]:
    """Survival starts at one and drops at the event. End a band at its first undefined value."""
    x, y = [0.0], [1.0]
    for time, value in zip(times, values, strict=True):
        x.append(time)
        y.append(y[-1])
        if value is None:
            break
        x.append(time)
        y.append(value)
    return x, y


def survival_chart(request: SurvivalChartRequest) -> dict[str, Any]:
    cells = grid(TableRequest(table_type="survival", cells=request.cells))
    rows = survival_table(cells, request.struck)["table"]["rows"]
    if len({group for _, _, group in rows}) > MAX_GROUPS:
        raise PreparationError("chart-many-groups", f"Filter to at most {MAX_GROUPS} groups.")
    inputs = Inputs([], survival=rows, confidence=request.confidence)
    km, log_rank = METHODS["kaplan_meier"], METHODS["log_rank"]
    survival = km.compute(inputs)
    curves = survival["curves"]
    x_domain = bar_domain(0, max(curve["time"][-1] for curve in curves) or 1.0)
    x_ticks = axis_ticks(*x_domain)
    bands, lines, censors, legend, risk_rows = [], [], [], [], []
    for index, curve in enumerate(curves):
        group = curve["group"]
        color = series_color(request.palette, index)
        times, probability = curve["time"], curve["survival"]
        x, y = _step_vertices(times, probability)
        common = {"group": group, "color": color, "axis": "y"}
        if request.confidence_band:
            band_x, lower = _step_vertices(times, curve["lower"])
            _, upper = _step_vertices(times, curve["upper"])
            bands.append(
                {
                    **common,
                    "kind": "band",
                    "id": f"interval:{index}",
                    "opacity": 0.16,
                    "x": band_x,
                    "lower": lower,
                    "upper": upper,
                }
            )
        lines.append(
            {
                **common,
                "kind": "polyline",
                "id": f"survival:{index}",
                "width": 1.75,
                "lineStyle": "solid",
                "markerSize": 0,
                "x": x,
                "y": y,
                "decimation": None,
            }
        )
        # A mark at an event/censor tie shows the probability just after its event drop.
        if any(curve["censored"]):
            censored = [
                (time, value)
                for time, value, count in zip(times, probability, curve["censored"], strict=True)
                if count
            ]
            censors.append(
                {
                    **common,
                    "kind": "points",
                    "id": f"censor:{index}",
                    "marker": "|",
                    "size": 7,
                    "opacity": 1.0,
                    "x": [time for time, _ in censored],
                    "y": [value for _, value in censored],
                    "sourceRefs": [],
                    "decimation": None,
                }
            )
        # Subjects ending at the tick are still at risk immediately before that time.
        at_risk = [*curve["atRisk"], 0]
        risk_rows.append(
            {
                "group": group,
                "color": color,
                "counts": [at_risk[bisect_left(times, tick["value"])] for tick in x_ticks],
            }
        )
        legend.append({"label": group, "color": color, "symbol": "line"})

    zh = request.locale == "zh"
    disclosures = []
    if censors:
        disclosures.append("短竖线表示右删失。" if zh else "Tick marks indicate right censoring.")
    if request.confidence_band:
        level = f"{request.confidence:.1%}".replace(".0%", "%")
        disclosures.append(
            f"阴影表示 {level} 逐点 log-log 置信区间。"
            if zh
            else f"Shading shows {level} pointwise log-log confidence intervals."
        )
    plan = {
        "schemaVersion": 1,
        "contract": CONTRACT,
        "source": {
            "kind": "survival",
            "resultSha256": plan_hash({"rows": rows, "confidence": request.confidence}),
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
                "title": "Kaplan–Meier 生存曲线" if zh else "Kaplan–Meier survival",
                "axes": {
                    "x": {
                        "scale": "linear",
                        "domain": x_domain,
                        "ticks": x_ticks,
                        "title": "时间" if zh else "Time",
                        "niceRule": AXIS_NICE_RULE,
                        "grid": False,
                    },
                    "y": {
                        "scale": "linear",
                        "domain": [0, 1.04],
                        "ticks": axis_ticks(0, 1),
                        "title": "生存概率" if zh else "Survival probability",
                        "niceRule": AXIS_NICE_RULE,
                        "grid": True,
                    },
                    "y2": None,
                    "z": None,
                },
                "marks": [*bands, *lines, *censors],
                "legend": legend,
                "riskTable": {"title": "风险人数" if zh else "Number at risk", "rows": risk_rows},
            }
        ],
        "disclosures": disclosures,
    }
    plan["planHash"] = plan_hash(plan)
    analysis = {"method": km.key, "methodVersion": km.version, **survival}
    chart = {"plan": plan, "analysis": analysis, "logRank": None}
    if len(curves) > 1:
        try:
            chart["logRank"] = {
                "method": log_rank.key,
                "methodVersion": log_rank.version,
                **log_rank.compute(inputs),
            }
        except PreparationError as error:
            if error.code != "survival-no-overlap":
                raise
            chart["logRankRefusal"] = error.body()
    return chart
