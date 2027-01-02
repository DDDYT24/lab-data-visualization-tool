"""Build the Kaplan–Meier plan shared by survival preview, export and figure panels."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any, Literal, Self, cast

from pydantic import Field

from .chart_notes import bracket_label
from .engine.stats.methods import METHODS, Inputs
from .engine.stats.methods.base import SurvivalRow
from .engine.text import Text
from .plan_ticks import AXIS_NICE_RULE, axis_ticks, bar_domain
from .refusals import PreparationError
from .render_contract import GEOMETRY
from .render_plan import CONTRACT, RESULT_ROOM, plan_hash
from .research_charts import MAX_GROUPS
from .research_contract import ResearchModel
from .research_styles import NEW_PALETTE, PaletteName, series_color
from .research_tables import GridCells, TableRequest, grid, short_list
from .table_rules import StruckCells, survival_table

CENSOR_MARKS = Text("Tick marks indicate right censoring.", "短竖线表示右删失。")


class SurvivalChartRequest(ResearchModel):
    table_type: Literal["survival"]
    cells: GridCells
    #: Absent when empty, as in the request of a count chart.
    struck: StruckCells = Field(default_factory=list, exclude_if=lambda value: not value)
    confidence: float = Field(default=0.95, ge=0.5, le=0.999)
    confidence_band: bool = True
    locale: Literal["en", "zh"] = "en"
    #: The unit named on the time axis, in the user's words.
    time_unit: str = Field(default="", max_length=32, exclude_if=lambda value: not value)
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


def subjects(request: SurvivalChartRequest) -> tuple[SurvivalRow, ...]:
    """The time, event and group of each subject that is not struck out."""
    cells = grid(TableRequest(table_type="survival", cells=request.cells))
    return cast(tuple[SurvivalRow, ...], survival_table(cells, request.struck)["table"]["rows"])


def median_notes(analysis: dict[str, Any]) -> list[Text]:
    """Which rule gave a median, where survival stays at 50 % and more than one time would do."""
    notes = []
    for curve in analysis["curves"]:
        if stretch := curve.get("medianStretch"):
            start, end = (format(time, ".10g") for time in stretch)
            notes.append(
                Text(
                    f"Survival in {curve['group']} is exactly 50% from {start} to {end}; its "
                    "median is the middle of that stretch.",
                    f"{curve['group']} 的生存率在 {start} 至 {end} 之间恰为 50%，"
                    "中位生存时间取这一段的中点。",
                )
            )
    return notes


def drawing_notes(analysis: dict[str, Any], *, band: bool) -> list[Text]:
    """What the censor marks and the shading of a chart mean."""
    notes = [CENSOR_MARKS] if any(any(c["censored"]) for c in analysis["curves"]) else []
    if band:
        level = f"{analysis['confidence']:.1%}".replace(".0%", "%")
        notes.append(
            Text(
                f"Shading shows {level} pointwise log-log confidence intervals.",
                f"阴影表示 {level} 逐点 log-log 置信区间。",
            )
        )
    return notes + median_notes(analysis)


def follow_axes(panel: dict[str, Any], curves: list[dict[str, Any]]) -> None:
    """Fit what depends on the axes to those the panel has now: the numbers at risk stand at its
    time ticks, and no probability above one is named."""
    times = [tick["value"] for tick in panel["axes"]["x"]["ticks"]]
    y_axis = panel["axes"]["y"]
    y_axis["ticks"] = [tick for tick in y_axis["ticks"] if tick["value"] <= 1]
    risk = panel["riskTable"]
    # Subjects ending at a tick are still at risk immediately before that time.
    panel["riskTable"] = {
        **risk,
        "rows": [
            {
                **row,
                "counts": [[*curve["atRisk"], 0][bisect_left(curve["time"], t)] for t in times],
            }
            for row, curve in zip(risk["rows"], curves, strict=True)
        ],
    }


def survival_chart(request: SurvivalChartRequest) -> dict[str, Any]:
    rows = subjects(request)
    if len({group for _, _, group in rows}) > MAX_GROUPS:
        raise PreparationError("chart-many-groups", f"Filter to at most {MAX_GROUPS} groups.")
    inputs = Inputs([], survival=rows, confidence=request.confidence)
    km, log_rank = METHODS["kaplan_meier"], METHODS["log_rank"]
    survival = km.compute(inputs)
    curves = survival["curves"]
    tested, refused = None, None
    if len(curves) > 1:
        try:
            tested = log_rank.compute(inputs)
        except PreparationError as error:
            if error.code != "survival-no-overlap":
                raise
            refused = error.body()
    # As with the palette: what was stored before 2.7 keeps its look.
    new = request.palette is not None
    zh = request.locale == "zh"
    result_text = (
        f"{'对数秩检验' if zh else 'Log-rank'} {bracket_label(tested['p'], 'p')}"
        if tested and new
        else None
    )
    # The result has the room above the curves to itself.
    top = 1.04 + (RESULT_ROOM if result_text else 0)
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
        risk_rows.append({"group": group, "color": color, "counts": []})
        legend.append({"label": group, "color": color, "symbol": "line"})

    notes = drawing_notes(survival, band=request.confidence_band)
    plan: dict[str, Any] = {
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
            **({"layout": GEOMETRY["layout"]["rule"]} if new else {}),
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
                        "title": ("时间" if zh else "Time")
                        + (f" ({request.time_unit})" if request.time_unit else ""),
                        "niceRule": AXIS_NICE_RULE,
                        "grid": False,
                    },
                    "y": {
                        "scale": "linear",
                        "domain": [0, top],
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
        "disclosures": [getattr(note, request.locale) for note in notes],
    }
    panel = plan["panels"][0]
    follow_axes(panel, curves)
    if result_text:
        middle = (x_domain[0] + x_domain[1]) / 2
        panel["notes"] = [{"kind": "text", "x": middle, "y": 0.93 * top, "text": result_text}]
    plan["planHash"] = plan_hash(plan)
    analysis = {"method": km.key, "methodVersion": km.version, **survival}
    chart = {"plan": plan, "analysis": analysis, "logRank": None}
    if tested:
        chart["logRank"] = {
            "method": log_rank.key,
            "methodVersion": log_rank.version,
            **tested,
            # As the figure says it.
            "pText": bracket_label(tested["p"], "p"),
        }
    if refused:
        chart["logRankRefusal"] = refused
    return chart


def survival_name(groups: list[str], request: SurvivalChartRequest) -> str:
    """What tells a captured survival chart from the others in the list of a figure's charts."""
    zh = request.locale == "zh"
    kind = "生存曲线" if zh else "Survival"
    if not request.confidence_band:
        kind += "，无置信区间" if zh else " without CI"
    return f"{kind} ({short_list(groups, ', ')})"


def survival_source(request: SurvivalChartRequest) -> dict[str, Any]:
    """Freeze a survival chart as a figure panel. Each row is one subject."""
    chart = survival_chart(request)
    zh = request.locale == "zh"
    ends = {1: "事件", 0: "删失"} if zh else {1: "event", 0: "censored"}
    rows: list[dict[str, Any]] = []
    at: dict[tuple[str, float], list[str]] = {}
    for index, (time, event, group) in enumerate(subjects(request)):
        identifier = f"subject:{index}"
        at.setdefault((group, time), []).append(identifier)
        rows.append(
            {
                "id": identifier,
                "sampleId": None,
                "sampleLabel": f"{group} / {ends[event]}",
                "value": time,
                "unit": "",
                "values": {"group": group, "time": time, "event": event},
                "lineage": [],
            }
        )
    curves = chart["analysis"]["curves"]
    marks = [
        {
            "kind": "aggregate",
            "x": time,
            "y": value,
            "rowIds": at[curve["group"], time],
            "label": f"{curve['group']}, {time:g}: "
            + ", ".join(f"{n} {ends[event]}" for event, n in ((1, events), (0, censored)) if n),
        }
        for curve in curves
        for time, value, events, censored in zip(
            curve["time"], curve["survival"], curve["events"], curve["censored"], strict=True
        )
    ]
    digest = plan_hash(chart)
    return {
        "kind": "survival",
        "title": survival_name([curve["group"] for curve in curves], request),
        "survivalChart": {"request": request.model_dump(), **chart},
        "revisionId": f"survival:{digest[:12]}",
        "unit": "",
        "rows": rows,
        "marks": marks,
        "resultSha256": digest,
        "sampled": False,
        "xSignature": ["survival-time"],
        "ySignature": ["survival-probability"],
    }
