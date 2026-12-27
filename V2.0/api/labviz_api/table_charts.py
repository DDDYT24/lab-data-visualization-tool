"""Charts that are computed from the cells of a table of their own: counts and survival.

One entry each says how such a chart is read, computed, captured for a figure and described. What
works with a captured panel finds the entry with ``table_chart`` and asks it, so that nothing else
has to tell the two apart. The kinds of research charts stand in ``engine/layers``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .engine.stats.methods import METHODS
from .research_count_chart import COUNTS_ORDER, CountChartRequest, count_chart, count_source
from .research_preparation import ChartTableType
from .research_survival_chart import (
    SurvivalChartRequest,
    drawing_notes,
    median_notes,
    survival_chart,
    survival_source,
)
from .research_tables import TableRequest, grid

TableChartRequest = CountChartRequest | SurvivalChartRequest


@dataclass(frozen=True)
class TableData:
    """The rows of a captured chart as a research output lists them."""

    columns: tuple[str, ...]
    policy: str
    role: str
    analysis: dict[str, Any]
    count: int
    excluded: int | None


@dataclass(frozen=True)
class TableChart:
    #: Its key in a captured panel, which is stored.
    key: Literal["countChart", "survivalChart"]
    #: The type of its table, and the kind of its panel and plan.
    kind: ChartTableType
    #: Its key in a reproduction bundle and in the examples.
    recipe: Literal["counts", "survival"]
    filename: str
    request: type[CountChartRequest] | type[SurvivalChartRequest]
    compute: Callable[[Any], dict[str, Any]]
    #: The chart as the panel of a figure, with its rows.
    capture: Callable[[Any], dict[str, Any]]
    # The rest is asked of a captured panel.
    sizes: Callable[[dict[str, Any]], list[dict[str, Any]]]
    #: The analyses kept with it, the test last.
    analyses: Callable[[dict[str, Any]], list[dict[str, Any]]]
    method: Callable[[dict[str, Any], str], str]
    #: The caption that begins with the given name of the chart.
    caption: Callable[[dict[str, Any], str, str], str]
    #: What the footer of a panel says about its rows.
    footer: Callable[[dict[str, Any]], str]
    data: Callable[[dict[str, Any]], TableData]


def number(value: int | float) -> str:
    return format(value, ".8g")


def group_sizes(groups: list[dict[str, Any]], locale: str) -> str:
    labels = []
    for group in groups:
        name = group["group"] or ("Unlabelled group" if locale == "en" else "未命名组")
        if group.get("level") is not None:
            name += f" / {group['level']}"
        labels.append(f"{name} (n = {number(group['n'])})")
    return (", " if locale == "en" else "、").join(labels)


def test_result(analysis: dict[str, Any]) -> str:
    result = f"p = {analysis['p']:.3g}"
    if statistic := analysis["statistic"]:
        result = f"{statistic['name']}({analysis['df']}) = {statistic['value']:.4g}, {result}"
    return result


def count_method(analysis: dict[str, Any], locale: str) -> str:
    method = METHODS[analysis["method"]]
    name = getattr(method.label, locale)
    if analysis.get("yatesApplied"):
        name += " with Yates's correction" if locale == "en" else "（Yates 校正）"
    result = test_result(analysis)
    # The screen gives the same warning beside the chart.
    low = analysis.get("lowExpectedCounts")
    if locale == "zh":
        space = " " if name[0].isascii() else ""
        warning = "期望计数偏小，p 值可能不可靠。" if low else ""
        return f"对计数采用{space}{name}，{result.replace(', p', '，p')}。{warning}"
    warning = " Small expected counts can make the p-value unreliable." if low else ""
    return f"We compared the counts using {name}: {result}.{warning}"


def count_sizes(panel: dict[str, Any]) -> list[dict[str, Any]]:
    totals: dict[str, int] = {}
    for row in panel["rows"]:
        cell = row["values"]
        totals[cell["group"]] = totals.get(cell["group"], 0) + cell["count"]
    return [{"group": name, "n": n} for name, n in totals.items()]


def count_analyses(panel: dict[str, Any]) -> list[dict[str, Any]]:
    return [panel["countChart"]["analysis"]]


def count_caption(panel: dict[str, Any], description: str, locale: str) -> str:
    sizes = group_sizes(count_sizes(panel), locale)
    order = getattr(COUNTS_ORDER, locale).rstrip(".。")
    return description + (f". {sizes}. {order}" if locale == "en" else f"。{sizes}。{order}")


def count_data(panel: dict[str, Any]) -> TableData:
    return TableData(
        columns=("group", "outcome", "count"),
        policy="Counts as entered.",
        role="Counts entered in a table; it holds no observation-level rows.",
        analysis=panel["countChart"]["analysis"],
        count=panel["observations"],
        excluded=None,
    )


def survival_method(survival: dict[str, Any], locale: str) -> str:
    """How the curves were estimated, their medians, and the test between them."""
    analysis, tested = survival["analysis"], survival["logRank"]
    level = f"{analysis['confidence']:.1%}".replace(".0%", "%")
    zh = locale == "zh"

    def shown(value: float | None) -> str:
        if value is None:
            return "未达到" if zh else "not reached"
        return format(value, ".4g")

    medians = []
    for curve in analysis["curves"]:
        median = curve["median"]
        text = f"{curve['group']} {shown(median['value'])}"
        if median["value"] is not None:
            low, high = shown(median["lower"]), shown(median["upper"])
            text += f"（{level} CI {low} 至 {high}）" if zh else f" ({level} CI {low} to {high})"
        medians.append(text)
    stretches = [getattr(note, locale) for note in median_notes(analysis)]
    if zh:
        sentences = [
            f"生存概率采用 Kaplan–Meier 法估计，{level} 置信区间为逐点 log-log 区间。",
            f"中位生存时间：{'；'.join(medians)}。",
            *stretches,
        ]
    else:
        sentences = [
            f"We estimated survival with the Kaplan–Meier method and pointwise log-log {level} "
            "confidence intervals.",
            f"Median survival: {'; '.join(medians)}.",
            *stretches,
        ]
    if tested:
        result = test_result(tested)
        sentences.append(
            f"组间比较采用对数秩检验，{result.replace(', p', '，p')}。"
            if zh
            else f"We compared the groups using the log-rank test: {result}."
        )
    elif "logRankRefusal" in survival:
        sentences.append(
            "没有可供比较的事件时间，因此未做对数秩检验。"
            if zh
            else "No event time allows a comparison, so there is no log-rank test."
        )
    return ("" if zh else " ").join(sentences)


def survival_sizes(panel: dict[str, Any]) -> list[dict[str, Any]]:
    curves = panel["survivalChart"]["analysis"]["curves"]
    return [{"group": curve["group"], "n": curve["atRisk"][0]} for curve in curves]


def survival_analyses(panel: dict[str, Any]) -> list[dict[str, Any]]:
    survival = panel["survivalChart"]
    tested = survival["logRank"]
    return [survival["analysis"], *([tested] if tested else [])]


def survival_caption(panel: dict[str, Any], description: str, locale: str) -> str:
    survival = panel["survivalChart"]
    curves = survival["analysis"]["curves"]
    followed = [(c["group"], c["atRisk"][0], sum(c["events"])) for c in curves]
    if locale == "en":
        sizes = ", ".join(
            f"{group} (n = {n}, {events} {'event' if events == 1 else 'events'})"
            for group, n, events in followed
        )
    else:
        sizes = "、".join(f"{group} (n = {n}，{events} 个事件)" for group, n, events in followed)
    band = survival["request"]["confidenceBand"]
    notes = [
        getattr(note, locale).rstrip(".。")
        for note in drawing_notes(survival["analysis"], band=band)
    ]
    return (". " if locale == "en" else "。").join([description, sizes, *notes])


def survival_footer(panel: dict[str, Any]) -> str:
    events = sum(row["values"]["event"] for row in panel["rows"])
    return f"Events={events}; censored={len(panel['rows']) - events}"


def survival_data(panel: dict[str, Any]) -> TableData:
    survival = panel["survivalChart"]
    request = TableRequest(table_type="survival", cells=survival["request"]["cells"])
    count = len(panel["rows"])
    return TableData(
        columns=("group", "time", "event"),
        policy="Each row is one subject; event 0 is right-censored.",
        role=(
            "Follow-up times and events entered in a table; subjects struck out are "
            "listed in the chart request only."
        ),
        analysis={**survival["analysis"], "logRank": survival["logRank"]},
        count=count,
        excluded=len(grid(request)) - 1 - count,
    )


COUNTS = TableChart(
    key="countChart",
    kind="contingency",
    recipe="counts",
    filename="count-chart",
    request=CountChartRequest,
    compute=count_chart,
    capture=count_source,
    sizes=count_sizes,
    analyses=count_analyses,
    method=lambda panel, locale: count_method(panel["countChart"]["analysis"], locale),
    caption=count_caption,
    footer=lambda panel: f"Counted observations={panel['observations']}",
    data=count_data,
)
SURVIVAL = TableChart(
    key="survivalChart",
    kind="survival",
    recipe="survival",
    filename="survival-chart",
    request=SurvivalChartRequest,
    compute=survival_chart,
    capture=survival_source,
    sizes=survival_sizes,
    analyses=survival_analyses,
    method=lambda panel, locale: survival_method(panel["survivalChart"], locale),
    caption=survival_caption,
    footer=survival_footer,
    data=survival_data,
)
TABLE_CHARTS = (COUNTS, SURVIVAL)


def table_chart(panel: dict[str, Any]) -> TableChart | None:
    """The entry of a captured panel; None for a research chart and for a classic panel."""
    return next((table for table in TABLE_CHARTS if table.key in panel), None)


def requested(body: TableChartRequest) -> TableChart:
    """The entry of the chart that is asked for."""
    return next(table for table in TABLE_CHARTS if isinstance(body, table.request))


def shows_counts(plan: dict[str, Any]) -> bool:
    """Whether a plan is a chart of counts, whose numbers stand above its bars."""
    return bool(plan["source"]["kind"] == COUNTS.kind)
