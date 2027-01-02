"""How many units the values of a chart stand for, in the words of a figure."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection
from statistics import fmean
from typing import Any

from ..stats import SUMMARIES
from ..stats.units import are_means
from ..text import Text
from .base import Result

#: What a unit of the summary is told by; one of readings stands on every one of them.
UNIT_FIELDS = {"experimental_unit": "experimentalUnit", "sample": "sampleId"}


def holds_means(result: Result) -> bool:
    return are_means(point["observation"] for point in result["points"][:1])


#: The errors of a table of means in the words of a figure.
ERROR_NAMES = {
    "mean_sd": Text("SD", "标准差"),
    "mean_sem": Text("SEM", "标准误"),
    "mean_ci95": Text("95% confidence interval", "95% 置信区间"),
}


def given_text(result: Result) -> Text | None:
    """Where the means and error bars of a table of means come from; None for other data."""
    if not holds_means(result):
        return None
    choice = drawn_summary(result)
    kind = result["points"][0]["observation"]["errorKind"]
    if choice == "none" or not SUMMARIES[choice].half_width:
        text = Text("means as given in the data", "均值取自数据")
    elif kind == choice:
        text = Text("means and errors as given in the data", "均值与误差取自数据")
    else:
        name = ERROR_NAMES[kind]
        text = Text(
            f"calculated from the given mean, {name.en} and n",
            f"由数据给出的均值、{name.zh}和 n 算出",
        )
    if "normalisation" in result:
        return Text(
            f"{text.en}, scaled to the control, whose own error is not included",
            f"{text.zh}，并按对照换算，未计入对照自身的误差",
        )
    return text


def drawn_summary(result: Result) -> str:
    """The summary as a figure names it: means whose table gives no error at all have no bars."""
    choice = str(result["spec"]["summary"])
    if (
        choice != "none"
        and SUMMARIES[choice].half_width
        and holds_means(result)
        and all(point["observation"]["error"] is None for point in result["points"])
    ):
        return "mean"
    return choice


def weight_text(fits: Result, zh: bool) -> str | None:
    """What each mean weighs in the fit, without a full stop."""
    if "weightedBy" not in fits:
        return None
    error = ERROR_NAMES[fits["weightedBy"]]
    return f"按 1/误差² 加权，误差为{error.zh}" if zh else f"weighted by 1/error² ({error.en})"


def unit_counts(result: Result) -> dict[Any, list[tuple[int | None, int]]]:
    """By group, for each level drawn beside the others: its n and its readings.

    The n is of the units the summary has one value of. It is None where a value names no unit,
    and where the summary is of readings that share a declared one, which are not independent.
    A mean of the data counts as often as they say; a group with one that says nothing has none.
    """
    if holds_means(result):
        given: dict[Any, list[int | None]] = defaultdict(list)
        for point in result["points"]:
            given[point["observation"]["group"]].append(point["observation"].get("n"))
        return {
            group: [] if None in found else [(n, n) for n in found if n is not None]
            for group, found in given.items()
        }
    field = UNIT_FIELDS.get(result["spec"]["summaryUnit"])
    level = (
        "factorB" if "factorLevels" in result else "time" if result["spec"]["pairTimes"] else None
    )
    readings: Counter[tuple[Any, Any]] = Counter()
    units: dict[tuple[Any, Any], set[str | None]] = defaultdict(set)
    for point in result["points"]:
        item = point["observation"]
        place = (item["group"], level and item[level])
        readings[place] += 1
        units[place].add(item[field or "experimentalUnit"])
    counts: dict[Any, list[tuple[int | None, int]]] = defaultdict(list)
    for place, count in readings.items():
        n = None if None in units[place] else len(units[place])
        if field is None and n != count:
            n = count if n is None else None
        counts[place[0]].append((n, count))
    return counts


def place_counts(result: Result) -> list[tuple[int | None, int]]:
    """`unit_counts` of every place a mean is drawn at: a group, its level and its X."""
    field = UNIT_FIELDS.get(result["spec"]["summaryUnit"])
    levels = [
        name
        for name, known in (("factorB", "factorLevels"), ("xValue", "xField"))
        if known in result
    ]
    if result["spec"]["pairTimes"]:
        levels.append("time")
    found: dict[tuple[Any, ...], list[str | None]] = defaultdict(list)
    for point in result["points"]:
        item = point["observation"]
        found[(item["group"], *(item[level] for level in levels))].append(
            item[field or "experimentalUnit"]
        )
    counts: list[tuple[int | None, int]] = []
    for units in found.values():
        n = None if None in units else len(set(units))
        if field is None and n != len(units):
            n = len(units) if n is None else None
        counts.append((n, len(units)))
    return counts


def group_counts(result: Result) -> list[dict[str, list[int] | None]]:
    """For each group as drawn, the least and the most n and readings of its places.

    `n` is None where `unit_counts` has none for one of them.
    """
    counts = unit_counts(result)
    means = holds_means(result)
    found: list[dict[str, list[int] | None]] = []
    for group in result["groups"]:
        places = counts.get(group["label"], [(0, 0)])
        units = [n for n, _ in places if n is not None]
        readings = [count for _, count in places]
        if means and not places:
            found.append({"n": None, "readings": None})
            continue
        found.append(
            {
                "n": [min(units), max(units)] if len(units) == len(places) else None,
                "readings": [min(readings), max(readings)],
            }
        )
    return found


def column_numbers(result: Result) -> list[dict[str, Any]] | None:
    """How many values of each source column the chart holds, and their mean.

    None for a chart of normalised values, which are not the ones in the columns, and for one of
    means.
    """
    if "normalisation" in result or holds_means(result):
        return None
    columns: dict[str, list[float]] = defaultdict(list)
    for point in result["points"]:
        item = point["observation"]
        columns[item["lineage"][0]["column"]].append(item["value"])
    return [
        {"column": name, "n": len(values), "mean": fmean(values)}
        for name, values in columns.items()
    ]


def averages_repeats(result: Result) -> bool:
    """Whether some unit has several readings at one place, averaged before the summary."""
    field = UNIT_FIELDS.get(result["spec"]["summaryUnit"])
    if field is None or holds_means(result):
        return False
    items = [point["observation"] for point in result["points"]]
    # A chart of groups takes every reading of a unit together; one over x those at the same x.
    level = (
        "factorB"
        if "factorLevels" in result or "heat" in result
        else "xValue"
        if "xField" in result
        else None
    )
    places = {(item["group"], level and item[level], item[field]) for item in items}
    return len(places) < len(items)


def span(values: Collection[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def count_text(counts: list[tuple[int | None, int]], locale: str) -> str:
    """ "n = 8", with the readings on a second line where they are more than the units."""
    if not counts:
        return ""
    readings = span([count for _, count in counts])
    units = [n for n, _ in counts if n is not None]
    zh = locale == "zh"
    if len(units) < len(counts):
        return f"{readings} 个读数" if zh else f"{readings} readings"
    text = f"n = {span(units)}"
    if units == [count for _, count in counts]:
        return text
    return f"{text}\n（{readings} 个读数）" if zh else f"{text}\n({readings} readings)"
