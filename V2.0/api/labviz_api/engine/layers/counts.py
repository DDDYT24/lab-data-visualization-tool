"""How many units the values of a chart stand for, in the words of a figure."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection
from statistics import fmean
from typing import Any

from .base import Result

#: What a unit of the summary is told by; one of readings stands on every one of them.
UNIT_FIELDS = {"experimental_unit": "experimentalUnit", "sample": "sampleId"}


def unit_counts(result: Result) -> dict[Any, list[tuple[int | None, int]]]:
    """By group, for each level drawn beside the others: its n and its readings.

    The n is of the units the summary has one value of. It is None where a value names no unit,
    and where the summary is of readings that share a declared one, which are not independent.
    """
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


def group_counts(result: Result) -> list[dict[str, list[int] | None]]:
    """For each group as drawn, the least and the most n and readings of its places.

    `n` is None where `unit_counts` has none for one of them.
    """
    counts = unit_counts(result)
    found = []
    for group in result["groups"]:
        places = counts.get(group["label"], [(0, 0)])
        units = [n for n, _ in places if n is not None]
        readings = [count for _, count in places]
        found.append(
            {
                "n": [min(units), max(units)] if len(units) == len(places) else None,
                "readings": [min(readings), max(readings)],
            }
        )
    return found


def column_numbers(result: Result) -> list[dict[str, Any]] | None:
    """How many values of each source column the chart holds, and their mean.

    None for a chart of normalised values: those are not the ones in the columns.
    """
    if "normalisation" in result:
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
    if field is None:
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
    readings = span([count for _, count in counts])
    units = [n for n, _ in counts if n is not None]
    zh = locale == "zh"
    if len(units) < len(counts):
        return f"{readings} 个读数" if zh else f"{readings} readings"
    text = f"n = {span(units)}"
    if units == [count for _, count in counts]:
        return text
    return f"{text}\n（{readings} 个读数）" if zh else f"{text}\n({readings} readings)"
