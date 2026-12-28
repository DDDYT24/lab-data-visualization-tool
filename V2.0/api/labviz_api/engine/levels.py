"""The order of the levels of a factor."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from typing import Any

from .stats.methods.base import Level

#: A number in a label, with its sign where the minus is one ("Day -3", not "Day-3" or "0-24 h").
#: Thousands may be set off by commas and a power of ten written as "1e-9".
NUMBER = re.compile(
    r"((?:(?<![^\s(])[-−])?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:[eE][-+−]?\d+)?)"
)


def natural_key(level: Level) -> tuple[list[str | float], str]:
    """Text between numbers as text, the numbers as numbers: "Day 7" before "Day 14"."""
    parts = NUMBER.split(str(level))
    return [
        float(part.replace("−", "-").replace(",", "")) if i % 2 else part
        for i, part in enumerate(parts)
    ], str(level)


def file_of(item: dict[str, Any]) -> str:
    return str(item["lineage"][0]["sourceId"])


def table_levels(observations: Collection[dict[str, Any]], field: str = "factorB") -> list[Any]:
    """The levels as the table has them from the top, the rows of several files after each other.

    One group after the other would put a level that the first group lacks last."""
    files = {name: at for at, name in enumerate(dict.fromkeys(map(file_of, observations)))}
    rows = sorted(observations, key=lambda item: (files[file_of(item)], item["lineage"][0]["row"]))
    return [level for level in dict.fromkeys(item.get(field) for item in rows) if level is not None]


def ordered_levels(levels: Collection[Level], order: str | list[str] | None) -> list[Level]:
    """Levels in numeric order when every one is a number (times, doses), else as `order` says.

    "table" keeps the order they are given in, which is that of the table, unless they differ only
    by their number ("Day 7", "Day 14"). None is V2.5's order, as text, which charts saved without
    an order keep.
    """
    if isinstance(order, list):
        place = {level: i for i, level in enumerate(order)}
        rest = ordered_levels([level for level in levels if level not in place], "natural")
        named = [level for level in levels if level in place]
        return [*sorted(named, key=lambda level: place[str(level)]), *rest]

    def number(level: Level) -> float | None:
        try:
            value = float(level)  # type: ignore[arg-type]
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    numbers = [number(level) for level in levels]
    if None not in numbers:
        pairs = sorted(zip(numbers, levels, strict=True), key=lambda pair: (pair[0], str(pair[1])))
        return [level for _, level in pairs]
    if order == "table":
        if len({tuple(NUMBER.split(str(level))[::2]) for level in levels}) > 1:
            return list(levels)
        order = "natural"
    return sorted(levels, key=natural_key if order == "natural" else str)
