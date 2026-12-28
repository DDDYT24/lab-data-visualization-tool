"""The order of the levels of a factor."""

from __future__ import annotations

import math
import re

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


def ordered_levels(levels: set[Level], order: str | list[str] | None) -> list[Level]:
    """Levels in numeric order when every one is a number (times, doses), else as `order` says.

    None is V2.5's order, as text, which charts saved without an order keep.
    """
    if isinstance(order, list):
        place = {level: i for i, level in enumerate(order)}
        rest = ordered_levels(levels - place.keys(), "natural")
        return [*sorted(levels & place.keys(), key=lambda level: place[str(level)]), *rest]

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
    return sorted(levels, key=natural_key if order == "natural" else str)
