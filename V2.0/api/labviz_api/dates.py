"""Dates as X: how one is read, written and ticked.

A date is a number, the days since 1970-01-01 of the calendar as it is written. It has no time
zone and every day has 24 hours, so nothing that was written is moved.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from functools import partial
from typing import Any, Literal

from .refusals import PreparationError

DateOrder = Literal["dmy", "mdy"]
ORDERS: tuple[DateOrder, ...] = ("dmy", "mdy")

EPOCH = date(1970, 1, 1).toordinal()
SECONDS = 86_400
# Labels are wider than numbers, so an axis holds fewer of them.
DATE_MAX_TICKS = 6
DATE_MARGIN = 0.05
# What the calendar can count, with room for the next tick.
EARLIEST, LATEST = (date(year, 1, 1).toordinal() - EPOCH for year in (2, 9999))

_TIME = r"(?:[T ]\s*(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?)?"
_YEAR_FIRST = re.compile(rf"(\d{{4}})([-/.])(\d{{1,2}})\2(\d{{1,2}}){_TIME}", re.ASCII)
_WORDS = re.compile(rf"(\d{{4}})\s*年\s*(\d{{1,2}})\s*月(?:\s*(\d{{1,2}})\s*日{_TIME})?", re.ASCII)
# A year of our time, and two digits after a hyphen: 1001-1 and 2024-1 are names.
_MONTH = re.compile(r"((?:1[89]|2[01])\d{2})(?:-(\d{2})|/(\d{1,2}))", re.ASCII)
_YEAR_LAST = re.compile(rf"(\d{{1,2}})([-/.])(\d{{1,2}})\2(\d{{4}}){_TIME}", re.ASCII)


def _days(year: str, month: str, day: str, hour: str, minute: str, second: str) -> float | None:
    # The axis needs room before and after.
    if not 1000 <= int(year) <= 9000 or int(hour) > 23 or int(minute) > 59 or float(second) >= 60:
        return None
    try:
        whole = date(int(year), int(month), int(day)).toordinal() - EPOCH
    except ValueError:
        return None
    return whole + (int(hour) * 3600 + int(minute) * 60 + float(second)) / SECONDS


def read_date(text: str, order: DateOrder | None = None) -> float | None:
    """The date a cell holds; one that ends in its year needs the order of day and month."""
    text = text.strip()
    if found := _YEAR_FIRST.fullmatch(text):
        year, _, month, day, *time = found.groups()
    elif found := _WORDS.fullmatch(text):
        year, month, day, *time = found.groups()
    elif found := _MONTH.fullmatch(text):
        year, month = found[1], found[2] or found[3]
        day, time = None, []
    elif found := _YEAR_LAST.fullmatch(text):
        first, _, second, year, *time = found.groups()
        if order is None and int(first) != int(second):
            return None
        day, month = (first, second) if order == "dmy" else (second, first)
    else:
        return None
    hour, minute, seconds = ((part or "0") for part in (*time, None, None, None)[:3])
    return _days(year, month, day or "1", hour, minute, seconds)


def either_order(text: str) -> bool:
    """Whether a cell is a date in one order of day and month at least, and not the same in both."""
    found = _YEAR_LAST.fullmatch(text.strip())
    return bool(found) and read_date(text, "dmy") != read_date(text, "mdy")


def means_date(text: str) -> bool:
    return any(read_date(text, order) is not None for order in ORDERS)


def date_order(cells: Iterable[str]) -> DateOrder | None:
    """The order that one cell settles for its column, as 31/12/2026 does; None where none does."""
    for cell in cells:
        orders = [order for order in ORDERS if read_date(cell, order) is not None]
        if len(orders) == 1:
            return orders[0]
    return None


def date_text(value: float) -> str:
    """A date as people sort it, with its time only where it has one."""
    day, rest = divmod(round(value * SECONDS * 1000), SECONDS * 1000)
    text = date.fromordinal(day + EPOCH).isoformat()
    if not rest:
        return text
    minutes, rest = divmod(rest, 60_000)
    seconds = f":{rest / 1000:06.3f}".rstrip("0").rstrip(".") if rest else ""
    return f"{text} {minutes // 60:02}:{minutes % 60:02}{seconds}"


def place_on_x(result: dict[str, Any], x: float) -> float | str:
    """A place on the X of a chart, as it is told in words and tables."""
    return date_text(x) if result.get("xKind") == "date" else x


def date_domain(low: float, high: float) -> tuple[float, float]:
    """The axis around dates: a margin at both ends, or two days around a single one."""
    margin = (high - low) * DATE_MARGIN or 2.0
    return low - margin, high + margin


def _even(seconds: int, start: int, low: float, high: float) -> Iterator[float]:
    """Every so many seconds, counted from a day."""
    first = math.ceil((low - start) * SECONDS / seconds - 1e-6)
    last = math.floor((high - start) * SECONDS / seconds + 1e-6)
    return (start + index * seconds / SECONDS for index in range(first, last + 1))


def _months(months: int, low: float, high: float) -> Iterator[float]:
    start = date.fromordinal(math.floor(low) + EPOCH)
    # The calendar begins in year 1 and ends in 9999.
    for index in range(max(start.year * 12 + start.month - 1, 12) // months, 120_000 // months):
        year, month = divmod(index * months, 12)
        if year:
            value = float(date(year, month + 1, 1).toordinal() - EPOCH)
            if value > high:
                return
            if value >= low:
                yield value


#: Seconds to two days, then weeks from a Monday (1970-01-05).
_EVEN = (
    *((seconds, 0) for seconds in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800)),
    *((hours * 3600, 0) for hours in (1, 2, 3, 6, 12, 24, 48)),
    *((weeks * 7 * SECONDS, 4) for weeks in (1, 2)),
)
_YEARS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
#: Each distance between ticks in days, with what places them.
STEPS: tuple[tuple[float, Callable[[float, float], Iterator[float]]], ...] = (
    *((seconds / SECONDS, partial(_even, seconds, start)) for seconds, start in _EVEN),
    *((months * 30.4, partial(_months, months)) for months in (1, 3, 6)),
    *((years * 365.2, partial(_months, years * 12)) for years in _YEARS),
)


def date_ticks(low: float, high: float, limit: int = DATE_MAX_TICKS) -> list[dict[str, Any]]:
    """Ticks at the smallest calendar step that fits: midnights, Mondays, first days of a month."""
    if not EARLIEST <= low < high <= LATEST:
        raise PreparationError("chart-axis-range", "These values are too extreme to plot.")
    values: list[float] = []
    denser: list[float] = []
    for step, placed in STEPS:
        if (high - low) / step > limit + 1:
            continue
        values = list(placed(low, high))
        if len(values) <= limit:
            break
        denser = values
    # From two days to a week, a short span can hold a single Monday.
    if len(values) < 2 and denser:
        values = denser
    return [
        {"value": value, "label": label}
        for value, label in zip(values, date_labels(values), strict=True)
    ]


def date_labels(values: list[float]) -> list[str]:
    """Labels of ticks: years or months where every tick begins one, else days, else the time.

    Among times, a tick says its day only where it is another day than that of the tick before.
    """
    texts = [date_text(value) for value in values]
    if all(len(text) == 10 for text in texts):
        for end, length in (("-01-01", 4), ("-01", 7)):
            if len(texts) > 1 and all(text.endswith(end) for text in texts):
                return [text[:length] for text in texts]
        return texts
    days = [None, *(text[:10] for text in texts)]
    return [
        text[11:] if len(text) > 10 and text[:10] == before else text
        for text, before in zip(texts, days, strict=False)
    ]
