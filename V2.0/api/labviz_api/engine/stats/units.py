"""Summaries of observations or declared unit means."""

from collections import defaultdict
from statistics import mean
from typing import Any

from ...refusals import PreparationError
from . import SUMMARIES
from .summaries import quartiles


def _declared_repeats(members: list[dict[str, Any]]) -> bool:
    repeats = {item["technicalRepeat"] for item in members}
    return (
        None not in repeats
        and len(repeats) == len(members)
        and len({item["time"] for item in members}) == 1
        and len({item["sampleId"] for item in members}) == 1
    )


def fit_values(items: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """Within one group, average declared repeats of the same sample at the same x."""
    buckets: dict[tuple[float, str | None, str], list[int]] = defaultdict(list)
    values = {index: float(item["value"]) for index, item in enumerate(items)}
    for index, item in enumerate(items):
        if item["technicalRepeat"] is not None and item["sampleId"] is not None:
            buckets[item["xValue"], item["experimentalUnit"], item["sampleId"]].append(index)
    for indexes in buckets.values():
        if len(indexes) > 1 and _declared_repeats([items[index] for index in indexes]):
            values[indexes[0]] = mean(values[index] for index in indexes)
            for index in indexes[1:]:
                del values[index]
    return [items[index]["xValue"] for index in values], list(values.values())


def counted_repeats(items: list[dict[str, Any]], n: int) -> dict[str, int] | None:
    """Disclose counted values that share an experimental unit within their group."""
    if any(item["experimentalUnit"] is None for item in items):
        return None
    units = {(item["group"], item["experimentalUnit"]) for item in items}
    return {"observations": n, "units": len(units)} if n > len(units) else None


def summary_values(items: list[dict[str, Any]], unit: str) -> list[float]:
    if unit == "observation":
        return [float(item["value"]) for item in items]
    key = "sampleId" if unit == "sample" else "experimentalUnit"
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if item[key] is None:
            raise PreparationError(
                "chart-unknown-summary-unit", "Declare all selected summary-unit identities."
            )
        buckets[item[key]].append(item)
    values = []
    for members in buckets.values():
        if len(members) > 1 and not _declared_repeats(members):
            raise PreparationError(
                "chart-ambiguous-repeat",
                "Filter to one time/measurement or declare unique technical repeats.",
            )
        values.append(mean(item["value"] for item in members))
    return values


def summarize(items: list[dict[str, Any]], choice: str, unit: str) -> dict[str, Any]:
    if choice == "none":
        return {"summary": None, "summaryN": None}
    values = summary_values(items, unit)
    method = SUMMARIES[choice]
    center = method.compute(values)
    summary: dict[str, Any] = {"summary": center, "summaryN": len(values)}
    if method.half_width or method.quartiles:
        if len(values) < 2:
            raise PreparationError(
                "chart-interval-small", "An interval needs at least two values in each summary."
            )
        if method.half_width:
            error = method.half_width(values)
            summary["error"] = error
            summary["interval"] = [center - error, center + error]
        else:
            low, _, high = quartiles(values)
            summary["interval"] = [low, high]
    return summary
