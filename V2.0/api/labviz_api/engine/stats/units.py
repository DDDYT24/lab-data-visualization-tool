"""Summaries of observations or declared unit means."""

from collections import defaultdict
from statistics import mean
from typing import Any

from ...refusals import PreparationError
from . import SUMMARIES
from .summaries import quartiles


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
        if len(members) > 1:
            repeats = [item["technicalRepeat"] for item in members]
            if (
                None in repeats
                or len(set(repeats)) != len(repeats)
                or len({item["time"] for item in members}) != 1
                or len({item["sampleId"] for item in members}) != 1
            ):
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
