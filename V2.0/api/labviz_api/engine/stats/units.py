"""Summaries of observations or declared unit means."""

from collections import defaultdict
from collections.abc import Iterable
from statistics import mean
from typing import Any

from ...refusals import PreparationError
from . import SUMMARIES
from .summaries import convert_error, quartiles


def unit_mean(values: list[float]) -> float:
    """The value of a unit: the mean of its readings, exact to the last digit.

    Most units have a single one, which is its own mean and needs none of the exact sum's time;
    `+ 0` gives the 0.0 that `mean` makes of -0.0.
    """
    return values[0] + 0 if len(values) == 1 else mean(values)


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


def are_means(items: Iterable[dict[str, Any]]) -> bool:
    """Whether the values are means that somebody calculated before, with their errors."""
    return any("errorKind" in item for item in items)


def kind_of_weights(groups: dict[Any, list[dict[str, Any]]]) -> str:
    """The error that weighs the means of all groups in a fit.

    The standard error where n is known for every mean, because means of more values are more
    certain; else the kind the table gives.
    """
    items = [item for members in groups.values() for item in members]
    if not are_means(items):
        raise PreparationError(
            "fit-weights-none", "Only a table that gives the error of each mean has weights."
        )
    if all((item.get("n") or 0) > 1 for item in items):
        return "mean_sem"
    return str(items[0]["errorKind"])


def given_errors(items: list[dict[str, Any]], kind: str) -> list[float]:
    """The errors of the means as this kind, one for each."""
    if any(item["error"] is None for item in items):
        raise PreparationError(
            "fit-weight-error", "Weights need an error above zero for every mean."
        )
    return [
        item["error"]
        if kind == item["errorKind"]
        else convert_error(item["error"], item["errorKind"], kind, item["n"])
        for item in items
    ]


def several_means(count: int) -> PreparationError:
    return PreparationError(
        "given-mean-several",
        f"{count} means stand at the same place; one can be drawn there.",
        count=count,
    )


def given_summary(items: list[dict[str, Any]], choice: str) -> dict[str, Any]:
    """The mean of the table with its own error, or with one calculated from that and its n."""
    method = SUMMARIES[choice]
    if method.quartiles or choice == "median":
        raise PreparationError(
            "given-mean-median", "A median cannot be told from means; choose a mean."
        )
    if len(items) > 1:
        raise several_means(len(items))
    (item,) = items
    center, n = float(item["value"]), item.get("n")
    summary: dict[str, Any] = {"summary": center, "summaryN": n}
    if method.half_width and item["error"] is not None:
        error = item["error"]
        if choice != item["errorKind"]:
            if n is None:
                raise PreparationError(
                    "given-n-missing", "Another error can be calculated only where n is known."
                )
            if n < 2:
                # One value has no spread to calculate one from.
                return summary
            error = convert_error(error, item["errorKind"], choice, n)
        summary |= {"error": error, "interval": [center - error, center + error]}
    return summary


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
        values.append(unit_mean([item["value"] for item in members]))
    return values


def summarize(items: list[dict[str, Any]], choice: str, unit: str) -> dict[str, Any]:
    if choice == "none":
        return {"summary": None, "summaryN": None}
    if are_means(items):
        return given_summary(items, choice)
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
