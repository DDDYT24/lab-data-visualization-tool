"""Signed trapezoidal area on each experimental unit's observed time window."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Literal, TypedDict

from ...refusals import PreparationError
from ..layers.base import Groups, Result
from .units import summary_values

Baseline = Literal["zero", "first", "value"]


class UnitArea(TypedDict):
    group: str | None
    experimentalUnit: str
    x: list[float]
    baseline: float
    area: float
    inputObservationIds: list[str]


class InternalTimeGap(TypedDict):
    group: str | None
    experimentalUnit: str
    missingCount: int


def unit_areas(groups: Groups, baseline: Baseline, value: float | None) -> list[UnitArea]:
    areas: list[UnitArea] = []
    for group, observations in groups.items():
        series: dict[str, dict[float, list[Result]]] = defaultdict(lambda: defaultdict(list))
        for item in observations:
            unit = item["experimentalUnit"]
            if unit is None:
                raise PreparationError(
                    "chart-unknown-summary-unit", "Declare all selected summary-unit identities."
                )
            series[unit][item["xValue"]].append(item)
        for unit, readings in sorted(series.items()):
            x = sorted(readings)
            if len(x) < 2:
                raise PreparationError("auc-too-few-times", "Each unit needs two distinct times.")
            y = [summary_values(readings[t], "experimental_unit")[0] for t in x]
            level = y[0] if baseline == "first" else value if value is not None else 0.0
            area = math.fsum(
                ((a - level) / 2 + (b - level) / 2) * (right - left)
                for a, b, left, right in zip(y, y[1:], x, x[1:], strict=False)
            )
            areas.append(
                UnitArea(
                    group=group,
                    experimentalUnit=unit,
                    x=x,
                    baseline=level,
                    area=area,
                    inputObservationIds=sorted(
                        item["id"] for points in readings.values() for item in points
                    ),
                )
            )
    return areas


def missing_internal_times(areas: list[UnitArea]) -> list[InternalTimeGap]:
    """Count gaps against the peer time grid. Each area already stores its observed times."""
    times = sorted({time for row in areas for time in row["x"]})
    gaps: list[InternalTimeGap] = []
    for row in areas:
        x = row["x"]
        start, end = bisect_right(times, x[0]), bisect_left(times, x[-1])
        missing = end - start - (len(x) - 2)
        if missing:
            gaps.append(
                InternalTimeGap(
                    group=row["group"],
                    experimentalUnit=row["experimentalUnit"],
                    missingCount=missing,
                )
            )
    return gaps


def comparable_areas(
    areas: list[UnitArea], labels: list[str | None]
) -> tuple[dict[str | None, list[float]], list[InternalTimeGap]]:
    selected = [row for row in areas if row["group"] in labels]
    windows = {(row["x"][0], row["x"][-1]) for row in selected}
    if len(windows) != 1:
        raise PreparationError(
            "auc-window-mismatch", "Compare areas measured over the same first and last times."
        )
    values: dict[str | None, list[float]] = defaultdict(list)
    for row in selected:
        values[row["group"]].append(row["area"])
    return dict(values), missing_internal_times(selected)
