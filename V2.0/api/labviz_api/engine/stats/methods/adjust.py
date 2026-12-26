"""Adjusting several p-values for multiplicity, as R's `p.adjust` does (Šidák written out), and the
t comparisons that are adjusted together after two factors or repeated measures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np

from ....scientific_imports import scientific_module
from .base import Adjustment, Comparisons, Inputs, Level

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")


def adjust(p: list[float], method: Adjustment) -> list[float]:
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    if method == "bonferroni":
        return [min(1.0, value * m) for value in p]
    if method == "sidak":
        return [min(1.0, 1 - (1 - value) ** m) for value in p]
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adjusted[i] = min(1.0, running)
        return adjusted
    # Benjamini-Hochberg: from the largest p down, the smallest m/rank·p so far.
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, m / (rank + 1) * p[i])
        adjusted[i] = running
    return adjusted


def level_pairs(count: int, comparisons: Comparisons) -> list[tuple[int, int]]:
    """The levels compared inside a group, the first of a pair minus the second."""
    if comparisons == "levels_first":
        return [(level, 0) for level in range(1, count)]
    return list(combinations(range(count), 2))


def t_comparisons(
    pairs: Sequence[tuple[Level, Level, Level, float, float]],
    df: float | Sequence[float],
    inputs: Inputs,
) -> dict[str, Any]:
    """Two-sided t comparisons `(at, first, second, difference, standard error)` on `df`, one for
    all or one for each.

    The p-values are adjusted together. Holm and BH adjust p-values only, so the intervals then
    take Bonferroni's level, as emmeans gives them; Šidák's intervals take Šidák's.
    """
    m = len(pairs)
    alpha = 1 - inputs.confidence
    each = 1 - inputs.confidence ** (1 / m) if inputs.adjustment == "sidak" else alpha / m
    degrees = [float(df)] * m if isinstance(df, (int, float)) else list(df)
    statistics = [difference / error for *_, difference, error in pairs]
    if not all(map(math.isfinite, statistics)):
        raise ZeroDivisionError("A comparison has no spread.")
    raw = (2 * stats.t.sf(np.abs(statistics), degrees)).tolist()
    criticals = stats.t.isf(each / 2, degrees).tolist()
    rows = []
    for (at, first, second, difference, error), own, statistic, critical, p in zip(
        pairs, degrees, statistics, criticals, raw, strict=True
    ):
        rows.append(
            {
                "at": at,
                "groups": [first, second],
                "estimate": difference,
                "lower": difference - critical * error,
                "upper": difference + critical * error,
                "statistic": statistic,
                "df": own,
                "pUnadjusted": p,
            }
        )
    for row, p in zip(rows, adjust(raw, inputs.adjustment), strict=True):
        row["p"] = p
    return {
        "method": inputs.comparisons,
        "adjustment": inputs.adjustment,
        "intervalAdjustment": "sidak" if inputs.adjustment == "sidak" else "bonferroni",
        "rows": rows,
    }
