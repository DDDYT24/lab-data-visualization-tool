"""Adjusting several p-values for multiplicity, as R's `p.adjust` does (Šidák written out)."""

from __future__ import annotations

from .base import Adjustment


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
