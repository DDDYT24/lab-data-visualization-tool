"""The assumption checks shown beside a test, never used to choose one.

Shapiro-Wilk on each sample a test reads (SciPy and R both port Royston's algorithm; R takes 3 to
5000 values), and Brown-Forsythe across independent samples (Levene's test about the medians, as
`car::leveneTest(center = median)`). A check that cannot be computed is left out (None).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ....scientific_imports import scientific_module

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")


def normality(values: list[float]) -> dict[str, float] | None:
    if not 3 <= len(values) <= 5000 or np.ptp(values) == 0:
        return None
    result = stats.shapiro(values)
    return {"statistic": float(result.statistic), "p": float(result.pvalue)}


def equal_spread(samples: list[list[float]]) -> dict[str, Any] | None:
    if len(samples) < 2 or any(len(sample) < 2 for sample in samples):
        return None
    result = stats.levene(*samples, center="median")
    if not (math.isfinite(result.statistic) and math.isfinite(result.pvalue)):
        return None
    total = sum(len(sample) for sample in samples)
    return {
        "statistic": float(result.statistic),
        "df": [float(len(samples) - 1), float(total - len(samples))],
        "p": float(result.pvalue),
    }


def checks(
    samples: list[list[float]], names: list[dict[str, Any]], independent: bool
) -> dict[str, Any]:
    """Normality of each sample (named by `names`), and equal spread when they are independent."""
    return {
        "normality": [
            {**name, "n": len(sample), "shapiroWilk": normality(sample)}
            for name, sample in zip(names, samples, strict=True)
        ],
        "brownForsythe": equal_spread(samples) if independent else None,
    }
