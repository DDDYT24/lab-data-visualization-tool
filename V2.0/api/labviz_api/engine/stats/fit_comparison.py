"""Nested-model comparison for a shared versus separate dose-response midpoint."""

from __future__ import annotations

import math
from typing import Any

from scipy.stats import f

from ...refusals import PreparationError
from ..fit.nonlinear import Fit, gaussian_aic, shared_ec50_rss
from .methods.base import outcome


def compare_ec50(
    curves: list[tuple[list[float], list[float], Fit]], confidence: float
) -> dict[str, Any]:
    restricted = shared_ec50_rss(curves)
    first, second = (fit for _, _, fit in curves)
    rss = first.rss + second.rss
    n, df = first.n + second.n, first.df + second.df
    # Both models use all of the same y observations and one common residual variance.
    if rss <= 0 or not math.isfinite(restricted) or restricted < rss * (1 - 1e-8):
        raise PreparationError(
            "fit-comparison-undefined", "The nested fit comparison is undefined."
        )
    restricted = max(restricted, rss)
    statistic = (restricted - rss) / (rss / df)
    first_ec50, second_ec50 = first.parameter("EC50"), second.parameter("EC50")
    numbers = outcome(
        statistic=("F", statistic),
        p=float(f.sf(statistic, 1, df)),
        estimate=("ec50_difference", first_ec50 - second_ec50),
        interval=(None, None),
        level=confidence,
    )
    return {
        **numbers,
        "df": [1, df],
        "models": {
            "sharedEC50": {
                "rss": restricted,
                "aic": gaussian_aic(restricted, n, 7),
                "parameters": 7,
            },
            "separateEC50": {"rss": rss, "aic": gaussian_aic(rss, n, 8), "parameters": 8},
        },
    }
