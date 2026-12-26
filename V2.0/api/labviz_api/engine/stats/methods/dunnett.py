"""Dunnett's comparisons with a control, integrated without random numbers.

The statistics of k groups against one control are a multivariate t whose correlations are
products, rho_ij = l_i * l_j with l_i**2 = n_i / (n_i + n_control). Given the control's deviation
and the pooled SD they are independent, so the probability is a double integral, as in Dunnett
(1964), Biometrics 20:482. SciPy and multcomp draw random points in k dimensions instead. SciPy's
intervals move with the seed, and at 99 % confidence its search may end far from the answer.
"""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from ....cancellation import checkpoint
from ....scientific_imports import scientific_module
from .base import Alternative

if TYPE_CHECKING:
    from scipy import optimize, special, stats
else:
    optimize = scientific_module("scipy.optimize")
    special = scientific_module("scipy.special")
    stats = scientific_module("scipy.stats")

#: Points along the pooled SD (Gauss-Legendre) and the control's deviation (trapezoids). Doubling
#: both moves no critical value or p by more than 2e-6 from 3 to 100,000 degrees of freedom, with 20
#: groups, and with groups a hundred times larger or smaller than the control. A control beside
#: still larger groups needs more, as its deviation then decides alone (``SHARP``).
SD_POINTS, SHIFT_POINTS = 96, 257
#: The control's deviation is integrated to this many of its standard deviations.
SHIFT_REACH = 8.5
#: What is left to a group's own deviation where the points above still suffice.
SHARP = 0.1
#: What is left out at each end of the two distributions.
TAIL = 1e-15


@cache
def _sd_nodes() -> tuple[Any, Any]:
    return np.polynomial.legendre.leggauss(SD_POINTS)


class ControlComparisons:
    """The joint distribution of the statistics of groups of these sizes against one control."""

    def __init__(self, sizes: list[int], control: int, df: int, two_sided: bool) -> None:
        self.shares = [n / (n + control) for n in sizes]
        self.df, self.two_sided = df, two_sided
        low = math.sqrt(stats.chi2.ppf(TAIL, df) / df)
        high = math.sqrt(stats.chi2.isf(TAIL, df) / df)
        at, weight = _sd_nodes()
        half = (high - low) / 2
        self._sd = low + half * (at + 1)
        self._sd_weight = half * weight * 2 * self._sd * df * stats.chi2.pdf(df * self._sd**2, df)
        own = math.sqrt(1 - max(self.shares))
        points = 2 * math.ceil((SHIFT_POINTS - 1) / 2 * max(1.0, SHARP / own)) + 1
        self._shift = np.linspace(-SHIFT_REACH, SHIFT_REACH, points)
        step = 2 * SHIFT_REACH / (points - 1)
        self._shift_weight = step * np.exp(-(self._shift**2) / 2) / math.sqrt(2 * math.pi)

    def beyond(self, statistic: float) -> float:
        """The chance that any of the statistics lies beyond this one: the adjusted p-value."""
        checkpoint()
        reach = statistic * self._sd[:, None]
        # Sums of logarithms of the small parts outside keep the digits of a very small p-value.
        inside = np.zeros((len(self._sd), len(self._shift)))
        for share in self.shares:
            shift, rest = math.sqrt(share) * self._shift[None, :], math.sqrt(1 - share)
            outside = special.ndtr((shift - reach) / rest)
            if self.two_sided:
                outside = outside + special.ndtr((-shift - reach) / rest)
            with np.errstate(divide="ignore"):
                inside += np.log1p(-np.minimum(outside, 1.0))
        chance = float(self._sd_weight @ -np.expm1(inside) @ self._shift_weight)
        return min(max(chance, 0.0), 1.0)

    def critical(self, confidence: float) -> float:
        """What none of the statistics exceeds with this confidence."""
        alpha = 1 - confidence
        tail = alpha / 2 if self.two_sided else alpha
        # Between the quantile of one comparison and Bonferroni's.
        low, high = stats.t.isf(tail, self.df), stats.t.isf(tail / len(self.shares), self.df)
        if len(self.shares) == 1:
            return float(low)
        return float(
            optimize.brentq(lambda c: self.beyond(c) - alpha, low - 1e-6, high + 1e-6, xtol=1e-10)
        )


def dunnett(
    samples: list[list[float]], control: list[float], alternative: Alternative, confidence: float
) -> list[dict[str, float | None]]:
    """For each sample: its mean minus the control's, the interval, the statistic and p."""
    everything = [control, *samples]
    df = sum(map(len, everything)) - len(everything)
    pooled = sum(float(np.var(sample, ddof=1)) * (len(sample) - 1) for sample in everything) / df
    joint = ControlComparisons(
        [len(sample) for sample in samples], len(control), df, alternative == "two-sided"
    )
    critical = joint.critical(confidence)
    centre = float(np.mean(control))
    rows: list[dict[str, float | None]] = []
    for sample in samples:
        difference = float(np.mean(sample)) - centre
        error = math.sqrt(pooled * (1 / len(sample) + 1 / len(control)))
        statistic = difference / error
        side = {"two-sided": abs(statistic), "greater": statistic, "less": -statistic}[alternative]
        rows.append(
            {
                "estimate": difference,
                "lower": None if alternative == "less" else difference - critical * error,
                "upper": None if alternative == "greater" else difference + critical * error,
                "statistic": statistic,
                "p": joint.beyond(side),
            }
        )
    return rows
