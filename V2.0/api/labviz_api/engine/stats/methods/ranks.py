"""Wilcoxon rank tests, computed as R 4.6's `wilcox.test` computes them (its defaults).

Below 50 per sample the distribution is exact, ties and zeros included: R 4.6 conditions on the
tie pattern (`stats:::.dwilcox`, `.dsignrank`), and so does this module, by counting every draw
of the (doubled) mid-ranks. From 50 on, the normal approximation with the tie-corrected variance
and the continuity correction. Intervals and estimates are the Hodges-Lehmann ones: found over the
sorted differences when exact, and by Brent's method to R's root tolerance when approximate.
R is the answer key here; no R code is copied (it is read as the specification).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from statistics import median
from typing import TYPE_CHECKING, Literal

import numpy as np

from ....scientific_imports import scientific_module

if TYPE_CHECKING:
    from scipy import optimize, stats
else:
    optimize = scientific_module("scipy.optimize")
    stats = scientific_module("scipy.stats")

Alternative = Literal["two-sided", "less", "greater"]

#: R's `exact = NULL` default: exact below this many values per sample.
EXACT_BELOW = 50
#: R's tolerance on probabilities when it places an exact interval bound.
TOLER = 10 * float(np.finfo(float).eps)
#: R's `tol.root`: approximate intervals and estimates are roots found to this tolerance.
ROOT_TOL = 1e-4
#: The fuzz R adds when it sums an exact density up to a statistic value.
FUZZ = 1e-8


@dataclass(frozen=True)
class RankTest:
    statistic: float
    p: float
    exact: bool
    estimate: float
    #: Interval bounds; None where the bound is unbounded (one-sided, or not achievable).
    lower: float | None
    upper: float | None
    #: The confidence the interval reaches (exact intervals step; 1 when unbounded on both sides).
    achieved: float


@lru_cache(maxsize=256)
def _choose(scores: tuple[int, ...], m: int) -> np.ndarray:
    """P(the m scores drawn sum to s), indexed by s; every draw of m of the scores alike."""
    total = sum(scores)
    counts = np.zeros((m + 1, total + 1))
    counts[0, 0] = 1.0
    for i, score in enumerate(scores):
        top = min(i + 1, m)
        # NumPy reads the right-hand side before writing an overlapping left-hand side.
        counts[1 : top + 1, score:] += counts[:top, : total + 1 - score]
    row: np.ndarray = counts[m] / counts[m].sum()
    return row


@lru_cache(maxsize=256)
def _signs(scores: tuple[int, ...]) -> np.ndarray:
    """P(the scores given a plus sign sum to s), indexed by s; each sign equally likely."""
    density = np.zeros(sum(scores) + 1)
    density[0] = 1.0
    for score in scores:
        shifted = np.zeros_like(density)
        shifted[score:] = density[: density.size - score]
        density = (density + shifted) / 2
    return density


def _doubled(ranks: np.ndarray) -> tuple[int, tuple[int, ...]]:
    """Mid-ranks are halves: doubled, every score is a whole number."""
    factor = 1 if np.all(ranks == np.floor(ranks)) else 2
    return factor, tuple(sorted(int(round(factor * rank)) for rank in ranks))


@dataclass(frozen=True)
class _Exact:
    support: np.ndarray
    density: np.ndarray

    def lower(self, q: float) -> float:
        return min(float(self.density[self.support < q + FUZZ].sum()), 1.0)

    def upper(self, q: float) -> float:
        below = float(self.density[self.support < q + FUZZ].sum())
        if abs(below - 1) < 0.015625:
            return float(self.density[self.support >= q + FUZZ].sum())
        return 1 - below

    def quantile(self, p: float) -> int:
        """The smallest whole statistic whose lower tail reaches p (R's qwilcox, qsignrank)."""
        whole = self.support == np.floor(self.support)
        tail = np.cumsum(self.density * whole)
        return int(self.support[np.argmax(tail >= p - TOLER)])


def _rank_sum_exact(ranks: np.ndarray, m: int) -> _Exact:
    factor, scores = _doubled(ranks)
    density = _choose(scores, m)
    return _Exact(np.arange(density.size) / factor - m * (m + 1) / 2, density)


def _signed_rank_exact(ranks: np.ndarray) -> _Exact:
    factor, scores = _doubled(ranks)
    density = _signs(scores)
    return _Exact(np.arange(density.size) / factor, density)


def _correction(z: float, alternative: Alternative) -> float:
    if alternative == "two-sided":
        return math.copysign(0.5, z) if z != 0 else 0.0
    return 0.5 if alternative == "greater" else -0.5


def _normal_p(z: float, alternative: Alternative) -> float:
    if alternative == "less":
        return float(stats.norm.cdf(z))
    if alternative == "greater":
        return float(stats.norm.sf(z))
    lower = float(stats.norm.cdf(z))
    return 2 * min(lower, 1 - lower)


def _tie_term(ranks: np.ndarray) -> float:
    _, counts = np.unique(ranks, return_counts=True)
    return float(np.sum(counts.astype(float) ** 3 - counts))


def _root(
    function: Callable[[float], float], low: float, high: float, f_low: float, f_high: float
) -> float:
    """R's `uniroot` with given end values: an end that is a root is returned as it is."""
    if f_low == 0:
        return low
    if f_high == 0:
        return high
    return float(optimize.brentq(function, low, high, xtol=ROOT_TOL))


def _bounds(lower: float, upper: float) -> tuple[float | None, float | None]:
    return (None if math.isinf(lower) else lower, None if math.isinf(upper) else upper)


def rank_sum(
    x: list[float], y: list[float], alternative: Alternative = "two-sided", confidence: float = 0.95
) -> RankTest:
    """Mann-Whitney U (Wilcoxon rank sum) of x against y; the shift is x minus y."""
    xs, ys = np.asarray(x, float), np.asarray(y, float)
    m, n = xs.size, ys.size
    ranks = stats.rankdata(np.concatenate([xs, ys]))
    statistic = float(ranks[:m].sum() - m * (m + 1) / 2)
    alpha = 1 - confidence
    if m < EXACT_BELOW and n < EXACT_BELOW:
        ties = np.unique(ranks).size != ranks.size
        exact = _rank_sum_exact(ranks, m)
        if alternative == "two-sided":
            p = min(2 * exact.lower(statistic), 2 * exact.upper(statistic - 0.25), 1.0)
        elif alternative == "greater":
            p = exact.upper(statistic - 0.25)
        else:
            p = exact.lower(statistic)
        diffs = np.sort(np.subtract.outer(xs, ys).ravel())
        if not ties:
            lower, upper, achieved = _exact_bounds(exact, diffs, m * n, alpha, alternative)
        else:

            def tail(mu: float, low: bool = True) -> float:
                shifted = stats.rankdata(np.concatenate([xs - mu, ys]))
                w = float(shifted[:m].sum() - m * (m + 1) / 2)
                dist = _rank_sum_exact(shifted, m)
                return dist.lower(w) if low else dist.upper(w - 0.25)

            lower, upper, achieved = _searched_bounds(tail, diffs, alpha, alternative)
        estimate = float(median(diffs.tolist()))
        return RankTest(statistic, p, True, estimate, *_bounds(lower, upper), achieved)

    ties_term = _tie_term(ranks)
    sigma = math.sqrt((m * n / 12) * ((m + n + 1) - ties_term / ((m + n) * (m + n - 1))))
    z = statistic - m * n / 2
    p = _normal_p((z - _correction(z, alternative)) / sigma, alternative)

    def standardized(d: float, correct: bool) -> float:
        shifted = stats.rankdata(np.concatenate([xs - d, ys]))
        dz = float(shifted[:m].sum() - m * (m + 1) / 2 - m * n / 2)
        spread = math.sqrt(
            (m * n / 12) * ((m + n + 1) - _tie_term(shifted) / ((m + n) * (m + n - 1)))
        )
        return (dz - (_correction(dz, alternative) if correct else 0.0)) / spread

    low_end, high_end = float(xs.min() - ys.max()), float(xs.max() - ys.min())
    w_low, w_high = standardized(low_end, True), standardized(high_end, True)

    def root(zq: float) -> float:
        if w_low - zq <= 0:
            return low_end
        if w_high - zq >= 0:
            return high_end
        return _root(
            lambda d: standardized(d, True) - zq, low_end, high_end, w_low - zq, w_high - zq
        )

    if alternative == "two-sided":
        lower, upper = (
            root(float(stats.norm.isf(alpha / 2))),
            root(float(stats.norm.ppf(alpha / 2))),
        )
    elif alternative == "greater":
        lower, upper = root(float(stats.norm.isf(alpha))), math.inf
    else:
        lower, upper = -math.inf, root(float(stats.norm.ppf(alpha)))

    def plain(d: float) -> float:
        return standardized(d, False)

    estimate = _root(plain, low_end, high_end, plain(low_end), plain(high_end))
    return RankTest(statistic, p, False, estimate, *_bounds(lower, upper), confidence)


def signed_rank(
    x: list[float],
    mu: float = 0.0,
    alternative: Alternative = "two-sided",
    confidence: float = 0.95,
) -> RankTest:
    """Wilcoxon signed rank of x against mu (of the paired differences, for a paired test)."""
    xs = np.asarray(x, float)
    n = xs.size
    alpha = 1 - confidence
    if n < EXACT_BELOW:
        centred = xs - mu
        zero = centred == 0
        ranks = stats.rankdata(np.abs(centred))
        statistic = float(ranks[centred > 0].sum())
        plain = np.unique(ranks).size == ranks.size and not zero.any()
        exact = _signed_rank_exact(ranks if plain else ranks[~zero])
        if alternative == "two-sided":
            middle = n * (n + 1) / 4 if plain else float(ranks[~zero].sum()) / 2
            one = exact.upper(statistic - 0.25) if statistic > middle else exact.lower(statistic)
            p = min(2 * one, 1.0)
        elif alternative == "greater":
            p = exact.upper(statistic - 0.25)
        else:
            p = exact.lower(statistic)
        walsh = np.add.outer(xs, xs)
        diffs = np.sort(walsh[np.triu_indices(n)]) / 2
        if plain:
            lower, upper, achieved = _exact_bounds(
                exact, diffs, n * (n + 1) // 2, alpha, alternative
            )
        else:

            def tail(m: float, low: bool = True) -> float:
                # R ranks every difference here, zeros included (unlike its statistic above).
                shifted = xs - m
                scored = stats.rankdata(np.abs(shifted))
                v = float(scored[shifted > 0].sum())
                dist = _signed_rank_exact(scored)
                return dist.lower(v) if low else dist.upper(v - 0.25)

            lower, upper, achieved = _searched_bounds(tail, diffs, alpha, alternative)
        estimate = float(median(diffs.tolist()))
        return RankTest(statistic, p, True, estimate, *_bounds(lower, upper), achieved)

    kept = xs[xs != mu] - mu
    count = kept.size
    ranks = stats.rankdata(np.abs(kept))
    statistic = float(ranks[kept > 0].sum())
    sigma = math.sqrt(count * (count + 1) * (2 * count + 1) / 24 - _tie_term(ranks) / 48)
    z = statistic - count * (count + 1) / 4
    p = _normal_p((z - _correction(z, alternative)) / sigma, alternative)

    def standardized(d: float, correct: bool) -> float:
        shifted = xs - d
        shifted = shifted[shifted != 0]
        size = shifted.size
        scored = stats.rankdata(np.abs(shifted))
        zd = float(scored[shifted > 0].sum() - size * (size + 1) / 4)
        spread = math.sqrt(size * (size + 1) * (2 * size + 1) / 24 - _tie_term(scored) / 48)
        return (zd - (_correction(zd, alternative) if correct else 0.0)) / spread

    low_end, high_end = float(xs.min()), float(xs.max())
    w_low, w_high = standardized(low_end, True), standardized(high_end, True)
    # R widens the interval until both ends bracket it, and reports the level it reached.
    reached = alpha
    if alternative == "two-sided":
        while w_low - stats.norm.isf(reached / 2) < 0 or w_high - stats.norm.ppf(reached / 2) > 0:
            reached *= 2
    elif alternative == "greater":
        while w_low - stats.norm.isf(reached) < 0:
            reached *= 2
    else:
        while w_high - stats.norm.ppf(reached / 2) > 0:
            reached *= 2
    achieved = 1 - min(1.0, reached) if (reached >= 1 or alpha < reached * 0.75) else confidence

    def root(zq: float) -> float:
        return _root(
            lambda d: standardized(d, True) - zq, low_end, high_end, w_low - zq, w_high - zq
        )

    middle = float(median(xs.tolist()))
    if alternative == "two-sided":
        lower, upper = (
            (root(float(stats.norm.isf(reached / 2))), root(float(stats.norm.ppf(reached / 2))))
            if reached < 1
            else (middle, middle)
        )
    elif alternative == "greater":
        lower, upper = (root(float(stats.norm.isf(reached))) if reached < 1 else middle), math.inf
    else:
        lower, upper = -math.inf, (root(float(stats.norm.ppf(reached))) if reached < 1 else middle)

    def uncorrected(d: float) -> float:
        return standardized(d, False)

    estimate = _root(uncorrected, low_end, high_end, uncorrected(low_end), uncorrected(high_end))
    return RankTest(statistic, p, False, estimate, *_bounds(lower, upper), achieved)


def _exact_bounds(
    exact: _Exact, diffs: np.ndarray, top: int, alpha: float, alternative: Alternative
) -> tuple[float, float, float]:
    """Bounds from the order statistics of the differences, without ties (R's qwilcox route)."""
    level = alpha / 2 if alternative == "two-sided" else alpha
    qu = exact.quantile(level)
    if exact.lower(qu) <= level + TOLER:
        qu += 1
    if qu == 0:
        return -math.inf, math.inf, 1.0
    reached = exact.lower(qu - 1)
    if alternative == "two-sided":
        return float(diffs[qu - 1]), float(diffs[top - qu]), 1 - 2 * reached
    if alternative == "greater":
        return float(diffs[qu - 1]), math.inf, 1 - reached
    return -math.inf, float(diffs[top - qu]), 1 - reached


def _searched_bounds(
    tail: Callable[..., float], diffs: np.ndarray, alpha: float, alternative: Alternative
) -> tuple[float, float, float]:
    """Bounds by walking the sorted differences with the exact tie-conditional tails."""
    count = diffs.size

    def lower(level: float) -> tuple[float, float]:
        level += TOLER
        reached = 0.0
        if tail(diffs[0] - 1, False) > level:
            return -math.inf, reached
        for k in range(count - 1):
            p = tail((diffs[k] + diffs[k + 1]) / 2, False)
            if p > level:
                return float(diffs[k]), reached
            reached = p
        return float(diffs[-1]), reached

    def upper(level: float) -> tuple[float, float]:
        level += TOLER
        reached = 0.0
        if tail(diffs[-1] + 1) > level:
            return math.inf, reached
        for k in range(count - 2, -1, -1):
            p = tail((diffs[k] + diffs[k + 1]) / 2)
            if p > level:
                return float(diffs[k + 1]), reached
            reached = p
        return float(diffs[0]), reached

    if alternative == "two-sided":
        (low, a), (high, b) = lower(alpha / 2), upper(alpha / 2)
        return low, high, 1 - (a + b)
    if alternative == "greater":
        low, a = lower(alpha)
        return low, math.inf, 1 - a
    high, b = upper(alpha)
    return -math.inf, high, 1 - b
