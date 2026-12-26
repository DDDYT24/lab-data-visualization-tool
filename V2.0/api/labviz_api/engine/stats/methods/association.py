"""Association of two measurements of the same units: Pearson and Spearman, x against y.

Pearson's r is tested by t on n - 2 df, with the Fisher-z interval (from 4 pairs), as `cor.test`.
Spearman's rho is tested exactly up to 9 pairs without ties, counting every permutation (AS 89, as
`cor.test`); otherwise by the t approximation (`cor.test(exact = FALSE)`). From 10 pairs R's default
is AS 89's Edgeworth series, which reaches 0 in the tails (R18: p = 0 at rho 0.93 with 12 pairs),
so LabViz does not follow it there.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import permutations
from typing import TYPE_CHECKING

import numpy as np

from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...precision import canonical
from ...text import Text
from .base import Inputs, Method, Outcome, outcome, require_residual_variance

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")

EXACT_UP_TO = 9


def _tail(t: float, df: int, alternative: str) -> float:
    if alternative == "less":
        return float(stats.t.cdf(t, df))
    if alternative == "greater":
        return float(stats.t.sf(t, df))
    return 2 * float(min(stats.t.cdf(t, df), stats.t.sf(t, df)))


def pearson(inputs: Inputs) -> Outcome:
    x, y = np.asarray(inputs.x, float), np.asarray(inputs.y, float)
    for values in (x, y):
        centred = values - values.mean()
        require_residual_variance(float(centred @ centred), values)
    n = x.size
    r = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(r):
        raise ValueError("A measurement does not vary.")
    # Rounding can put an exact line a hair from (or past) ±1.
    if 1 - abs(r) < 1e-12:
        raise PreparationError(
            "stats-perfect-correlation",
            "The values lie exactly on a line; r is ±1 and needs no test.",
        )
    df = n - 2
    t = math.sqrt(df) * r / math.sqrt(1 - r**2)
    lower = upper = None
    if n > 3:
        z, sigma = math.atanh(r), 1 / math.sqrt(n - 3)
        if inputs.alternative == "two-sided":
            half = sigma * float(stats.norm.ppf((1 + inputs.confidence) / 2))
            lower, upper = math.tanh(z - half), math.tanh(z + half)
        elif inputs.alternative == "greater":
            lower, upper = math.tanh(z - sigma * float(stats.norm.ppf(inputs.confidence))), 1.0
        else:
            lower, upper = -1.0, math.tanh(z + sigma * float(stats.norm.ppf(inputs.confidence)))
    # SciPy's tail probability can differ by a last bit, which changes the stored result hash.
    return outcome(
        statistic=("t", t),
        p=canonical(_tail(t, df, inputs.alternative)),
        estimate=("r", r),
        interval=(lower, upper),
        level=inputs.confidence,
        df=df,
    )


@lru_cache(maxsize=EXACT_UP_TO)
def _counts(n: int) -> np.ndarray:
    """How many permutations of n ranks give each sum of squared rank differences."""
    ranks = np.fromiter(
        (rank for order in permutations(range(n)) for rank in order), dtype=np.int64
    ).reshape(-1, n)
    return np.bincount(((ranks - np.arange(n)) ** 2).sum(axis=1))


def _at_least(n: int, s: float) -> float:
    """Pr[S >= s] over the n! equally likely permutations."""
    counts = _counts(n)
    start = max(0, math.ceil(s))
    return float(counts[start:].sum()) / float(counts.sum())


def spearman(inputs: Inputs) -> Outcome:
    x, y = np.asarray(inputs.x, float), np.asarray(inputs.y, float)
    n = x.size
    rho = float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])
    if not math.isfinite(rho):
        raise ValueError("A measurement does not vary.")
    s = (n**3 - n) * (1 - rho) / 6
    ties = min(np.unique(x).size, np.unique(y).size) < n
    exact = n <= EXACT_UP_TO and not ties
    if exact:
        q = round(s)
        # S is even; Pr[S <= q] is 1 - Pr[S >= q + 2].
        below, above = 1 - _at_least(n, q + 2), _at_least(n, q)
        if inputs.alternative == "greater":
            p = below
        elif inputs.alternative == "less":
            p = above
        else:
            p = min(2 * (above if s > (n**3 - n) / 6 else below), 1.0)
    else:
        # A perfect rank order has an infinite t, and p = 0 or 1 as R gives it.
        t = (
            math.copysign(math.inf, rho)
            if abs(rho) == 1
            else rho / math.sqrt((1 - rho**2) / (n - 2))
        )
        p = _tail(t, n - 2, inputs.alternative)
    return outcome(
        statistic=("S", s),
        p=p,
        estimate=("rho", rho),
        interval=(None, None),
        level=inputs.confidence,
        exact=exact,
    )


ASSOCIATION = (
    Method(
        "pearson",
        "association",
        Text("Pearson correlation", "Pearson 相关"),
        "2",
        pearson,
        3,
        assumes=Text(
            "Independent pairs; x and y roughly bivariate normal and linearly related.",
            "各对相互独立；x 与 y 近似二元正态，呈线性关系。",
        ),
        reference="cor.test(x, y)",
    ),
    Method(
        "spearman",
        "association",
        Text("Spearman correlation", "Spearman 秩相关"),
        "1",
        spearman,
        3,
        assumes=Text(
            "Independent pairs; x and y monotonically related.", "各对相互独立；x 与 y 呈单调关系。"
        ),
        reference='cor.test(x, y, method = "spearman")',
        note=Text(
            "Exact up to 9 pairs without ties, otherwise the t approximation: from 10 pairs R's "
            "default series can report p = 0, so LabViz does not follow it. Prism 11 is exact up "
            "to 17 pairs, ties included, so its p differs for 10 to 17 pairs or with ties.",
            "不超过 9 对且无结时用精确分布，否则用 t 近似："
            "10 对起 R 默认的级数可能给出 p = 0，LabViz 不采用。"
            "Prism 11 在 17 对以内（含有结时）都用精确分布，因此 10 至 17 对或有结时 p 值会不同。",
        ),
    ),
)
