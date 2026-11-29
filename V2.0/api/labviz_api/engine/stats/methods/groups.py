"""Several groups: one-way and Welch ANOVA, Kruskal-Wallis, and the comparisons that follow them.

SciPy computes the omnibus tests, Tukey-Kramer and Games-Howell (`tukey_hsd`, the latter with
`equal_var=False`) and Dunnett (seeded, as its integration is randomized). Dunn's test and the
adjustments are written here from their formulas; R is the answer key. Comparisons list every pair
in the chart's group order, the first minus the second; Dunnett compares each group with the
control, the group minus the control.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

from ...text import Text
from .adjust import adjust
from .base import Inputs, Method, Outcome


def _omnibus(name: str, statistic: float, df: list[float], p: float) -> Outcome:
    return {
        "statistic": {"name": name, "value": float(statistic)},
        "df": [float(value) for value in df],
        "p": float(p),
        "exact": None,
        "estimate": None,
        "comparisons": None,
    }


def _welch_df(samples: tuple[list[float], ...]) -> float:
    """The denominator degrees of freedom of Welch's ANOVA (as R's `oneway.test`)."""
    k = len(samples)
    weights = [len(s) / float(np.var(s, ddof=1)) for s in samples]
    total = sum(weights)
    spread = sum((1 - w / total) ** 2 / (len(s) - 1) for w, s in zip(weights, samples, strict=True))
    return (k**2 - 1) / (3 * spread)


def _pairs(labels: tuple[str | None, ...]) -> list[tuple[int, int]]:
    return list(combinations(range(len(labels)), 2))


def _tukey(inputs: Inputs, equal_var: bool) -> list[dict[str, Any]]:
    result = stats.tukey_hsd(*inputs.samples, equal_var=equal_var)
    interval = result.confidence_interval(confidence_level=inputs.confidence)
    return [
        {
            "groups": [inputs.labels[i], inputs.labels[j]],
            "estimate": float(result.statistic[i, j]),
            "lower": float(interval.low[i, j]),
            "upper": float(interval.high[i, j]),
            "statistic": None,
            "p": float(result.pvalue[i, j]),
            "pUnadjusted": None,
        }
        for i, j in _pairs(inputs.labels)
    ]


def _dunnett(inputs: Inputs) -> list[dict[str, Any]]:
    control = inputs.labels.index(inputs.control) if inputs.control in inputs.labels else 0
    others = [i for i in range(len(inputs.samples)) if i != control]
    result = stats.dunnett(
        *(inputs.samples[i] for i in others),
        control=inputs.samples[control],
        alternative=inputs.alternative,
        rng=np.random.default_rng(inputs.seed),
    )
    interval = result.confidence_interval(confidence_level=inputs.confidence)
    centre = float(np.mean(inputs.samples[control]))
    return [
        {
            "groups": [inputs.labels[i], inputs.labels[control]],
            "estimate": float(np.mean(inputs.samples[i])) - centre,
            "lower": _finite(interval.low[k]),
            "upper": _finite(interval.high[k]),
            "statistic": float(result.statistic[k]),
            "p": float(result.pvalue[k]),
            "pUnadjusted": None,
        }
        for k, i in enumerate(others)
    ]


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _dunn(inputs: Inputs) -> list[dict[str, Any]]:
    """Dunn's z for each pair of mean ranks, with the tie correction, then adjusted."""
    values = np.concatenate([np.asarray(s, float) for s in inputs.samples])
    ranks = stats.rankdata(values)
    total = values.size
    _, ties = np.unique(ranks, return_counts=True)
    variance = total * (total + 1) / 12 - float(np.sum(ties.astype(float) ** 3 - ties)) / (
        12 * (total - 1)
    )
    means, start = [], 0
    for sample in inputs.samples:
        means.append(float(ranks[start : start + len(sample)].mean()))
        start += len(sample)
    rows, raw = [], []
    for i, j in _pairs(inputs.labels):
        z = (means[i] - means[j]) / math.sqrt(
            variance * (1 / len(inputs.samples[i]) + 1 / len(inputs.samples[j]))
        )
        p = 2 * float(stats.norm.sf(abs(z)))
        raw.append(p)
        rows.append(
            {
                "groups": [inputs.labels[i], inputs.labels[j]],
                "estimate": None,
                "lower": None,
                "upper": None,
                "statistic": z,
                "pUnadjusted": p,
            }
        )
    for row, p in zip(rows, adjust(raw, inputs.adjustment), strict=True):
        row["p"] = p
    return rows


def _follow(inputs: Inputs, outcome: Outcome) -> Outcome:
    comparisons = {
        "tukey": lambda: _tukey(inputs, True),
        "games_howell": lambda: _tukey(inputs, False),
        "dunnett": lambda: _dunnett(inputs),
        "dunn": lambda: _dunn(inputs),
    }.get(inputs.comparisons)
    if comparisons is not None:
        outcome["comparisons"] = {
            "method": inputs.comparisons,
            "adjustment": inputs.adjustment if inputs.comparisons == "dunn" else None,
            "rows": comparisons(),
        }
    return outcome


def one_way_anova(inputs: Inputs) -> Outcome:
    result = stats.f_oneway(*inputs.samples)
    total = sum(len(s) for s in inputs.samples)
    k = len(inputs.samples)
    return _follow(inputs, _omnibus("F", result.statistic, [k - 1, total - k], result.pvalue))


def welch_anova(inputs: Inputs) -> Outcome:
    result = stats.f_oneway(*inputs.samples, equal_var=False)
    df = [len(inputs.samples) - 1, _welch_df(inputs.samples)]
    return _follow(inputs, _omnibus("F", result.statistic, df, result.pvalue))


def kruskal_wallis(inputs: Inputs) -> Outcome:
    result = stats.kruskal(*inputs.samples)
    return _follow(
        inputs, _omnibus("H", result.statistic, [len(inputs.samples) - 1], result.pvalue)
    )


GROUPS = (
    Method(
        "one_way_anova",
        "groups",
        Text("One-way ANOVA", "单因素方差分析"),
        "1",
        one_way_anova,
        2,
        ("none", "tukey", "dunnett"),
    ),
    Method(
        "welch_anova",
        "groups",
        Text("Welch's ANOVA", "Welch 方差分析"),
        "1",
        welch_anova,
        2,
        ("none", "games_howell"),
    ),
    Method(
        "kruskal_wallis",
        "groups",
        Text("Kruskal-Wallis test", "Kruskal-Wallis 检验"),
        "1",
        kruskal_wallis,
        1,
        ("none", "dunn"),
    ),
)
