"""Several groups: one-way and Welch ANOVA, Kruskal-Wallis, and the comparisons that follow them.

SciPy computes the omnibus tests, the studentized range of Tukey-Kramer and Games-Howell, and
Dunnett (seeded, as its integration is randomized). Dunn's test and the adjustments are written
here from their formulas; R is the answer key. Comparisons list every pair
in the chart's group order, the first minus the second; Dunnett compares each group with the
control, the group minus the control.
"""

from __future__ import annotations

import math
from functools import cache
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np

from ....cancellation import checkpoint
from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...text import Text
from .adjust import adjust
from .base import Inputs, Method, Outcome, effectively_constant, require_residual_variance

if TYPE_CHECKING:
    from scipy import optimize, special, stats
else:
    optimize = scientific_module("scipy.optimize")
    special = scientific_module("scipy.special")
    stats = scientific_module("scipy.stats")


def _omnibus(name: str, statistic: float, df: list[float], p: float) -> Outcome:
    return {
        "statistic": {"name": name, "value": float(statistic)},
        "df": [float(value) for value in df],
        "p": float(p),
        "exact": None,
        "estimate": None,
        "comparisons": None,
    }


def _welch_df(inputs: Inputs) -> float:
    """The denominator degrees of freedom of Welch's ANOVA (as R's `oneway.test`)."""
    samples = inputs.samples
    k = len(samples)
    variances = [float(np.var(s, ddof=1)) for s in samples]
    constant = [
        (inputs.labels[i] or "—") if inputs.labels else str(i + 1)
        for i, (sample, spread) in enumerate(zip(samples, variances, strict=True))
        if effectively_constant(math.sqrt(spread / len(sample)), abs(float(np.mean(sample))))
    ]
    if constant:
        groups = ", ".join(constant)
        raise PreparationError(
            "stats-welch-zero-variance",
            f"Welch ANOVA found zero variance in {groups}. Choose a test that accepts "
            "constant groups or use a different normalisation.",
            groups=groups,
        )
    weights = [len(s) / spread for s, spread in zip(samples, variances, strict=True)]
    total = sum(weights)
    spread = sum((1 - w / total) ** 2 / (len(s) - 1) for w, s in zip(weights, samples, strict=True))
    return (k**2 - 1) / (3 * spread)


def _pairs(labels: tuple[str | None, ...]) -> list[tuple[int, int]]:
    return list(combinations(range(len(labels)), 2))


@cache
def _nodes(count: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return nodes, weights


def _range_sf(q: float, k: int, df: float) -> float:
    """P(Q > q) for the studentized range of k groups.

    The double integral of SciPy's `studentized_range.sf`, with fixed Gauss-Legendre nodes over
    the smallest value z and the logarithm of the standard deviation's ratio s, so one call takes
    about 1.5 ms instead of 30 to 45. Within 1e-10 of the tail from 3 to 60 groups, tails from 0.1
    to 0.001 and df from 1 to 10^6 (checked against four times the nodes).
    """
    nodes, weights = _nodes(200)
    z = 8.5 * nodes
    below = special.ndtr(z)
    density = 8.5 * weights * np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    nodes, weights = _nodes(400)
    low = math.log(stats.chi2.ppf(1e-15, df) / df) / 2
    high = math.log(stats.chi2.isf(1e-16, df) / df) / 2
    log_s = low + (high - low) * (nodes + 1) / 2
    s = np.exp(log_s)
    constant = math.log(2) + df / 2 * math.log(df / 2) - math.lgamma(df / 2)
    share = np.exp(constant + df * log_s - df * s * s / 2) * weights * (high - low) / 2
    within = k * ((below - special.ndtr(z - q * s[:, None])) ** (k - 1) @ density)
    return float(share @ (1 - within))


def _critical(confidence: float, k: int, df: float, low: float) -> float:
    """The studentized range quantile, by secant steps on its survival function.

    Each pair starts from its large-df value `low`, which the quantile exceeds by roughly a share
    of 1/df, and needs 4 to 8 evaluations.
    """
    alpha = 1 - confidence
    found = optimize.root_scalar(
        lambda q: _range_sf(q, k, df) - alpha,
        x0=low * (1 + 1 / df),
        x1=low * (1 + 2 / df),
        method="secant",
        xtol=1e-10,
    )
    if not found.converged:
        raise RuntimeError(f"The studentized range quantile did not converge (df {df}).")
    return float(found.root)


def _games_howell_intervals(inputs: Inputs) -> dict[tuple[int, int], tuple[float, float]]:
    """Each pair's difference ± q / √2 × its standard error, on its Welch degrees of freedom."""
    spread = [float(np.var(sample, ddof=1)) / len(sample) for sample in inputs.samples]
    k = len(inputs.samples)
    # The quantile falls with df, so its large-df value bounds every pair's from below.
    low = float(stats.studentized_range.ppf(inputs.confidence, k, 1e6))
    intervals = {}
    for i, j in _pairs(inputs.labels):
        checkpoint()
        error = math.sqrt(spread[i] + spread[j])
        df = (spread[i] + spread[j]) ** 2 / (
            spread[i] ** 2 / (len(inputs.samples[i]) - 1)
            + spread[j] ** 2 / (len(inputs.samples[j]) - 1)
        )
        half = _critical(inputs.confidence, k, df, low) * error / math.sqrt(2)
        difference = float(np.mean(inputs.samples[i]) - np.mean(inputs.samples[j]))
        intervals[i, j] = (difference - half, difference + half)
    return intervals


def _tukey(inputs: Inputs, equal_var: bool) -> list[dict[str, Any]]:
    """The numbers of SciPy's `tukey_hsd`, to the last digit.

    That function integrates the studentized range for each pair twice and for each group against
    itself, in one call that cannot be stopped; here each pair is one step.
    """
    k = len(inputs.samples)
    sizes = [len(sample) for sample in inputs.samples]
    means = [np.mean(sample) for sample in inputs.samples]
    variances = [np.var(sample, ddof=1) for sample in inputs.samples]
    bounds = {}
    if equal_var:
        pooled_df = sum(sizes) - k
        squares = np.asarray(variances) * (np.asarray(sizes) - 1)
        pooled = np.sum(squares) / pooled_df
        critical = stats.studentized_range.ppf(inputs.confidence, k, pooled_df)
    else:
        bounds = _games_howell_intervals(inputs)
    rows = []
    for i, j in _pairs(inputs.labels):
        checkpoint()
        difference = means[i] - means[j]
        df: float
        if equal_var:
            share = 2 / sizes[0] if len(set(sizes)) == 1 else 1 / sizes[j] + 1 / sizes[i]
            error, df = np.sqrt(share * pooled / 2), pooled_df
            bounds[i, j] = (
                float(difference - critical * error),
                float(difference + critical * error),
            )
        else:
            first, second = variances[i] / sizes[i], variances[j] / sizes[j]
            error = np.sqrt(first + second) / 2**0.5
            df = (first + second) ** 2 / (first**2 / (sizes[i] - 1) + second**2 / (sizes[j] - 1))
        rows.append(
            {
                "groups": [inputs.labels[i], inputs.labels[j]],
                "estimate": float(difference),
                "lower": bounds[i, j][0],
                "upper": bounds[i, j][1],
                "statistic": None,
                "p": float(stats.studentized_range.sf(np.abs(difference) / error, k, df)),
                "pUnadjusted": None,
            }
        )
    return rows


def _dunnett(inputs: Inputs) -> list[dict[str, Any]]:
    control = inputs.labels.index(inputs.control) if inputs.control in inputs.labels else 0
    others = [i for i in range(len(inputs.samples)) if i != control]
    result = stats.dunnett(
        *(inputs.samples[i] for i in others),
        control=inputs.samples[control],
        alternative=inputs.alternative,
        rng=np.random.default_rng(inputs.seed),
    )
    checkpoint()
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
    checkpoint()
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
    samples = tuple(np.asarray(sample) for sample in inputs.samples)
    residual = sum(float(np.sum((sample - sample.mean()) ** 2)) for sample in samples)
    require_residual_variance(residual, np.concatenate(samples))
    result = stats.f_oneway(*inputs.samples)
    total = sum(len(s) for s in inputs.samples)
    k = len(inputs.samples)
    return _follow(inputs, _omnibus("F", result.statistic, [k - 1, total - k], result.pvalue))


def welch_anova(inputs: Inputs) -> Outcome:
    df = [len(inputs.samples) - 1, _welch_df(inputs)]
    result = stats.f_oneway(*inputs.samples, equal_var=False)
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
        assumes=Text(
            "Independent groups of roughly normal values with equal variances.",
            "各组相互独立，数值近似正态，方差相等。",
        ),
        reference='aov; TukeyHSD; multcomp::glht(mcp(group = "Dunnett"))',
        note=Text(
            "Dunnett's integration is randomized in R and SciPy alike; LabViz fixes its seed, so "
            "a result repeats, and agrees with R within 1e-3.",
            "Dunnett 的积分在 R 和 SciPy 中都是随机化的；"
            "LabViz 固定种子，结果可重复，与 R 相差不超过 1e-3。",
        ),
    ),
    Method(
        "welch_anova",
        "groups",
        Text("Welch's ANOVA", "Welch 方差分析"),
        "1",
        welch_anova,
        2,
        ("none", "games_howell"),
        assumes=Text(
            "Independent groups of roughly normal values; their variances may differ.",
            "各组相互独立，数值近似正态；方差可以不同。",
        ),
        reference="oneway.test(var.equal = FALSE); rstatix::games_howell_test",
    ),
    Method(
        "kruskal_wallis",
        "groups",
        Text("Kruskal-Wallis test", "Kruskal-Wallis 检验"),
        "1",
        kruskal_wallis,
        1,
        ("none", "dunn"),
        assumes=Text(
            "Independent groups; compares their distributions.", "各组相互独立；比较各组的分布。"
        ),
        reference="kruskal.test; FSA::dunnTest",
        note=Text(
            "Dunn's Holm and BH adjustments are R's p.adjust, with its monotone step; FSA's "
            "dunnTest leaves that step out and can report smaller values. Prism multiplies by the "
            "number of comparisons: choose Bonferroni for its values.",
            "Dunn 检验的 Holm 与 BH 校正按 R 的 p.adjust，含单调化步骤；"
            "FSA 的 dunnTest 省略这一步，可能给出更小的值。"
            "Prism 是乘以比较次数：要得到与它相同的值，请选 Bonferroni。",
        ),
    ),
)
