"""Two factors: the two-way ANOVA of the chart's groups and factor B, and its comparisons.

Type III sums of squares, from the cell means: each effect tests its contrasts of the unweighted
cell means, as `car::Anova(type = 3)` with sum-to-zero contrasts does, and as GraphPad Prism
reports a design with unequal cells. Every cell needs a value; the error is pooled over the cells.
The comparisons are the factor-B levels within each group, the first minus the second, each on
the pooled error, adjusted together.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from ....scientific_imports import scientific_module
from ...text import Text
from .adjust import t_comparisons
from .base import Inputs, Level, Method, Outcome, require_residual_variance

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")


def _contrasts(k: int) -> np.ndarray:
    """k - 1 contrasts of k levels: each level against the last."""
    return np.hstack([np.eye(k - 1), -np.ones((k - 1, 1))])


def _average(k: int) -> np.ndarray:
    return np.full((1, k), 1 / k)


def effect(
    term: str, statistic: float, df: list[float], p: float, sum_of_squares: float
) -> dict[str, object]:
    return {
        "term": term,
        "statistic": {"name": "F", "value": float(statistic)},
        "df": [float(value) for value in df],
        "p": float(p),
        "sumOfSquares": float(sum_of_squares),
    }


def designed(effects: list[dict[str, object]], levels: list[Level]) -> Outcome:
    """The outcome of a design with several effects: no single statistic, one row per effect."""
    return {
        "statistic": None,
        "df": None,
        "p": None,
        "exact": None,
        "estimate": None,
        "effects": effects,
        "levels": levels,
        "comparisons": None,
    }


def two_way_anova(inputs: Inputs) -> Outcome:
    groups = list(dict.fromkeys(inputs.labels))
    levels = list(dict.fromkeys(inputs.factor_b))
    cells = {
        (group, level): np.asarray(values, float)
        for group, level, values in zip(inputs.labels, inputs.factor_b, inputs.samples, strict=True)
    }
    means = np.array([cells[group, level].mean() for group in groups for level in levels])
    counts = np.array([cells[group, level].size for group in groups for level in levels])
    residual = float(sum(((values - values.mean()) ** 2).sum() for values in cells.values()))
    require_residual_variance(residual, np.concatenate(tuple(cells.values())))
    df_error = int(counts.sum()) - means.size
    error = residual / df_error
    a, b = len(groups), len(levels)
    hypotheses = {
        "group": np.kron(_contrasts(a), _average(b)),
        "factorB": np.kron(_average(a), _contrasts(b)),
        "interaction": np.kron(_contrasts(a), _contrasts(b)),
    }
    effects = []
    for term, contrast in hypotheses.items():
        estimate = contrast @ means
        covariance = contrast @ np.diag(1 / counts) @ contrast.T
        squares = float(estimate @ np.linalg.solve(covariance, estimate))
        df = contrast.shape[0]
        statistic = squares / df / error
        effects.append(
            effect(term, statistic, [df, df_error], stats.f.sf(statistic, df, df_error), squares)
        )
    outcome = designed(effects, levels)
    if inputs.comparisons == "within_group":
        pairs = []
        for group in groups:
            for first, second in combinations(levels, 2):
                x, y = cells[group, first], cells[group, second]
                spread = float(np.sqrt(error * (1 / x.size + 1 / y.size)))
                pairs.append((group, first, second, float(x.mean() - y.mean()), spread))
        outcome["comparisons"] = t_comparisons(pairs, df_error, inputs)
    return outcome


FACTORIAL = (
    Method(
        "two_way_anova",
        "two_factor",
        Text("Two-way ANOVA", "双因素方差分析"),
        "1",
        two_way_anova,
        1,
        ("none", "within_group"),
        assumes=Text(
            "Independent cells of roughly normal values with equal variances; every combination "
            "of the factors has values.",
            "各组合相互独立，数值近似正态且方差相等；两个因素的每个组合都要有数值。",
        ),
        reference="car::Anova(lm(y ~ a * b), type = 3) with contr.sum; emmeans",
        note=Text(
            "Type III sums of squares: with cells of different sizes each cell weighs the same, "
            "as GraphPad Prism reports it. With Holm or BH the intervals take Bonferroni's "
            "level, as emmeans gives them.",
            "采用 III 型平方和：各组合样本量不同时每个组合同等加权，"
            "与 GraphPad Prism 的报告方式相同。"
            "选 Holm 或 BH 时区间取 Bonferroni 水平，与 emmeans 相同。",
        ),
    ),
)
