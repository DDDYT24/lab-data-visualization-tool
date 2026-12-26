"""Repeated measures: one-way, and the chart's groups (between units) by a repeated factor.

Every unit has one reading at every level of the repeated factor; `mixed.py` fits readings with
gaps. The readings become orthonormal contrasts of the levels, and the within terms are the traces
of their hypothesis and error matrices, so the result equals the univariate tables of `car::Anova`
and `afex::aov_car`: Type III (the levels' effect weighs the groups equally, which matters when
groups differ in size), with the Greenhouse-Geisser correction on both degrees of freedom of the
within terms. The between term is the one-way ANOVA of the units' mean readings.

The comparisons are the groups at each level, the first minus the second, on that level's own
error (pooled over the groups at that level, df = units - groups), as emmeans' multivariate
model gives them; they assume no sphericity. Levels are compared within each group on the units'
own changes, whose variance is pooled over the groups (the same model and df); with one group that
is the paired t-test. All are adjusted together.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from ....scientific_imports import scientific_module
from ...text import Text
from .adjust import level_pairs, t_comparisons
from .base import Inputs, Level, Method, Outcome, level_name, require_residual_variance
from .factorial import designed

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")


def _within(
    term: str, squares: float, df: int, error: float, df_error: int, epsilon: float
) -> dict[str, object]:
    statistic = (squares / df) / (error / df_error)
    return {
        "term": term,
        "statistic": {"name": "F", "value": float(statistic)},
        "df": [epsilon * df, epsilon * df_error],
        "p": float(stats.f.sf(statistic, epsilon * df, epsilon * df_error)),
        "epsilon": epsilon,
        "dfUncorrected": [float(df), float(df_error)],
        "pUncorrected": float(stats.f.sf(statistic, df, df_error)),
        "sumOfSquares": float(squares),
    }


def repeated_anova(inputs: Inputs) -> Outcome:
    readings = np.asarray(inputs.samples, float)
    units, times = readings.shape
    groups = list(dict.fromkeys(inputs.labels))
    member = np.array([groups.index(label) for label in inputs.labels])
    sizes = np.bincount(member, minlength=len(groups))
    effects = []

    # Between units: the one-way ANOVA of each unit's mean reading, on the reading scale.
    means = readings.mean(axis=1)
    group_means = np.array([means[member == j].mean() for j in range(len(groups))])
    df_between = units - len(groups)
    if len(groups) > 1:
        overall = float(sizes @ group_means) / units
        squares = times * float(sizes @ (group_means - overall) ** 2)
        error = times * float(((means - group_means[member]) ** 2).sum())
        require_residual_variance(error, readings)
        statistic = (squares / (len(groups) - 1)) / (error / df_between)
        effects.append(
            {
                "term": "group",
                "statistic": {"name": "F", "value": float(statistic)},
                "df": [float(len(groups) - 1), float(df_between)],
                "p": float(stats.f.sf(statistic, len(groups) - 1, df_between)),
                "epsilon": None,
                "dfUncorrected": [float(len(groups) - 1), float(df_between)],
                "pUncorrected": float(stats.f.sf(statistic, len(groups) - 1, df_between)),
                "sumOfSquares": squares,
            }
        )

    # Within units: orthonormal contrasts of the levels (the first QR column is the mean).
    basis, _ = np.linalg.qr(np.column_stack([np.ones(times), np.eye(times)[:, : times - 1]]))
    contrasts = readings @ basis[:, 1:]
    centres = np.array([contrasts[member == j].mean(axis=0) for j in range(len(groups))])
    deviations = contrasts - centres[member]
    error_matrix = deviations.T @ deviations
    error = float(np.trace(error_matrix))
    require_residual_variance(error, readings)
    df_error = df_between * (times - 1)
    epsilon = error**2 / ((times - 1) * float(np.trace(error_matrix @ error_matrix)))
    unweighted = centres.mean(axis=0)
    squares = float(unweighted @ unweighted) / (float((1 / sizes).sum()) / len(groups) ** 2)
    effects.append(_within("repeated", squares, times - 1, error, df_error, epsilon))
    if len(groups) > 1:
        weighted = sizes @ centres / units
        squares = float(sizes @ ((centres - weighted) ** 2).sum(axis=1))
        df = (len(groups) - 1) * (times - 1)
        effects.append(_within("interaction", squares, df, error, df_error, epsilon))

    outcome = designed(effects, list(inputs.times))
    outcome["units"] = units  # the units followed, each known within its group
    pairs: list[tuple[Level, Level, Level, float, float]] = []
    if inputs.comparisons == "per_time":
        for k, time in enumerate(inputs.times):
            at = readings[:, k]
            centre = np.array([at[member == j].mean() for j in range(len(groups))])
            squares = float(((at - centre[member]) ** 2).sum())
            require_residual_variance(squares, at, level_name(time))
            spread = squares / df_between
            for i, j in combinations(range(len(groups)), 2):
                error_ij = float(np.sqrt(spread * (1 / sizes[i] + 1 / sizes[j])))
                pairs.append((time, groups[i], groups[j], float(centre[i] - centre[j]), error_ij))
        outcome["comparisons"] = t_comparisons(pairs, df_between, inputs)
    elif inputs.comparisons != "none":
        for j, group in enumerate(groups):
            for k, other in level_pairs(times, inputs.comparisons):
                change = readings[:, k] - readings[:, other]
                centre = np.array([change[member == i].mean() for i in range(len(groups))])
                squares = float(((change - centre[member]) ** 2).sum())
                require_residual_variance(
                    squares,
                    readings[:, [k, other]],
                    f"{level_name(inputs.times[k])} − {level_name(inputs.times[other])}",
                )
                error = float(np.sqrt(squares / df_between / sizes[j]))
                pairs.append((group, inputs.times[k], inputs.times[other], float(centre[j]), error))
        outcome["comparisons"] = t_comparisons(pairs, df_between, inputs)
    return outcome


REPEATED = (
    Method(
        "repeated_anova",
        "repeated",
        Text("Repeated-measures ANOVA", "重复测量方差分析"),
        "1",
        repeated_anova,
        2,
        ("none", "per_time", "levels_first", "levels_all"),
        assumes=Text(
            "Every unit has one reading at every level, roughly normal. Sphericity is not "
            "assumed: the within terms are Greenhouse-Geisser corrected.",
            "每个单位在每个水平都有一个读数，近似正态。"
            "不假设球形性：组内项采用 Greenhouse-Geisser 校正。",
        ),
        reference='afex::aov_car(type = 3); emmeans(model = "multivariate")',
        note=Text(
            "The groups are compared at each level on that level's own error (df = units minus "
            "groups), not on an error pooled over the levels. Levels are compared on each unit's "
            "own change (a paired t-test when there is one group). When units have no reading at "
            "some levels, the mixed model is fitted instead and the result names it. With Holm or "
            "BH the intervals take Bonferroni's level, as emmeans gives them.",
            "各水平上的组间比较用该水平自身的误差（自由度 = 单位数 − 组数），而非跨水平合并的误差。"
            "水平之间用每个单位自身的变化量比较（只有一组时即配对 t 检验）。"
            "有单位在某些水平没有读数时，改为拟合混合模型，结果中会写明。"
            "选 Holm 或 BH 时区间取 Bonferroni 水平，与 emmeans 相同。",
        ),
    ),
)
