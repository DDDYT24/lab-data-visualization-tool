"""One sample, two groups and paired readings: t-tests and Wilcoxon rank tests.

The t-tests are SciPy's, whose statistics, degrees of freedom and intervals equal R's
`t.test`; the rank tests follow R 4.6's `wilcox.test` (`ranks.py`). Two groups compare x minus y;
paired readings compare the second minus the first, as a paired chart shows the change.
"""

from __future__ import annotations

from math import sqrt
from statistics import fmean, variance
from typing import TYPE_CHECKING, Any

from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...text import Text
from .base import Inputs, Method, Outcome, effectively_constant, outcome
from .ranks import RankTest, rank_sum, signed_rank

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")


def _interval(result: Any, confidence: float) -> tuple[float | None, float | None]:
    low, high = result.confidence_interval(confidence_level=confidence)
    return (None if abs(low) == float("inf") else float(low)), (
        None if abs(high) == float("inf") else float(high)
    )


def _t(result: Any, estimate: tuple[str, float], inputs: Inputs) -> Outcome:
    return outcome(
        statistic=("t", result.statistic),
        df=result.df,
        p=result.pvalue,
        estimate=estimate,
        interval=_interval(result, inputs.confidence),
        level=inputs.confidence,
    )


def _two(inputs: Inputs) -> tuple[list[float], list[float]]:
    assert inputs.y is not None
    return inputs.x, inputs.y


def _require_t_error(error: float, *means: float) -> None:
    if effectively_constant(error, max(map(abs, means))):
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        )


def welch_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    mx, my = fmean(x), fmean(y)
    _require_t_error(sqrt(variance(x) / len(x) + variance(y) / len(y)), mx, my)
    result = stats.ttest_ind(x, y, equal_var=False, alternative=inputs.alternative)
    return _t(result, ("mean difference", mx - my), inputs)


def student_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    mx, my = fmean(x), fmean(y)
    nx, ny = len(x), len(y)
    pooled = ((nx - 1) * variance(x) + (ny - 1) * variance(y)) / (nx + ny - 2)
    _require_t_error(sqrt(pooled * (1 / nx + 1 / ny)), mx, my)
    result = stats.ttest_ind(x, y, equal_var=True, alternative=inputs.alternative)
    return _t(result, ("mean difference", mx - my), inputs)


def paired_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    differences = [a - b for a, b in zip(x, y, strict=True)]
    centre = fmean(differences)
    _require_t_error(sqrt(variance(differences) / len(differences)), centre)
    result = stats.ttest_rel(x, y, alternative=inputs.alternative)
    return _t(result, ("mean difference", centre), inputs)


def one_sample_t(inputs: Inputs) -> Outcome:
    centre = fmean(inputs.x)
    _require_t_error(sqrt(variance(inputs.x) / len(inputs.x)), centre)
    result = stats.ttest_1samp(inputs.x, inputs.mu, alternative=inputs.alternative)
    return _t(result, ("mean", centre), inputs)


def _ranks(test: RankTest, name: str) -> Outcome:
    return outcome(
        statistic=(name, test.statistic),
        p=test.p,
        exact=test.exact,
        estimate=("location shift", test.estimate),
        interval=(test.lower, test.upper),
        level=test.achieved,
    )


def mann_whitney(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    return _ranks(rank_sum(x, y, inputs.alternative, inputs.confidence), "W")


def wilcoxon_paired(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    differences = [a - b for a, b in zip(x, y, strict=True)]
    return _ranks(signed_rank(differences, 0.0, inputs.alternative, inputs.confidence), "V")


def wilcoxon_one_sample(inputs: Inputs) -> Outcome:
    test = signed_rank(inputs.x, inputs.mu, inputs.alternative, inputs.confidence)
    result = _ranks(test, "V")
    result["estimate"]["name"] = "pseudomedian"
    return result


LOCATION = (
    Method(
        "one_sample_t",
        "one_sample",
        Text("One-sample t-test", "单样本 t 检验"),
        "1",
        one_sample_t,
        2,
        assumes=Text("Values are independent and roughly normal.", "数值相互独立，近似正态分布。"),
        reference="t.test(x, mu = mu)",
    ),
    Method(
        "wilcoxon_one_sample",
        "one_sample",
        Text("Wilcoxon signed-rank test against a value", "与给定值比较的 Wilcoxon 符号秩检验"),
        "1",
        wilcoxon_one_sample,
        1,
        assumes=Text(
            "Values are independent and symmetric about their median. Exact below 50 values, "
            "ties included, as in R 4.6.",
            "数值相互独立，关于中位数对称。少于 50 个值时用精确分布（含结，与 R 4.6 相同）。",
        ),
        reference="wilcox.test(x, mu = mu, conf.int = TRUE)",
    ),
    Method(
        "welch_t",
        "two_groups",
        Text("Welch's t-test", "Welch t 检验"),
        "1",
        welch_t,
        2,
        assumes=Text(
            "Two independent groups of roughly normal values; their variances may differ.",
            "两组相互独立，数值近似正态；方差可以不同。",
        ),
        reference="t.test(x, y)",
    ),
    Method(
        "student_t",
        "two_groups",
        Text("Student's t-test", "Student t 检验"),
        "1",
        student_t,
        2,
        assumes=Text(
            "Two independent groups of roughly normal values with equal variances.",
            "两组相互独立，数值近似正态，方差相等。",
        ),
        reference="t.test(x, y, var.equal = TRUE)",
    ),
    Method(
        "mann_whitney",
        "two_groups",
        Text("Mann-Whitney U test", "Mann-Whitney U 检验"),
        "1",
        mann_whitney,
        1,
        assumes=Text(
            "Two independent groups; compares their distributions, a shift when they share a "
            "shape. Exact below 50 values per group.",
            "两组相互独立；比较两者的分布，形状相同时即为位置偏移。每组少于 50 个值时用精确分布。",
        ),
        reference="wilcox.test(x, y, conf.int = TRUE)",
    ),
    Method(
        "paired_t",
        "paired_readings",
        Text("Paired t-test", "配对 t 检验"),
        "1",
        paired_t,
        2,
        assumes=Text(
            "The differences between paired readings are roughly normal.", "配对读数之差近似正态。"
        ),
        reference="t.test(second, first, paired = TRUE)",
    ),
    Method(
        "wilcoxon_paired",
        "paired_readings",
        Text("Wilcoxon signed-rank test", "Wilcoxon 符号秩检验"),
        "1",
        wilcoxon_paired,
        1,
        assumes=Text(
            "The differences between paired readings are symmetric about their median.",
            "配对读数之差关于中位数对称。",
        ),
        reference="wilcox.test(second, first, paired = TRUE, conf.int = TRUE)",
    ),
)
