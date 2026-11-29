"""One sample, two groups and paired readings: t-tests and Wilcoxon rank tests.

The t-tests are SciPy's, whose statistics, degrees of freedom and intervals equal R's
`t.test`; the rank tests follow R 4.6's `wilcox.test` (`ranks.py`). Two groups compare x minus y;
paired readings compare the second minus the first, as a paired chart shows the change.
"""

from __future__ import annotations

from statistics import fmean
from typing import Any

from scipy import stats

from ...text import Text
from .base import Inputs, Method, Outcome, outcome
from .ranks import RankTest, rank_sum, signed_rank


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


def welch_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    result = stats.ttest_ind(x, y, equal_var=False, alternative=inputs.alternative)
    return _t(result, ("mean difference", fmean(x) - fmean(y)), inputs)


def student_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    result = stats.ttest_ind(x, y, equal_var=True, alternative=inputs.alternative)
    return _t(result, ("mean difference", fmean(x) - fmean(y)), inputs)


def paired_t(inputs: Inputs) -> Outcome:
    x, y = _two(inputs)
    result = stats.ttest_rel(x, y, alternative=inputs.alternative)
    return _t(result, ("mean difference", fmean(a - b for a, b in zip(x, y, strict=True))), inputs)


def one_sample_t(inputs: Inputs) -> Outcome:
    result = stats.ttest_1samp(inputs.x, inputs.mu, alternative=inputs.alternative)
    return _t(result, ("mean", fmean(inputs.x)), inputs)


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
    ),
    Method(
        "wilcoxon_one_sample",
        "one_sample",
        Text("Wilcoxon signed-rank test against a value", "与给定值比较的 Wilcoxon 符号秩检验"),
        "1",
        wilcoxon_one_sample,
        1,
    ),
    Method("welch_t", "two_groups", Text("Welch's t-test", "Welch t 检验"), "1", welch_t, 2),
    Method(
        "student_t", "two_groups", Text("Student's t-test", "Student t 检验"), "1", student_t, 2
    ),
    Method(
        "mann_whitney",
        "two_groups",
        Text("Mann-Whitney U test", "Mann-Whitney U 检验"),
        "1",
        mann_whitney,
        1,
    ),
    Method("paired_t", "paired", Text("Paired t-test", "配对 t 检验"), "1", paired_t, 2),
    Method(
        "wilcoxon_paired",
        "paired",
        Text("Wilcoxon signed-rank test", "Wilcoxon 符号秩检验"),
        "1",
        wilcoxon_paired,
        1,
    ),
)
