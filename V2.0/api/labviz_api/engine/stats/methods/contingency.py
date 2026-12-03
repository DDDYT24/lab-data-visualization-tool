"""Tests of independence for a matrix of counts by group and outcome."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

import numpy as np
from scipy import stats

from ....refusals import PreparationError
from ...text import Text
from .base import Inputs, Method, Outcome

# SciPy enumerates total! pairings. The highest-cardinality tables at total 8 exceeded 2 s.
FISHER_MAX_TOTAL = 7
# Pearson's computation uses doubles. Keep the counts and their margins exactly representable.
MAX_COUNT_TOTAL = 2**53 - 1


def _count(value: int | str) -> int:
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise PreparationError(
            "contingency-noninteger", "Enter a whole number in every count cell."
        ) from None
    if not number.is_finite():
        raise PreparationError(
            "contingency-noninteger", "Enter a whole number in every count cell."
        )
    if number < 0:
        raise PreparationError("contingency-negative", "Counts must be zero or greater.")
    if number != number.to_integral_value():
        raise PreparationError(
            "contingency-noninteger", "Enter a whole number in every count cell."
        )
    if number > MAX_COUNT_TOTAL:
        raise PreparationError("contingency-count-range", "The total count is too large.")
    return int(number)


def count_matrix(rows: Sequence[Sequence[int | str]]) -> tuple[tuple[int, ...], ...]:
    """Read a rectangular count table and refuse inputs that cannot be tested."""
    if not rows or not any(rows):
        raise PreparationError("contingency-empty", "Enter counts before running a test.")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise PreparationError(
            "contingency-shape",
            "Use a rectangular table with at least two groups and two outcomes.",
        )
    counts = tuple(tuple(_count(value) for value in row) for row in rows)
    total = sum(map(sum, counts))
    if total == 0:
        raise PreparationError("contingency-empty", "Enter counts before running a test.")
    if len(counts) < 2 or width < 2:
        raise PreparationError("contingency-shape", "Use at least two groups and two outcomes.")
    if total > MAX_COUNT_TOTAL:
        raise PreparationError("contingency-count-range", "The total count is too large.")
    if not all(map(any, counts)) or not all(map(any, zip(*counts, strict=True))):
        raise PreparationError(
            "contingency-zero-margin", "Every group and every outcome needs a positive total."
        )
    return counts


def _test_counts(inputs: Inputs) -> tuple[tuple[int, ...], ...]:
    if inputs.alternative != "two-sided":
        raise PreparationError("stats-two-sided-only", "This test is two-sided; choose two-sided.")
    return count_matrix(inputs.counts)


def fisher_exact(inputs: Inputs) -> Outcome:
    counts = _test_counts(inputs)
    if sum(map(sum, counts)) > FISHER_MAX_TOTAL:
        raise PreparationError(
            "contingency-fisher-too-large",
            f"Fisher's exact test supports a total up to {FISHER_MAX_TOTAL}. "
            "Use Pearson's chi-square test.",
            limit=FISHER_MAX_TOTAL,
        )
    # With an explicit permutation method, both 2 x 2 and larger tables use the same exact tail.
    result = stats.fisher_exact(
        counts, method=stats.PermutationMethod(n_resamples=float("inf"), batch=2048)
    )
    return {
        "statistic": None,
        "df": None,
        "p": float(result.pvalue),
        "exact": True,
        "estimate": None,
    }


def chi_square(inputs: Inputs) -> Outcome:
    counts = _test_counts(inputs)
    result = stats.chi2_contingency(np.asarray(counts, dtype=float), correction=inputs.yates)
    df = int(result.dof)
    # At exact independence the correction is zero, as reported by R's chisq.test.
    yates_applied = (
        inputs.yates and df == 1 and counts[0][0] * counts[1][1] != counts[0][1] * counts[1][0]
    )
    return {
        "statistic": {"name": "X-squared", "value": float(result.statistic)},
        "df": df,
        "p": float(result.pvalue),
        "exact": False,
        "estimate": None,
        "yatesApplied": yates_applied,
    }


CONTINGENCY = (
    Method(
        "fisher_exact",
        "contingency",
        Text("Fisher's exact test", "Fisher 精确检验"),
        "1",
        fisher_exact,
        1,
        assumes=Text("Independent counts in each cell.", "单元格计数来自独立观测。"),
        reference="fisher.test(counts)",
        note=Text(
            f"Exact permutation with a total count up to {FISHER_MAX_TOTAL}.",
            f"总计数不超过 {FISHER_MAX_TOTAL} 时使用精确置换。",
        ),
    ),
    Method(
        "chi_square",
        "contingency",
        Text("Pearson's chi-square test", "Pearson 卡方检验"),
        "1",
        chi_square,
        1,
        assumes=Text(
            "Independent counts and sufficiently large expected counts.",
            "计数来自独立观测，且期望频数足够大。",
        ),
        reference="chisq.test(counts, correct = ...)",
        note=Text(
            "Yates's continuity correction is available for 2 × 2 tables.",
            "2 × 2 表可使用 Yates 连续性校正。",
        ),
    ),
)
