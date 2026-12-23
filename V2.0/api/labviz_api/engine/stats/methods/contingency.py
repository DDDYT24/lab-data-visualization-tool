"""Tests of independence for a matrix of counts by group and outcome.

Pearson's result flags any expected count below 1 or more than 20% below 5.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

import numpy as np

from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...text import Text
from .base import Inputs, Method, Outcome

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")

# 2026-12-03, Windows, SciPy 1.18.0: three runs of exhaustive permutations (batch=2048)
# on n x n identity tables, which give the maximum of n! distinct fixed-margin tables.
# Total 7 took 0.219–0.226 s; total 8 took 1.951–2.733 s. Keep the 2 s budget at 7.
FISHER_MAX_TOTAL = 7
# 2026-12-03, SciPy 1.18.0: exact integer hypergeometric tails agreed at total 1024,
# including 2 / C(1024, 512). At total 1080 the analogous p rounded to twice the exact
# fraction's float value. At 1024 even 1 / C(1024, 512) is a normal float, and SciPy's
# int64 mode and odds-ratio products fit. A total of 20 billion reproduced mode overflow.
FISHER_2X2_MAX_TOTAL = 1024
# Pearson's computation uses doubles. Keep the counts and their margins exactly representable.
MAX_COUNT_TOTAL = 2**53 - 1


def _count(value: int | str) -> int:
    try:
        if isinstance(value, str) and "_" in value:
            raise InvalidOperation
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
    two_by_two = len(counts) == len(counts[0]) == 2
    limit = FISHER_2X2_MAX_TOTAL if two_by_two else FISHER_MAX_TOTAL
    if sum(map(sum, counts)) > limit:
        shape = "2 × 2 tables" if two_by_two else "tables larger than 2 × 2"
        raise PreparationError(
            "contingency-fisher-too-large",
            f"For {shape}, Fisher's exact test supports a total count up to {limit}. "
            "Use Pearson's chi-square test.",
            limit=limit,
        )
    method = None if two_by_two else stats.PermutationMethod(n_resamples=float("inf"), batch=2048)
    result = stats.fisher_exact(counts, method=method)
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
    expected = result.expected_freq
    minimum = float(expected.min())
    return {
        "statistic": {"name": "X-squared", "value": float(result.statistic)},
        "df": df,
        "p": float(result.pvalue),
        "exact": False,
        "estimate": None,
        "yatesApplied": yates_applied,
        "minExpectedCount": minimum,
        "lowExpectedCounts": minimum < 1 or 5 * int(np.count_nonzero(expected < 5)) > expected.size,
    }


CONTINGENCY = (
    Method(
        "fisher_exact",
        "contingency",
        Text("Fisher's exact test", "Fisher 精确检验"),
        "2",
        fisher_exact,
        1,
        assumes=Text("Independent counts in each cell.", "单元格计数来自独立观测。"),
        reference="fisher.test(counts)",
        note=Text(
            "2 × 2 tables use the exact hypergeometric test up to a total count of "
            f"{FISHER_2X2_MAX_TOTAL}. "
            f"Larger tables use exact permutations up to a total count of {FISHER_MAX_TOTAL}.",
            f"2 × 2 表在总计数不超过 {FISHER_2X2_MAX_TOTAL} 时使用超几何分布进行精确检验。"
            f"更大的表在总计数不超过 {FISHER_MAX_TOTAL} 时使用精确置换。",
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
