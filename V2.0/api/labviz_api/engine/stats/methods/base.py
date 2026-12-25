"""What a statistical method brings to the registry, and what it returns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ....refusals import PreparationError
from ...text import Text

Alternative = Literal["two-sided", "less", "greater"]


#: `within_group`: two factors, the factor-B levels compared within each group; `per_time`:
#: repeated measures, the groups compared at each level of the repeated factor; `levels_first` and
#: `levels_all`: repeated measures, each level against the first, or every pair, within each group.
Comparisons = Literal[
    "none",
    "tukey",
    "dunnett",
    "games_howell",
    "dunn",
    "within_group",
    "per_time",
    "levels_first",
    "levels_all",
]
#: These compare levels inside one group, which a row names in `at`.
WITHIN_GROUPS = frozenset({"within_group", "levels_first", "levels_all"})
Adjustment = Literal["holm", "sidak", "bonferroni", "bh"]
#: A level of factor B (text) or of a numeric x.
Level = str | float | None
SurvivalRow = tuple[float, int, str]  # time, event indicator, group

ROUNDING_TOLERANCE = 64 * float(np.finfo(float).eps)


def effectively_constant(standard_error: float, mean_scale: float) -> bool:
    """R's t.test threshold, including zero error when all means are zero."""
    return standard_error == 0 or standard_error < 10 * float(np.finfo(float).eps) * mean_scale


def level_name(level: Level | None) -> str:
    return format(level, ".8g") if isinstance(level, int | float) else str(level)


def require_residual_variance(
    squares: float, values: np.ndarray, comparison: str | None = None
) -> None:
    # Allow for rounding introduced by centering and projecting the readings.
    tolerance = ROUNDING_TOLERANCE * float(np.max(np.abs(values)))
    if squares <= values.size * tolerance * tolerance:
        if comparison is not None:
            raise PreparationError(
                "stats-comparison-variance",
                f"{comparison}: every unit agrees, so this comparison cannot be computed.",
                comparison=comparison,
            )
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        )


@dataclass(frozen=True)
class Inputs:
    """The values a method reads.

    One sample (`x`), two groups (`x` minus `y`), paired readings (`x` the second, `y` the first),
    two measurements of the same units (`x` against `y`),
    or several groups (`samples`, named by `labels`, in the chart's order). Two factors: one
    sample per cell, its group in `labels` and its factor-B level in `factor_b`. Repeated
    measures: one sample per unit, its readings at each of `times` in order, its group in
    `labels`.
    """

    x: list[float]
    y: list[float] | None = None
    mu: float = 0.0
    alternative: Alternative = "two-sided"
    confidence: float = 0.95
    samples: tuple[list[float], ...] = ()
    labels: tuple[str | None, ...] = ()
    comparisons: Comparisons = "none"
    #: The group the others are compared with (Dunnett).
    control: str | None = None
    #: The adjustment of Dunn's comparisons and of those after two factors or repeated measures.
    adjustment: Adjustment = "holm"
    factor_b: tuple[Level, ...] = ()
    times: tuple[Level, ...] = ()
    #: A contingency table has one row per group (A) and one column per outcome (B).
    counts: tuple[tuple[int, ...], ...] = ()
    yates: bool = True
    survival: tuple[SurvivalRow, ...] = ()


#: The numbers of one test, as stored in the analysis's `resultJson`.
Outcome = dict[str, Any]


@dataclass(frozen=True)
class Method:
    key: str
    family: Literal[
        "one_sample",
        "two_groups",
        "paired_readings",
        "groups",
        "two_factor",
        "repeated",
        "association",
        "contingency",
        "survival",
    ]
    label: Text
    #: Bumped whenever the numbers a method returns could change; stored with each result.
    version: str
    compute: Callable[[Inputs], Outcome]
    #: The fewest values per sample (or pairs, or units per group) it needs.
    minimum: int
    #: The comparisons it can be followed by (several groups).
    follow_ups: tuple[Comparisons, ...] = ("none",)
    #: What it assumes, shown beside it and never checked to choose it.
    assumes: Text = field(kw_only=True)
    #: The R function its answer key calls.
    reference: str = field(kw_only=True)
    #: Where LabViz differs from that function's default, or a choice R leaves open.
    note: Text | None = field(default=None, kw_only=True)
    supports_right_censoring: bool = field(default=False, kw_only=True)
    #: The version of the numbers after one of its follow-ups, where that alone has changed.
    follow_up_versions: Mapping[Comparisons, str] = field(default_factory=dict, kw_only=True)

    def version_after(self, comparisons: Comparisons) -> str:
        return self.follow_up_versions.get(comparisons, self.version)


def outcome(
    *,
    statistic: tuple[str, float],
    p: float,
    estimate: tuple[str, float],
    interval: tuple[float | None, float | None],
    level: float,
    df: float | None = None,
    exact: bool | None = None,
) -> Outcome:
    return {
        "statistic": {"name": statistic[0], "value": float(statistic[1])},
        "df": None if df is None else float(df),
        "p": float(p),
        "exact": exact,
        "estimate": {
            "name": estimate[0],
            "value": float(estimate[1]),
            "lower": interval[0],
            "upper": interval[1],
            "level": float(level),
        },
    }
