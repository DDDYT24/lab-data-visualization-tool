"""What a statistical method brings to the registry, and what it returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ...text import Text

Alternative = Literal["two-sided", "less", "greater"]


Comparisons = Literal["none", "tukey", "dunnett", "games_howell", "dunn"]
Adjustment = Literal["holm", "sidak", "bonferroni", "bh"]


@dataclass(frozen=True)
class Inputs:
    """The values a method reads.

    One sample (`x`), two groups (`x` minus `y`), paired readings (`x` the second, `y` the first),
    or several groups (`samples`, named by `labels`, in the chart's order).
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
    #: The adjustment of Dunn's comparisons.
    adjustment: Adjustment = "holm"
    #: Seeds the randomized integration of Dunnett's test, so a result repeats.
    seed: int = 0


#: The numbers of one test, as stored in the analysis's `resultJson`.
Outcome = dict[str, Any]


@dataclass(frozen=True)
class Method:
    key: str
    family: Literal["one_sample", "two_groups", "paired", "groups"]
    label: Text
    #: Bumped whenever the numbers a method returns could change; stored with each result.
    version: str
    compute: Callable[[Inputs], Outcome]
    #: The fewest values per sample (or pairs) it needs.
    minimum: int
    #: The comparisons it can be followed by (several groups).
    follow_ups: tuple[Comparisons, ...] = ("none",)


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
