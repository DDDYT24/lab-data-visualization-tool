"""What a statistical method brings to the registry, and what it returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ...text import Text

Alternative = Literal["two-sided", "less", "greater"]


@dataclass(frozen=True)
class Inputs:
    """The values a method reads: one sample, two groups (x minus y), or paired readings."""

    x: list[float]
    y: list[float] | None = None
    mu: float = 0.0
    alternative: Alternative = "two-sided"
    confidence: float = 0.95


#: The numbers of one test, as stored in the analysis's `resultJson`.
Outcome = dict[str, Any]


@dataclass(frozen=True)
class Method:
    key: str
    family: Literal["one_sample", "two_groups", "paired"]
    label: Text
    #: Bumped whenever the numbers a method returns could change; stored with each result.
    version: str
    compute: Callable[[Inputs], Outcome]
    #: The fewest values per sample (or pairs) it needs.
    minimum: int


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
