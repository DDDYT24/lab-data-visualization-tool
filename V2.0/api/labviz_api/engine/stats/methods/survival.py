"""Kaplan–Meier estimates and log-rank tests for right-censored observations.

A fully censored group contributes to the risk sets until its subjects are censored.
At least one event is required across the groups.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

import numpy as np

from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...precision import canonical
from ...text import Text
from .base import Inputs, Method, Outcome, SurvivalRow

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")

Sample = tuple[np.ndarray, np.ndarray]  # sorted times, event mask
MAX_LOG_RANK_GROUPS = 100


def _decimal(value: float | int | str) -> Decimal:
    try:
        if isinstance(value, str) and "_" in value:
            raise InvalidOperation
        return Decimal(value)
    except InvalidOperation:
        return Decimal("NaN")


def survival_rows(rows: Sequence[tuple[float | str, int | str, str]]) -> tuple[SurvivalRow, ...]:
    if not rows:
        raise PreparationError("empty-input", "No measurement rows were found.")
    values = []
    for row, (time, event, group) in enumerate(rows, start=2):
        measured = _decimal(time)
        if not measured.is_finite() or measured < 0 or not math.isfinite(value := float(measured)):
            raise PreparationError(
                "survival-time", "Enter a finite time of zero or greater.", row=row
            )
        indicator = _decimal(event)
        if not indicator.is_finite() or indicator not in (0, 1):
            raise PreparationError("survival-event", "Enter 0 or 1 for the event.", row=row)
        label = group.strip()
        if not label:
            raise PreparationError("survival-empty-group", "Enter a group.", row=row)
        values.append((value, int(indicator), label))
    if not any(event for _, event, _ in values):
        raise PreparationError(
            "survival-no-events", "At least one group must have an observed event."
        )
    return tuple(values)


def _samples(inputs: Inputs) -> dict[str, Sample]:
    groups: dict[str, list[tuple[float, int]]] = {}
    for time, event, group in survival_rows(inputs.survival):
        groups.setdefault(group, []).append((time, event))
    samples = {}
    for group, rows in groups.items():
        times, events = np.asarray(sorted(rows), dtype=float).T
        samples[group] = (times, events == 1)
    return samples


def _censored(sample: Sample) -> stats.CensoredData:
    times, events = sample
    return stats.CensoredData(times[events], right=times[~events])


def _half(times: np.ndarray, probabilities: np.ndarray) -> tuple[float, float] | None:
    """Where the curve reaches 50 %: from and to the same time unless it stays there."""
    known = np.isfinite(probabilities)
    times, probabilities = times[known], probabilities[known]
    # survfit reports the midpoint of a plateau at 50%, through the last follow-up if needed.
    tolerance = math.sqrt(float(np.finfo(float).eps))
    half = np.abs(probabilities - 0.5) < tolerance
    reached = np.flatnonzero((probabilities < 0.5) | half)
    if not reached.size:
        return None
    first = reached[0]
    start = float(times[first])
    if not half[first]:
        return start, start
    after = np.flatnonzero((probabilities < 0.5) & ~half)
    end = float(times[after[0] if after.size else -1])
    return start, end


def _median(times: np.ndarray, probabilities: np.ndarray) -> float | None:
    at = _half(times, probabilities)
    return None if at is None else at[0] + (at[1] - at[0]) / 2


def kaplan_meier(inputs: Inputs) -> Outcome:
    curves = []
    for group, sample in _samples(inputs).items():
        times, events = sample
        censor_times = times[~events]
        sf = stats.ecdf(_censored(sample)).sf
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The confidence interval is undefined", category=RuntimeWarning
            )
            interval = sf.confidence_interval(inputs.confidence, method="log-log")
        # At survival 1 there have been no events. R uses [1, 1] there and
        # leaves the log-log interval undefined at survival 0.
        quantiles = sf.quantiles
        survival = sf.probabilities
        at = _half(quantiles, survival)
        lower = np.where(survival == 1.0, 1.0, interval.low.probabilities)
        upper = np.where(survival == 1.0, 1.0, interval.high.probabilities)
        curves.append(
            {
                "group": group,
                "time": quantiles.tolist(),
                "atRisk": (times.size - np.searchsorted(times, quantiles)).tolist(),
                "events": np.diff(
                    np.searchsorted(times[events], quantiles, side="right"), prepend=0
                ).tolist(),
                "censored": np.diff(
                    np.searchsorted(censor_times, quantiles, side="right"), prepend=0
                ).tolist(),
                "survival": [canonical(value) for value in survival],
                "lower": [canonical(value) if np.isfinite(value) else None for value in lower],
                "upper": [canonical(value) if np.isfinite(value) else None for value in upper],
                "median": {
                    "value": _median(quantiles, survival),
                    "lower": _median(quantiles, lower),
                    "upper": _median(quantiles, upper),
                },
                # Only where the median is the middle of a stretch, which the caption then says.
                **({"medianStretch": list(at)} if at and at[0] < at[1] else {}),
                "censorTimes": censor_times.tolist(),
            }
        )
    return {"confidence": inputs.confidence, "curves": curves}


def _multigroup_statistic(samples: list[Sample]) -> float:
    # The last group's score is determined by the others. Drop it before solving.
    score = np.asarray([np.count_nonzero(events) for _, events in samples[:-1]], dtype=float)
    covariance = np.zeros((score.size, score.size))
    all_times = np.sort(np.concatenate([times for times, _ in samples]))
    event_times, deaths = np.unique(
        np.concatenate([times[events] for times, events in samples]), return_counts=True
    )
    # Bound temporary arrays by processing event times in blocks of 4096.
    for start in range(0, event_times.size, 4096):
        time, d = event_times[start : start + 4096], deaths[start : start + 4096]
        n = all_times.size - np.searchsorted(all_times, time)
        fractions = (
            np.column_stack(
                [times.size - np.searchsorted(times, time) for times, _ in samples[:-1]]
            )
            / n[:, None]
        )
        score -= d @ fractions
        # The covariance at each event time is w * (diag(p) - p pᵀ), with tied events
        # drawn without replacement from the subjects at risk.
        w = d * (n - d) / np.maximum(n - 1, 1)
        weighted = w[:, None] * fractions
        covariance += np.diag(weighted.sum(axis=0)) - fractions.T @ weighted
    try:
        return float(score @ np.linalg.solve(covariance, score))
    except np.linalg.LinAlgError:
        return math.nan


def log_rank(inputs: Inputs) -> Outcome:
    if inputs.alternative != "two-sided":
        raise PreparationError("stats-two-sided-only", "This test is two-sided; choose two-sided.")
    samples = list(_samples(inputs).values())
    if len(samples) < 2:
        raise PreparationError("stats-choose-groups", "Log-rank needs at least two groups.")
    if len(samples) > MAX_LOG_RANK_GROUPS:
        raise PreparationError(
            "survival-too-many-groups",
            f"Use at most {MAX_LOG_RANK_GROUPS} groups for log-rank.",
            limit=MAX_LOG_RANK_GROUPS,
        )
    df = len(samples) - 1
    if df == 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            result = stats.logrank(_censored(samples[0]), _censored(samples[1]))
        statistic, p = float(result.statistic) ** 2, float(result.pvalue)
    else:
        statistic = _multigroup_statistic(samples)
        p = float(stats.chi2.sf(statistic, df))
    if not math.isfinite(statistic) or not math.isfinite(p):
        raise PreparationError("survival-no-overlap", "No event time allows a log-rank comparison.")
    return {
        "statistic": {"name": "X-squared", "value": canonical(statistic)},
        "df": df,
        "p": canonical(p),
        "exact": False,
        "estimate": None,
    }


SURVIVAL = (
    Method(
        "kaplan_meier",
        "survival",
        Text("Kaplan–Meier", "Kaplan–Meier 生存估计"),
        "1",
        kaplan_meier,
        1,
        assumes=Text(
            "Independent subjects and non-informative censoring.", "个体独立，且删失无信息性。"
        ),
        reference='survfit(Surv(time, event) ~ group, conf.type = "log-log")',
        note=Text(
            "The interval is asymmetrical (log-log), the kind Prism recommends; Greenwood's "
            "symmetrical one, which Prism keeps for old files, and R's default differ from it.",
            "区间为非对称的 log-log 区间，也是 Prism 推荐的类型；"
            "Prism 为旧文件保留的 Greenwood 对称区间以及 R 的默认区间与它不同。",
        ),
        supports_right_censoring=True,
    ),
    Method(
        "log_rank",
        "survival",
        Text("Log-rank test", "对数秩检验"),
        "1",
        log_rank,
        1,
        assumes=Text(
            "Independent subjects and non-informative censoring.", "个体独立，且删失无信息性。"
        ),
        reference="survdiff(Surv(time, event) ~ group)",
        supports_right_censoring=True,
    ),
)
