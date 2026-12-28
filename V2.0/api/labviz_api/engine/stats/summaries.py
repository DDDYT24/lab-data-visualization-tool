"""One value that stands for the units of a group."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from statistics import mean, median, stdev

from ...render_contract import GEOMETRY
from ..text import Text


@dataclass(frozen=True)
class Summary:
    key: str
    label: Text
    compute: Callable[[list[float]], float]
    # Symmetric intervals carry a half-width; an IQR carries its two quantiles.
    half_width: Callable[[list[float]], float] | None = None
    quartiles: bool = False
    #: The label on the axis of a small figure, where it is not the full one.
    short: Text | None = None


#: With fewer values an SD describes one or no difference between two of them.
SD_MINIMUM = 3


def sem(values: list[float]) -> float:
    return stdev(values) / sqrt(len(values))


def ci95(values: list[float]) -> float:
    from scipy.stats import t

    return float(t.ppf(0.975, len(values) - 1)) * sem(values)


def convert_error(error: float, given: str, wanted: str, n: int) -> float:
    """The error of a mean of n values as another kind of error."""
    from scipy.stats import t

    # Each as so many standard errors.
    size = {
        "mean_sem": 1.0,
        "mean_sd": sqrt(n),
        "mean_ci95": float(t.ppf(0.975, n - 1)),
    }
    return error / size[given] * size[wanted]


def quartiles(values: list[float]) -> tuple[float, float, float]:
    import numpy as np

    q1, middle, q3 = np.quantile(
        values, [0.25, 0.5, 0.75], method=GEOMETRY["quantile"]["numpyMethod"]
    )
    return float(q1), float(middle), float(q3)


MEAN = Summary("mean", Text("Mean", "均值"), mean)
MEDIAN = Summary("median", Text("Median", "中位数"), median)

MEAN_SD = Summary("mean_sd", Text("Mean ± SD", "均值 ± 标准差"), mean, stdev)
MEAN_SEM = Summary("mean_sem", Text("Mean ± SEM", "均值 ± 标准误"), mean, sem)
MEAN_CI95 = Summary(
    "mean_ci95",
    Text("Mean with 95% t confidence interval", "均值及 95% t 置信区间"),
    mean,
    ci95,
    short=Text("Mean, 95% CI", "均值，95% 置信区间"),
)
MEDIAN_IQR = Summary(
    "median_iqr",
    Text("Median with interquartile range", "中位数及四分位区间"),
    median,
    quartiles=True,
    short=Text("Median, IQR", "中位数，四分位距"),
)
