"""Unweighted nonlinear least squares on the response scale."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ...scientific_imports import scientific_module
from .numeric import require_finite_pairs
from .regression import regression_line

if TYPE_CHECKING:
    from scipy import optimize, special, stats
else:
    optimize = scientific_module("scipy.optimize")
    special = scientific_module("scipy.special")
    stats = scientific_module("scipy.stats")

Model = Literal[
    "four_parameter_logistic", "michaelis_menten", "one_phase_decay", "one_phase_growth"
]
Vector = NDArray[np.float64]
CURVE_POINTS = 129
METHOD = "nonlinear-least-squares-v2"
LOGISTIC: Literal["four_parameter_logistic"] = "four_parameter_logistic"
POSITIVE_BOUND = 1e-10
#: The data do not determine a parameter whose error at 95 % is larger than what it is measured
#: against: a level against the distance between the two levels, an EC50 against a factor of ten,
#: and every other parameter against itself, so that its interval reaches zero. The level is fixed:
#: asking for another interval does not change what the data say.
JUDGED_AT = 0.95
EC50_FACTOR = 10.0


class Parameter(TypedDict):
    name: str
    estimate: float
    se: float
    lower: float
    upper: float


@dataclass(frozen=True)
class Fit:
    parameters: list[Parameter]
    rss: float
    n: int
    df: int
    aic: float | None
    x: list[float]
    y: list[float]
    #: The names of the parameters the data do not determine.
    undetermined: list[str]

    def parameter(self, name: str) -> float:
        return next(row["estimate"] for row in self.parameters if row["name"] == name)


def gaussian_aic(rss: float, n: int, parameters: int) -> float | None:
    # The residual variance is estimated alongside the curve coefficients.
    if rss == 0:
        return None
    return n * (math.log(2 * math.pi) + 1 + math.log(rss) - math.log(n)) + 2 * (parameters + 1)


def _predict(model: Model, x: Vector, p: Vector) -> Vector:
    if model == LOGISTIC:
        bottom, span, midpoint, hill = p
        return np.asarray(bottom + span * special.expit(-hill * (x - midpoint)), dtype=np.float64)
    if model == "michaelis_menten":
        vmax, km = p
        return np.asarray(vmax * (x / (km + x)), dtype=np.float64)
    plateau, span, rate = p
    sign = 1 if model == "one_phase_decay" else -1
    return np.asarray(plateau + sign * span * np.exp(-rate * x), dtype=np.float64)


@dataclass(frozen=True)
class Problem:
    model: Model
    raw_x: Vector
    x: Vector
    y: Vector
    x_scale: float
    y_scale: float
    start: Vector
    lower: Vector
    upper: Vector

    def residuals(self, parameters: Vector) -> Vector:
        return _predict(self.model, self.x, parameters) - self.y


def _problem(model: Model, x: list[float], y: list[float]) -> Problem:
    require_finite_pairs(x, y)
    count = 4 if model == LOGISTIC else 2 if model == "michaelis_menten" else 3
    if len(x) <= count or len(set(x)) < count:
        raise PreparationError(
            "fit-too-few", "The fit needs more observations and distinct x values."
        )
    raw_x = np.asarray(x, dtype=float)
    if min(x) < 0:
        raise PreparationError("fit-x-negative", "Use non-negative time or concentration values.")
    y_scale = max(map(abs, y)) or 1.0
    response = np.asarray(y, dtype=float) / y_scale
    low, high = float(min(response)), float(max(response))
    if high - low <= POSITIVE_BOUND:
        raise PreparationError("fit-parameter-boundary", "The response is effectively constant.")
    x_scale = 1.0 if model == LOGISTIC else max(x)
    if model == LOGISTIC:
        # A dose of 0 stays as it is: the curve has a value there, the plateau it tends to.
        dosed = raw_x > 0
        values = np.log(raw_x, where=dosed, out=np.full(len(raw_x), -np.inf))
        # Estimate direction from the OLS endpoints and midpoint from the observed response range.
        _, ends = regression_line(values[dosed].tolist(), response[dosed].tolist())
        center = float(np.median(values[dosed]))
        start = [low, high - low, center, 1.0 if ends[0] >= ends[1] else -1.0]
        lower = [-np.inf, 0, -np.inf, -np.inf]
        upper = [np.inf] * 4
    elif model == "michaelis_menten":
        values = raw_x / x_scale
        start = [max(high, 0.1), float(np.median(values[values > 0]))]
        lower, upper = [0, 0], [np.inf] * 2
    else:
        values = raw_x / x_scale
        plateau = float(np.mean(response[values == max(values)]))
        start = [plateau, high - low, math.log(2) / float(np.ptp(values))]
        lower, upper = [-np.inf, 0, 0], [np.inf] * 3
    return Problem(
        model,
        raw_x,
        values,
        response,
        x_scale,
        y_scale,
        np.asarray(start),
        np.asarray(lower),
        np.asarray(upper),
    )


def _solve(
    residuals: Callable[[Vector], Vector], start: Vector, lower: Vector, upper: Vector
) -> tuple[Vector, Vector, Vector]:
    try:
        solved = optimize.least_squares(
            residuals,
            start,
            bounds=(lower, upper),
            jac="3-point",
            x_scale="jac",
            max_nfev=1500,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise PreparationError("fit-nonconvergent", "The nonlinear fit did not converge.") from exc
    if not solved.success or not np.all(np.isfinite(solved.fun)):
        raise PreparationError("fit-nonconvergent", "The nonlinear fit did not converge.")
    if np.any(solved.active_mask) or np.any(
        np.isfinite(lower) & (solved.x - lower <= POSITIVE_BOUND)
    ):
        raise PreparationError("fit-parameter-boundary", "A fit parameter is at its boundary.")
    return solved.x, solved.fun, solved.jac


def _parameters(problem: Problem, p: Vector) -> list[tuple[str, float, list[float]]]:
    sy, sx = problem.y_scale, problem.x_scale
    if problem.model == LOGISTIC:
        bottom, span, midpoint, hill = p
        ec50 = math.exp(midpoint)
        return [
            ("Bottom", bottom * sy, [sy, 0, 0, 0]),
            ("Top", (bottom + span) * sy, [sy, sy, 0, 0]),
            ("EC50", ec50, [0, 0, ec50, 0]),
            ("Hill", hill, [0, 0, 0, 1]),
        ]
    if problem.model == "michaelis_menten":
        return [("Vmax", p[0] * sy, [sy, 0]), ("Km", p[1] * sx, [0, sx])]
    rate = float(p[2]) / sx
    half_life = math.log(2) / rate
    return [
        ("Plateau", p[0] * sy, [sy, 0, 0]),
        ("Span", p[1] * sy, [0, sy, 0]),
        ("k", rate, [0, 0, 1 / sx]),
        ("t½", half_life, [0, 0, -half_life / p[2]]),
    ]


def _undetermined(rows: list[Parameter], df: int) -> list[str]:
    """The parameters that mean little, of all models: see ``JUDGED_AT``."""
    estimates = {row["name"]: row["estimate"] for row in rows}
    span = estimates.get("Span", estimates.get("Top", 0) - estimates.get("Bottom", 0))
    room = {
        "Bottom": span,
        "Top": span,
        "Plateau": span,
        # The EC50 is fitted as a logarithm, so its error is a part of it on that scale.
        "EC50": math.log(EC50_FACTOR) * estimates.get("EC50", 0),
    }
    critical = float(stats.t.ppf((1 + JUDGED_AT) / 2, df))
    return [
        row["name"]
        for row in rows
        if critical * row["se"] > room.get(row["name"], abs(row["estimate"]))
    ]


def _no_upper_rate(problem: Problem, scaled_rss: float, df: int) -> list[str]:
    """What an exponential does not determine where any faster rate fits the data as well.

    The error of the rate is judged at the fitted curve and does not see this. In the limit of
    a very fast rate the first x has a level of its own and all others share the plateau.
    """
    first = problem.x == problem.x.min()
    limit = sum(float(np.sum((y - y.mean()) ** 2)) for y in (problem.y[first], problem.y[~first]))
    if limit - scaled_rss > float(stats.f.ppf(JUDGED_AT, 1, df)) * scaled_rss / df:
        return []
    # The span is the height at x = 0, which no reading holds when all come later.
    return ["k", "t½"] if problem.x.min() == 0 else ["Span", "k", "t½"]


def fit_model(model: Model, x: list[float], y: list[float], confidence: float) -> Fit:
    checkpoint()
    problem = _problem(model, x, y)
    p, residuals, jacobian = _solve(problem.residuals, problem.start, problem.lower, problem.upper)
    _, singular, right = np.linalg.svd(jacobian, full_matrices=False)
    if singular[-1] <= singular[0] * max(jacobian.shape) * np.finfo(float).eps:
        raise PreparationError("fit-parameter-boundary", "The fit parameters cannot be identified.")
    n = len(x)
    df = n - len(p)
    scaled_rss = float(residuals @ residuals)
    rss = (math.sqrt(scaled_rss) * problem.y_scale) ** 2
    critical = float(stats.t.ppf((1 + confidence) / 2, df))
    rows = []
    for name, estimate, gradient in _parameters(problem, p):
        projected = (right @ gradient) / singular
        se = float(np.linalg.norm(projected) * math.sqrt(scaled_rss / df))
        rows.append(
            Parameter(
                name=name,
                estimate=float(estimate),
                se=se,
                lower=float(estimate - critical * se),
                upper=float(estimate + critical * se),
            )
        )
    undetermined = set(_undetermined(rows, df))
    if model in ("one_phase_decay", "one_phase_growth"):
        undetermined.update(_no_upper_rate(problem, scaled_rss, df))
    drawn = np.isfinite(problem.x)
    grid = np.linspace(min(problem.x[drawn]), max(problem.x[drawn]), CURVE_POINTS)
    curve_x = np.exp(grid) if model == LOGISTIC else grid * problem.x_scale
    curve_x[[0, -1]] = [min(problem.raw_x[drawn]), max(problem.raw_x[drawn])]
    curve_y = _predict(model, grid, p) * problem.y_scale
    return Fit(
        rows,
        rss,
        n,
        df,
        gaussian_aic(rss, n, len(p)),
        curve_x.tolist(),
        curve_y.tolist(),
        [row["name"] for row in rows if row["name"] in undetermined],
    )
