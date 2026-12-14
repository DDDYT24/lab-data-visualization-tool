"""Unweighted nonlinear least squares on the response scale."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import t

from ...refusals import PreparationError
from .numeric import require_finite_pairs
from .regression import regression_line

Model = Literal[
    "four_parameter_logistic", "michaelis_menten", "one_phase_decay", "one_phase_growth"
]
Vector = NDArray[np.float64]
CURVE_POINTS = 129
LOGISTIC: Literal["four_parameter_logistic"] = "four_parameter_logistic"
POSITIVE_BOUND = 1e-10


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
        return np.asarray(bottom + span * expit(-hill * (x - midpoint)), dtype=np.float64)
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
    if model == LOGISTIC and min(x) <= 0:
        raise PreparationError(
            "axis-log-nonpositive",
            "The dose-response log axis requires strictly positive doses, including controls.",
        )
    if min(x) < 0:
        raise PreparationError("fit-x-negative", "Use non-negative time or concentration values.")
    y_scale = max(map(abs, y)) or 1.0
    response = np.asarray(y, dtype=float) / y_scale
    low, high = float(min(response)), float(max(response))
    if high - low <= POSITIVE_BOUND:
        raise PreparationError("fit-parameter-boundary", "The response is effectively constant.")
    x_scale = 1.0 if model == LOGISTIC else max(x)
    values = np.log(raw_x) if model == LOGISTIC else raw_x / x_scale
    if model == LOGISTIC:
        # Estimate direction from the OLS endpoints and midpoint from the observed response range.
        _, ends = regression_line(values.tolist(), response.tolist())
        center = float(np.median(values))
        start = [low, high - low, center, 1.0 if ends[0] >= ends[1] else -1.0]
        lower = [-np.inf, 0, -np.inf, -np.inf]
        upper = [np.inf] * 4
    elif model == "michaelis_menten":
        start = [max(high, 0.1), float(np.median(values[values > 0]))]
        lower, upper = [0, 0], [np.inf] * 2
    else:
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
        solved = least_squares(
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


def fit_model(model: Model, x: list[float], y: list[float], confidence: float) -> Fit:
    problem = _problem(model, x, y)
    p, residuals, jacobian = _solve(problem.residuals, problem.start, problem.lower, problem.upper)
    _, singular, right = np.linalg.svd(jacobian, full_matrices=False)
    if singular[-1] <= singular[0] * max(jacobian.shape) * np.finfo(float).eps:
        raise PreparationError("fit-parameter-boundary", "The fit parameters cannot be identified.")
    n = len(x)
    df = n - len(p)
    scaled_rss = float(residuals @ residuals)
    rss = (math.sqrt(scaled_rss) * problem.y_scale) ** 2
    critical = float(t.ppf((1 + confidence) / 2, df))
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
    grid = np.linspace(min(problem.x), max(problem.x), CURVE_POINTS)
    curve_x = np.exp(grid) if model == LOGISTIC else grid * problem.x_scale
    curve_x[[0, -1]] = [min(problem.raw_x), max(problem.raw_x)]
    curve_y = _predict(model, grid, p) * problem.y_scale
    return Fit(rows, rss, n, df, gaussian_aic(rss, n, len(p)), curve_x.tolist(), curve_y.tolist())


def shared_ec50_rss(curves: list[tuple[list[float], list[float], Fit]]) -> float:
    """Refit both 4PL curves with one midpoint and separate bottoms, spans, and Hill slopes."""
    problems = [_problem(LOGISTIC, x, y) for x, y, _ in curves]
    midpoints = [math.log(fit.parameter("EC50")) for _, _, fit in curves]
    start = [sum(midpoints) / len(midpoints)]
    lower = [-np.inf]
    for problem, (_, _, fit) in zip(problems, curves, strict=True):
        bottom, top = fit.parameter("Bottom"), fit.parameter("Top")
        start.extend(
            [bottom / problem.y_scale, (top - bottom) / problem.y_scale, fit.parameter("Hill")]
        )
        lower.extend([-np.inf, 0, -np.inf])
    scale = max(problem.y_scale for problem in problems)

    def residuals(p: Vector) -> Vector:
        return np.concatenate(
            [
                problem.residuals(p[[i, i + 1, 0, i + 2]]) * (problem.y_scale / scale)
                for i, problem in zip(range(1, len(p), 3), problems, strict=True)
            ]
        )

    _, residual, jacobian = _solve(
        residuals, np.asarray(start), np.asarray(lower), np.full(len(start), np.inf)
    )
    if np.linalg.matrix_rank(jacobian) < len(start):
        raise PreparationError("fit-parameter-boundary", "The fit parameters cannot be identified.")
    return (math.sqrt(float(residual @ residual)) * scale) ** 2
