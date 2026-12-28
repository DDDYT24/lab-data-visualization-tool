"""Straight lines, polynomials, logarithmic and power curves by least squares, with their bands."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ...scientific_imports import scientific_module
from .nonlinear import CURVE_POINTS, Parameter, Vector, solve
from .numeric import require_finite_pairs

if TYPE_CHECKING:
    from scipy import stats
else:
    stats = scientific_module("scipy.stats")

LineModel = Literal["linear", "quadratic", "cubic", "logarithmic", "power"]
LINE_MODELS: tuple[LineModel, ...] = get_args(LineModel)
Band = Literal["mean", "prediction"]
METHOD = "least-squares-lines-v1"
DEGREES = {"linear": 1, "quadratic": 2, "cubic": 3}
NAMES = {
    "linear": ("Intercept", "Slope"),
    "quadratic": ("B0", "B1", "B2"),
    "cubic": ("B0", "B1", "B2", "B3"),
    "logarithmic": ("a", "b"),
    "power": ("a", "b"),
}
#: What the names stand for.
EQUATIONS = {
    "linear": "y = Intercept + Slope·x",
    "quadratic": "y = B0 + B1·x + B2·x²",
    "cubic": "y = B0 + B1·x + B2·x² + B3·x³",
    "logarithmic": "y = a + b·ln x",
    "power": "y = a·x^b",
}


def equation(model: LineModel, values: dict[str, float], x: list[float], y: list[float]) -> str:
    """The equation with its numbers, as it is written beside the curve through x and y.

    Four digits, or as many as it takes to draw that curve again within a hundredth of its height:
    the powers of a year cancel each other out, and rounded they do not.
    """
    given = [values[name] for name in NAMES[model]]
    near = (max(y) - min(y)) / 100 or max(map(abs, y)) / 1000
    for digits in range(4, 17):
        rounded = [float(f"{value:.{digits}g}") for value in given]
        drawn = _drawn(model, rounded, np.asarray(x))
        if np.max(np.abs(drawn - np.asarray(y))) <= near:
            break

    def number(value: float) -> str:
        mantissa, _, power = f"{abs(value):.{digits}g}".partition("e")
        return f"{mantissa}·10^{int(power)}" if power else mantissa

    first, *others = given
    minus = "−" if first < 0 else ""
    if model == "power":
        (exponent,) = others
        return f"y = {minus}{number(first)}·x^{'−' if exponent < 0 else ''}{number(exponent)}"
    variables = ("·ln x",) if model == "logarithmic" else ("x", "x²", "x³")
    terms = [
        f" {'−' if value < 0 else '+'} {number(value)}{variable}"
        for value, variable in zip(others, variables, strict=False)
    ]
    return f"y = {minus}{number(first)}{''.join(terms)}"


def _drawn(model: LineModel, values: list[float], x: Vector) -> Vector:
    if model == "power":
        return np.asarray(values[0] * x ** values[1])
    return np.asarray(
        np.polynomial.polynomial.polyval(np.log(x) if model == "logarithmic" else x, values)
    )


@dataclass(frozen=True)
class Line:
    parameters: list[Parameter]
    #: Of the squares as they were weighed.
    rss: float
    n: int
    df: int
    #: Absent where all y are the same.
    r2: float | None
    x: list[float]
    y: list[float]
    lower: list[float]
    upper: list[float]


@dataclass(frozen=True)
class Solved:
    """A fit in scaled units: what it predicts and how that changes with its parameters."""

    values: Callable[[Vector], Vector]
    gradient: Callable[[Vector], Vector]
    #: The reported parameters, and how each changes with those of the fit.
    reported: Vector
    change: Vector


def _polynomial(degree: int, x: Vector, y: Vector, pull: Vector) -> Solved:
    centre = float(np.mean(x))
    reach = float(np.max(np.abs(x - centre)))

    def gradient(at: Vector) -> Vector:
        return np.vander((at - centre) / reach, degree + 1, increasing=True)

    found = np.linalg.lstsq(gradient(x) * pull[:, None], y * pull, rcond=None)[0]
    # ((x - centre) / reach)^k multiplied out, in powers of x.
    change = np.zeros((degree + 1, degree + 1))
    for power in range(degree + 1):
        for term in range(power + 1):
            change[term, power] = (
                math.comb(power, term) * (-centre) ** (power - term) / reach**power
            )
    return Solved(lambda at: gradient(at) @ found, gradient, change @ found, change)


def _power(x: Vector, y: Vector, pull: Vector) -> Solved:
    middle = math.exp(float(np.mean(np.log(x))))
    ratio = np.log(x / middle)
    side = 1.0 if float(np.sum(y)) >= 0 else -1.0
    known = side * y > 0
    exponent, height = (
        np.polyfit(ratio[known], np.log(side * y[known]), 1)
        if len(set(ratio[known])) > 1
        else (1.0, 0.0)
    )
    start = np.asarray([side * math.exp(height), exponent])

    def values(p: Vector, at: Vector) -> Vector:
        return np.asarray(p[0] * np.exp(p[1] * np.log(at / middle)), dtype=np.float64)

    unbounded = np.full(2, np.inf)
    with np.errstate(over="ignore", invalid="ignore"):
        found, _, _ = solve(lambda p: (values(p, x) - y) * pull, start, -unbounded, unbounded)
        a = found[0] * middle ** -found[1]
    if not math.isfinite(a):
        raise PreparationError("fit-nonconvergent", "The nonlinear fit did not converge.")
    return Solved(
        lambda at: values(found, at),
        lambda at: np.column_stack(
            [values(np.asarray([1.0, found[1]]), at), values(found, at) * np.log(at / middle)]
        ),
        np.asarray([a, found[1]]),
        np.asarray([[middle ** -found[1], -a * math.log(middle)], [0.0, 1.0]]),
    )


def fit_line(
    model: LineModel,
    x: list[float],
    y: list[float],
    confidence: float,
    band: Band | None,
    errors: list[float] | None = None,
) -> Line:
    """The curve through the points, each weighed by 1 / error² where errors are given.

    Only the ratios of the errors count: the scatter around the curve says how large they are.
    """
    checkpoint()
    require_finite_pairs(x, y)
    names = NAMES[model]
    n, df = len(x), len(x) - len(names)
    if df < 1 or len(set(x)) < len(names):
        raise PreparationError(
            "fit-too-few", "The fit needs more observations and distinct x values."
        )
    given = np.asarray(x, dtype=np.float64)
    if model in ("logarithmic", "power") and given.min() <= 0:
        raise PreparationError("fit-x-positive", "Use x values above zero for this model.")
    y_scale = max(map(abs, y)) or 1.0
    response = np.asarray(y, dtype=np.float64) / y_scale
    # The root of the weight of each point, 1 for the most certain one.
    pull, unit = np.ones(n), y_scale
    if errors is not None:
        least = min(errors)
        if least <= y_scale * 1e-150:
            raise PreparationError(
                "fit-weight-error", "Weights need an error above zero for every mean."
            )
        pull, unit = least / np.asarray(errors, dtype=np.float64), y_scale / least
    carried = np.log(given) if model == "logarithmic" else given
    solved = (
        _power(carried, response, pull)
        if model == "power"
        else _polynomial(DEGREES.get(model, 1), carried, response, pull)
    )
    left, singular, right = np.linalg.svd(
        solved.gradient(carried) * pull[:, None], full_matrices=False
    )
    if singular[-1] <= singular[0] * n * np.finfo(float).eps:
        raise PreparationError("fit-parameter-boundary", "The fit parameters cannot be identified.")
    residuals = (response - solved.values(carried)) * pull
    scaled_rss = float(residuals @ residuals)
    middle = np.average(response, weights=pull**2)
    spread = float(np.sum(((response - middle) * pull) ** 2))
    deviation = math.sqrt(scaled_rss / df)
    critical = float(stats.t.ppf((1 + confidence) / 2, df))

    def spreads(gradient: Vector) -> Vector:
        return np.asarray(np.linalg.norm(gradient @ right.T / singular, axis=1) * deviation)

    # The exponent of a power curve has no unit of y.
    units = np.asarray([1.0 if model == "power" and i else y_scale for i in range(len(names))])
    rows = [
        Parameter(
            name=name,
            estimate=float(estimate),
            se=float(se),
            lower=float(estimate - critical * se),
            upper=float(estimate + critical * se),
        )
        for name, estimate, se in zip(
            names, solved.reported * units, spreads(solved.change) * units, strict=True
        )
    ]
    grid = np.linspace(given.min(), given.max(), CURVE_POINTS)
    if model in ("logarithmic", "power"):
        # Doses span decades, and these curves bend most where x is small.
        grid = np.union1d(grid, np.geomspace(given.min(), given.max(), CURVE_POINTS)[1:-1])
    at = np.log(grid) if model == "logarithmic" else grid
    curve = solved.values(at)
    lower = upper = np.empty(0)
    if band is not None:
        half = spreads(solved.gradient(at))
        if band == "prediction":
            half = np.hypot(half, deviation)
        lower, upper = (curve - critical * half) * y_scale, (curve + critical * half) * y_scale
    return Line(
        rows[::-1] if model == "linear" else rows,
        (math.sqrt(scaled_rss) * unit) ** 2,
        n,
        df,
        1 - scaled_rss / spread if spread > 0 else None,
        grid.tolist(),
        (curve * y_scale).tolist(),
        lower.tolist(),
        upper.tolist(),
    )
