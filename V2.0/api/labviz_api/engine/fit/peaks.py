"""Peaks of one curve: found by their prominence, fitted together with the baseline under them.

The baseline is fitted at the same time as the peaks. Subtracted beforehand it takes the tails of
the peaks with it, and the areas come out too small while the picture looks right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import NDArray

from ...cancellation import checkpoint
from ...refusals import PreparationError
from ...scientific_imports import scientific_module
from .numeric import require_finite_pairs

if TYPE_CHECKING:
    from scipy import ndimage, optimize, signal
else:
    ndimage = scientific_module("scipy.ndimage")
    optimize = scientific_module("scipy.optimize")
    signal = scientific_module("scipy.signal")

Shape = Literal["gaussian", "lorentzian", "pseudo_voigt"]
Baseline = Literal["constant", "line", "curve"]
Vector = NDArray[np.float64]

MAX_PEAKS = 20
MAX_POINTS = 20_000
LN2 = math.log(2)
#: Area of a peak of height 1 and full width at half maximum 1.
GAUSSIAN_AREA = math.sqrt(math.pi / (4 * LN2))
LORENTZIAN_AREA = math.pi / 2
#: The share of the Lorentzian in the shapes that do not fit it.
FIXED_MIXTURE = {"gaussian": 0.0, "lorentzian": 1.0}
#: Height, centre and width of a peak, and its mixture where that is fitted.
SIZE = {"gaussian": 3, "lorentzian": 3, "pseudo_voigt": 4}
#: The degrees a curved baseline is chosen from, each fit beginning where the best one ended.
CURVE_DEGREES = (1, 2, 3, 4, 5)
#: What one more peak, or one more degree, has to improve the AIC by.
AIC_MARGIN = 10.0
# How far from its place, as a share of the range of x, a narrow peak may end: a hand is not exact.
STRAY = 0.05
#: A maximum is a peak when it stands out by more than noise alone reaches from its lowest to its
#: highest value, with this many standard deviations to spare,
PROMINENCE_SPARE = 1.5
#: and by this part of the range of the data.
PROMINENCE_FLOOR = 0.02
#: What decides between fits needs no more points than this, and this many over the width of a peak.
DECIDING_POINTS = 1500
DECIDING_PER_WIDTH = 12
DECIDING_TOLERANCE = 1e-8
DECIDING_ROUNDS = 50
#: Residuals have a pattern from this many standard errors of the ratio of Durbin and Watson.
PATTERN_ERRORS = 5
EVEN_POINTS = 401
POINTS_PER_PEAK = 61


class Estimate(NamedTuple):
    value: float
    se: float


@dataclass(frozen=True)
class Peak:
    #: Where the peak was looked for: the maximum that was found, or the place that was given.
    position: float
    centre: Estimate
    #: Full width at half maximum.
    width: Estimate
    height: Estimate
    area: Estimate
    #: The share of the Lorentzian; its error is 0 where the shape or a bound fixes it.
    mixture: Estimate


@dataclass(frozen=True)
class PeakFit:
    peaks: list[Peak]
    degree: int
    n: int
    df: int
    rss: float
    #: Whether neighbouring residuals are alike: the baseline or the shape does not suit the data,
    #: or the readings were smoothed, and the errors are larger than stated.
    patterned: bool
    #: The fit at each observation.
    fitted: Vector
    #: Places to draw at, with the baseline there and each peak standing on nothing.
    x: Vector
    baseline: Vector
    curves: list[Vector]


@dataclass(frozen=True)
class Solution:
    parameters: Vector
    covariance: Vector
    rss: float
    fitted: Vector
    #: The number of fitted parameters.
    free: int

    def aic(self, scale: float) -> float:
        n = len(self.fitted)
        # Data without noise leave rounding errors only, whose logarithm would decide nothing.
        floor = n * (1e-12 * scale) ** 2
        return n * math.log(max(self.rss, floor)) + 2 * self.free


def _polynomials(x: Vector, degree: int) -> Vector:
    """The columns of a baseline of this degree, for x from -1 to 1."""
    return np.asarray(chebyshev.chebvander(x, degree), dtype=np.float64)


def _unit_peak(x: Vector, centre: float, width: float) -> tuple[Vector, Vector, Vector]:
    """The place in widths from the centre, and both shapes there."""
    u = (x - centre) / width
    return u, np.exp(-4 * LN2 * u * u), 1 / (1 + 4 * u * u)


def _split(shape: Shape, parameters: Vector, count: int) -> tuple[Vector, Vector]:
    """One row of height, centre, width and mixture for each peak; and the baseline."""
    size = SIZE[shape]
    rows = parameters[: count * size].reshape(count, size)
    if size == 3:
        rows = np.column_stack([rows, np.full(count, FIXED_MIXTURE[shape])])
    return rows, parameters[count * size :]


def _model(
    shape: Shape, x: Vector, design: Vector, parameters: Vector, count: int
) -> tuple[Vector, Vector]:
    """The curve and its derivatives."""
    size = SIZE[shape]
    rows, baseline = _split(shape, parameters, count)
    slopes = np.empty((len(x), len(parameters)))
    slopes[:, count * size :] = design
    total = design @ baseline
    for at, (height, centre, width, mixture) in zip(
        range(0, count * size, size), rows, strict=True
    ):
        u, gaussian, lorentzian = _unit_peak(x, centre, width)
        unit = mixture * lorentzian + (1 - mixture) * gaussian
        slope = -8 * u * (mixture * lorentzian**2 + (1 - mixture) * LN2 * gaussian)
        slopes[:, at] = unit
        slopes[:, at + 1] = -height * slope / width
        slopes[:, at + 2] = -height * slope * u / width
        if size == 4:
            slopes[:, at + 3] = height * (lorentzian - gaussian)
        total = total + height * unit
    return total, slopes


def solve(
    shape: Shape, x: Vector, y: Vector, design: Vector, start: Vector, *, deciding: bool = False
) -> Solution:
    """Least squares over the peaks of ``start`` and the columns of ``design`` under them.

    A fit that only decides between others may stop early; the numbers never come from it.
    """
    size = SIZE[shape]
    count = (len(start) - design.shape[1]) // size
    if len(x) <= len(start):
        raise PreparationError(
            "fit-too-few", "The fit needs more observations and distinct x values."
        )
    tolerance, rounds = (DECIDING_TOLERANCE, DECIDING_ROUNDS) if deciding else (1e-12, 200)
    span = float(np.ptp(x))
    lower = np.full(len(start), -np.inf)
    upper = np.full(len(start), np.inf)
    for at in range(0, count * size, size):
        lower[at : at + 3] = [0, x.min(), span * 1e-6]
        upper[at + 1 : at + 3] = [x.max(), 2 * span]
        if size == 4:
            lower[at + 3], upper[at + 3] = 0, 1
    free = np.ones(len(start), dtype=bool)
    parameters = start.copy()

    def at_free(values: Vector) -> Vector:
        full = parameters.copy()
        full[free] = values
        return full

    def residuals(values: Vector) -> Vector:
        checkpoint()
        return _model(shape, x, design, at_free(values), count)[0] - y

    def jacobian(values: Vector) -> Vector:
        return _model(shape, x, design, at_free(values), count)[1][:, free]

    # A mixture that ends at 0 or 1 is a plain shape: it is held there and the rest fitted again.
    for _ in range(count + 1):
        try:
            solved = optimize.least_squares(
                residuals,
                parameters[free],
                jac=jacobian,
                bounds=(lower[free], upper[free]),
                x_scale="jac",
                max_nfev=rounds,
                ftol=tolerance,
                xtol=tolerance,
                gtol=tolerance,
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise PreparationError(
                "fit-nonconvergent", "The nonlinear fit did not converge."
            ) from exc
        if not (solved.success or deciding) or not np.all(np.isfinite(solved.fun)):
            raise PreparationError("fit-nonconvergent", "The nonlinear fit did not converge.")
        parameters = at_free(solved.x)
        if size == 3:
            break
        mixtures = np.arange(3, count * size, size)
        edges = [i for i in mixtures if free[i] and not 1e-5 < parameters[i] < 1 - 1e-5]
        if not edges:
            break
        parameters[edges] = np.round(parameters[edges])
        free[edges] = False

    total, slopes = _model(shape, x, design, parameters, count)
    slopes = slopes[:, free]
    norms = np.linalg.norm(slopes, axis=0)
    norms[norms == 0] = 1
    left, singular, right = np.linalg.svd(slopes / norms, full_matrices=False)
    if len(singular) and singular[-1] <= singular[0] * 1e-9:
        raise PreparationError("fit-parameter-boundary", "The fit parameters cannot be identified.")
    # One undamped step ends closer to the minimum than the tolerance of the search.
    step = at_free(parameters[free] + (right.T @ ((left.T @ (y - total)) / singular)) / norms)
    if np.all(step >= lower) and np.all(step <= upper):
        nearer = _model(shape, x, design, step, count)[0]
        if np.sum((nearer - y) ** 2) <= np.sum((total - y) ** 2):
            parameters, total = step, nearer
    rss = float(np.sum((total - y) ** 2))
    root = (right.T / singular) / norms[:, None]
    covariance = np.zeros((len(start), len(start)))
    covariance[np.ix_(free, free)] = root @ root.T * rss / (len(x) - int(free.sum()))
    return Solution(parameters, covariance, rss, total, int(free.sum()))


def estimates(shape: Shape, solution: Solution, count: int) -> list[dict[str, Estimate]]:
    """Every peak with its area, in the units the solution is in."""
    size = SIZE[shape]
    found = []
    for index, (height, centre, width, mixture) in enumerate(
        _split(shape, solution.parameters, count)[0]
    ):
        at = index * size
        unit = mixture * LORENTZIAN_AREA + (1 - mixture) * GAUSSIAN_AREA
        gradient = np.array(
            [width * unit, 0, height * unit, height * width * (LORENTZIAN_AREA - GAUSSIAN_AREA)]
        )[:size]
        block = solution.covariance[at : at + size, at : at + size]
        errors = np.sqrt(np.diag(block))
        found.append(
            {
                "height": Estimate(float(height), float(errors[0])),
                "centre": Estimate(float(centre), float(errors[1])),
                "width": Estimate(float(width), float(errors[2])),
                "mixture": Estimate(float(mixture), float(errors[3]) if size == 4 else 0.0),
                "area": Estimate(
                    float(height * width * unit), math.sqrt(max(0.0, gradient @ block @ gradient))
                ),
            }
        )
    return found


def find_peaks(y: Vector) -> list[int]:
    """The places of the maxima that stand out of the noise, from narrow to wide.

    ``y`` is in the order of x. A prominence does not ask for a baseline: a slope or a wave under
    the peaks is no maximum of its own unless it is about as narrow as a tenth of the data. The
    smoothing is Gaussian because that alone never makes a maximum which was not there before.
    """
    if len(y) < 5:
        return []
    bends = np.diff(y, 2)
    noise = 1.4826 * float(np.median(np.abs(bends - np.median(bends)))) / math.sqrt(6)
    # One or two readings that stand alone, as a cosmic ray leaves them, are no peak: the median
    # of five takes them out. The fit still has them.
    y = ndimage.median_filter(y, 5, mode="nearest")
    kept: list[int] = []
    sigma = 1.0
    while sigma <= max(1.0, len(y) / 30):
        smooth = ndimage.gaussian_filter1d(y, sigma, mode="reflect")
        # What is left of white noise by a Gaussian of this width.
        left_over = noise / math.sqrt(2 * sigma * math.sqrt(math.pi))
        reach = 2 * math.sqrt(2 * math.log(len(y) / sigma)) + PROMINENCE_SPARE
        least = max(reach * left_over, PROMINENCE_FLOOR * float(np.ptp(y)))
        found, _ = signal.find_peaks(smooth, prominence=least)
        _, _, left, right = signal.peak_widths(smooth, found, rel_height=0.5)
        # A narrower smoothing places a peak better, so what it found stays.
        kept += [
            int(peak)
            for peak, low, high in zip(found, left, right, strict=True)
            if not any(low <= other <= high for other in kept)
        ]
        sigma *= 2
    return sorted(kept)


def _fewer_points(x: Vector, y: Vector, width: float) -> tuple[Vector, Vector]:
    """Means of neighbours, few enough to try fits on and close enough for a peak of ``width``.

    They only choose between fits; the numbers come from a fit to every observation.
    """
    spacing = 2 / len(x)
    together = min(len(x) // DECIDING_POINTS, int(width / DECIDING_PER_WIDTH / spacing))
    if together < 2:
        return x, y
    starts = np.arange(0, len(x), together)
    sizes = np.diff(np.r_[starts, len(x)])
    return np.add.reduceat(x, starts) / sizes, np.add.reduceat(y, starts) / sizes


def _widths(x: Vector, y: Vector, centres: Vector) -> list[float]:
    """How wide the curve is at each centre, as far as its neighbours let it be seen."""
    window = min(len(x) - 1 + len(x) % 2, max(5, len(x) // 200 * 2 + 1))
    smooth = signal.savgol_filter(y, window, 2) if window > 2 else y
    span = float(np.ptp(x))
    widths = []
    for centre in centres:
        at = int(np.argmin(np.abs(x - centre)))
        others = np.abs(centres[centres != centre] - centre)
        reach = min(span / 4, float(others.min()) if len(others) else span / 4)
        near = np.abs(x - centre) <= 2 * reach
        half = (smooth[at] + smooth[near].min()) / 2
        sides = [
            abs(float(x[side][below[0]]) - centre)
            for side in (slice(at, None), slice(at, None, -1))
            if len(below := np.flatnonzero(smooth[side] < half))
        ]
        widths.append(max(span * 1e-4, min([2 * side for side in sides] + [1.5 * reach])))
    return widths


def _start(shape: Shape, x: Vector, y: Vector, design: Vector, centres: Vector) -> Vector:
    """Widths read off the curve, then the heights and the baseline that suit them best."""
    widths = _widths(x, y, centres)
    mixture = FIXED_MIXTURE.get(shape, 0.5)
    columns = [design]
    for centre, width in zip(centres, widths, strict=True):
        _, gaussian, lorentzian = _unit_peak(x, centre, width)
        columns.append((mixture * lorentzian + (1 - mixture) * gaussian)[:, None])
    matrix = np.hstack(columns)
    under = design.shape[1]
    lower = np.r_[np.full(under, -np.inf), np.zeros(len(centres))]
    linear = optimize.lsq_linear(matrix, y, bounds=(lower, np.inf)).x
    least = 1e-3 * float(np.ptp(y))
    rows = [
        [max(least, height), centre, width, mixture][: SIZE[shape]]
        for height, centre, width in zip(linear[under:], centres, widths, strict=True)
    ]
    return np.asarray(np.r_[np.array(rows).ravel(), linear[:under]], dtype=np.float64)


def _indistinct(
    shape: Shape, x: Vector, y: Vector, design: Vector, solution: Solution, count: int
) -> int | None:
    """A peak without which the data are explained as well."""
    size = SIZE[shape]
    rows, baseline = _split(shape, solution.parameters, count)
    found = estimates(shape, solution, count)
    scale = float(np.ptp(y))
    strengths = [
        math.inf if row["height"].se == 0 else (row["height"].value / row["height"].se) ** 2
        for row in found
    ]
    weakest = int(np.argmin(strengths))
    if strengths[weakest] <= 2 * size + AIC_MARGIN:
        return weakest
    order = np.argsort(rows[:, 1])
    for first, second in zip(order, order[1:], strict=False):
        if rows[second, 1] - rows[first, 1] > max(rows[first, 2], rows[second, 2]):
            continue
        smaller, larger = sorted((int(first), int(second)), key=lambda i: found[i]["area"].value)
        merged = rows.copy()
        pair = rows[[smaller, larger]]
        areas = np.array([found[smaller]["area"].value, found[larger]["area"].value])
        merged[larger, 1] = areas @ pair[:, 1] / areas.sum()
        merged[larger, 2] = pair[:, 2].max() + (rows[second, 1] - rows[first, 1]) / 2
        merged[larger, 0] = pair[:, 0].max()
        if size == 4:
            merged[larger, 3] = 0.5
        start = np.r_[np.delete(merged, smaller, axis=0)[:, :size].ravel(), baseline]
        try:
            fewer = solve(shape, x, y, design, start, deciding=True)
        except PreparationError:
            continue
        if fewer.aic(scale) <= solution.aic(scale) + AIC_MARGIN:
            return smaller
    return None


def _best(shape: Shape, x: Vector, y: Vector, baseline: Baseline, centres: Vector) -> Solution:
    """The fit on the asked baseline; a curved one is as stiff as the data allow."""
    degrees = {"constant": (0,), "line": (1,), "curve": CURVE_DEGREES}[baseline]
    design = _polynomials(x, degrees[0])
    best = solve(shape, x, y, design, _start(shape, x, y, design, centres), deciding=True)
    scale = float(np.ptp(y))
    peaks = len(best.parameters) - len(design[0])
    for degree in degrees[1:]:
        more = np.zeros(peaks + degree + 1)
        more[: len(best.parameters)] = best.parameters
        try:
            tried = solve(shape, x, y, _polynomials(x, degree), more, deciding=True)
        except PreparationError:
            continue
        if tried.aic(scale) < best.aic(scale) - AIC_MARGIN:
            best = tried
    return best


def fit_peaks(
    x: list[float],
    y: list[float],
    shape: Shape,
    baseline: Baseline,
    positions: list[float] | None = None,
) -> PeakFit:
    """Fit the peaks at ``positions``, or those that are found when none are given."""
    checkpoint()
    require_finite_pairs(x, y)
    if len(x) > MAX_POINTS:
        raise PreparationError(
            "peaks-many-points",
            f"Peaks are fitted to at most {MAX_POINTS} points; this curve has {len(x)}.",
            n=len(x),
            limit=MAX_POINTS,
        )
    raw_x, raw_y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(set(x)) < 5:
        raise PreparationError(
            "fit-too-few", "The fit needs more observations and distinct x values."
        )
    low, high = float(raw_x.min()), float(raw_x.max())
    middle, half = (low + high) / 2, (high - low) / 2
    level, scale = float(np.median(raw_y)), float(np.ptp(raw_y))
    if scale <= 1e-10 * float(np.abs(raw_y).max()):
        raise PreparationError("fit-parameter-boundary", "The response is effectively constant.")
    order = np.argsort(raw_x, kind="stable")
    u, v = ((raw_x - middle) / half)[order], ((raw_y - level) / scale)[order]
    if positions is None:
        # Readings at the same x are one place of the curve.
        places, inverse, counts = np.unique(u, return_inverse=True, return_counts=True)
        centres = places[find_peaks(np.bincount(inverse, weights=v) / counts)]
    else:
        for position in positions:
            if not low <= position <= high:
                raise PreparationError(
                    "peaks-outside",
                    f"A peak at {position:g} is outside the data ({low:g} to {high:g}).",
                    x=f"{position:.6g}",
                    low=f"{low:.6g}",
                    high=f"{high:.6g}",
                )
        centres = (np.asarray(positions, dtype=float) - middle) / half
    if len(centres) > MAX_PEAKS:
        raise PreparationError(
            "peaks-many",
            f"At most {MAX_PEAKS} peaks are fitted together; here there are {len(centres)}.",
            n=len(centres),
            limit=MAX_PEAKS,
        )
    size, count = SIZE[shape], len(centres)
    few_u, few_v = _fewer_points(u, v, min(_widths(u, v, centres), default=1.0))
    solution = _best(shape, few_u, few_v, baseline, centres)
    degree = len(solution.parameters) - count * size - 1
    # What was found stands out of the noise; a peak that somebody asked for may not be there.
    if positions:
        design = _polynomials(few_u, degree)
        for place, start, row in zip(
            positions, centres, _split(shape, solution.parameters, count)[0], strict=True
        ):
            if abs(row[1] - start) > max(row[2], 2 * STRAY):
                to = f"{row[1] * half + middle:.6g}"
                raise PreparationError(
                    "peaks-strayed",
                    f"The fit moves the peak at {place:g} to {to}, away from its place.",
                    x=f"{place:.6g}",
                    to=to,
                )
        lost = _indistinct(shape, few_u, few_v, design, solution, count)
        if lost is not None:
            place = positions[lost]
            raise PreparationError(
                "peaks-indistinct",
                f"The data do not show a peak of its own at {place:g}.",
                x=f"{place:.6g}",
            )
    begin = solution.parameters
    if size == 4:
        # A mixture that was held at its bound is free again with all the data.
        begin[3 : count * size : size] = np.clip(begin[3 : count * size : size], 0.01, 0.99)
    solution = solve(shape, u, v, _polynomials(u, degree), begin)
    units = {"height": scale, "centre": half, "width": half, "mixture": 1.0, "area": scale * half}
    peaks = []
    for centre, row in zip(centres, estimates(shape, solution, count), strict=True):
        scaled = {
            name: Estimate(
                value.value * units[name] + (middle if name == "centre" else 0),
                value.se * units[name],
            )
            for name, value in row.items()
        }
        peaks.append(Peak(position=float(centre * half + middle), **scaled))
    # Every peak is drawn with points of its own, however narrow it is in the whole range.
    grid = [np.linspace(-1, 1, EVEN_POINTS)]
    rows, coefficients = _split(shape, solution.parameters, count)
    for _, centre, width, _ in rows:
        grid.append(centre + width * np.linspace(-3, 3, POINTS_PER_PEAK))
    drawn = np.unique(np.concatenate(grid))
    drawn = drawn[(drawn >= -1) & (drawn <= 1)]
    curves = []
    for height, centre, width, mixture in rows:
        _, gaussian, lorentzian = _unit_peak(drawn, centre, width)
        curves.append(height * scale * (mixture * lorentzian + (1 - mixture) * gaussian))
    residuals = v - solution.fitted
    # Durbin and Watson's ratio: about 2, give or take 2 / sqrt(n), when neighbours are unrelated.
    ratio = float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals**2)) if solution.rss else 2.0
    fitted = np.empty(len(u))
    fitted[order] = solution.fitted * scale + level
    ends = drawn * half + middle
    ends[[0, -1]] = low, high
    # Peaks are numbered from left to right, whatever the order they were given in.
    left_to_right = sorted(range(count), key=lambda index: peaks[index].centre.value)
    return PeakFit(
        peaks=[peaks[index] for index in left_to_right],
        degree=degree,
        n=len(u),
        df=len(u) - solution.free,
        rss=solution.rss * scale**2,
        patterned=ratio < 2 - PATTERN_ERRORS * 2 / math.sqrt(len(u)),
        fitted=fitted,
        x=ends,
        baseline=_polynomials(drawn, degree) @ coefficients * scale + level,
        curves=[curves[index] for index in left_to_right],
    )
