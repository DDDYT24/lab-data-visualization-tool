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
#: Why a peak is no peak of these data.
Lost = Literal["peaks-indistinct", "peaks-outside"]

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
#: How far from its place, as a share of the range of x, a narrow peak may end: a hand is not exact.
STRAY = 0.05
#: How far inside the data a place can be when its peak has its top beyond them.
FLANK = 0.5
#: An area is told from none when it is this many times its standard error.
AREA_ERRORS = 2
#: Residuals below this part of the range of the data cannot be seen, whatever their pattern.
INVISIBLE = 1e-5
#: In data without noise the fits differ by rounding alone, which is below this part of the range.
ROUNDING = 1e-9
#: A maximum is a peak when it stands out by more than noise alone reaches from its lowest to its
#: highest value, with this many standard deviations to spare,
PROMINENCE_SPARE = 1.5
#: and by this part of the range of the data.
PROMINENCE_FLOOR = 0.02
#: A peak that is added to a fit has a top of its own in the fitted curve, of this part of the
#: range at least: a shoulder may only say that the peak it leans on has another shape.
OWN_TOP = 0.01
#: The data come down beside every top by this many standard errors too: a few peaks and a curved
#: baseline also follow a step or a flat top, with tops and valleys that are in the fit alone.
VALLEY_ERRORS = 2
#: So many are added at most, and so many tried for each: those that the rest of the fit asks for.
ADDED = 2
TRIED = 2
#: What they leave of the squares: a clear peak that was missed takes nearly all of them away, while
#: many narrow peaks that follow smoothed noise leave more.
LEFT_OVER = 0.25
#: Readings were smoothed before when their differences of this order grow by this factor from
#: neighbours to every second one. White noise does not grow, a moving average does by 1.4.
SMOOTHED_ORDER = 4
SMOOTHED_FACTOR = 1.25
#: The noise a smoothing left is seen where the curve is quietest, over these many times its width,
#: where the data have parts enough that one of them holds no peak.
QUIET_LAGS = (3, 6, 12)
QUIET_PARTS = (8, 16)
QUIET_SHARE = 0.1
#: Where peaks stand side by side no part is quiet: what reaches this part of the range is a peak.
QUIET_MOST = 0.25
#: The quietest parts of noise alone are this much quieter than all of it.
QUIET_FACTOR = 1.25
#: What decides between fits needs no more points than this: a peak has this many over its width,
#: and away from it they lie apart by this part of the distance.
DECIDING_POINTS = 1500
DECIDING_PER_WIDTH = 12
DECIDING_PER_DISTANCE = 6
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


class Unidentified(PreparationError):
    """Two parameters do the same to the curve; ``peak`` is the one they belong to."""

    def __init__(self, peak: int | None) -> None:
        super().__init__("fit-parameter-boundary", "The fit parameters cannot be identified.")
        self.peak = peak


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


def _blamed(
    direction: Vector, free: Vector, parameters: Vector, count: int, size: int
) -> int | None:
    """The peak that a direction without effect on the curve belongs to, the lower one of two."""
    if not count:
        return None
    full = np.zeros(len(parameters))
    full[free] = direction
    share = np.sum(full[: count * size].reshape(count, size) ** 2, axis=1)
    alike = np.flatnonzero(share >= share.max() / 4)
    return int(alike[np.argmin(parameters[alike * size])])


def solve(
    shape: Shape,
    x: Vector,
    y: Vector,
    design: Vector,
    start: Vector,
    weight: Vector | None = None,
) -> Solution:
    """Least squares over the peaks of ``start`` and the columns of ``design`` under them.

    A fit with weights only decides between others and may stop early; the numbers never come
    from it.
    """
    deciding = weight is not None
    scaled = np.ones(len(x)) if weight is None else weight
    size = SIZE[shape]
    count = (len(start) - design.shape[1]) // size
    if len(x) <= len(start):
        raise PreparationError(
            "fit-too-few", "The fit needs more observations and distinct x values."
        )
    tolerance, rounds = (DECIDING_TOLERANCE, DECIDING_ROUNDS) if deciding else (1e-10, 200)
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

    def curve(values: Vector) -> tuple[Vector, Vector]:
        total, slopes = _model(shape, x, design, values, count)
        return total, slopes * scaled[:, None]

    def at_free(values: Vector) -> Vector:
        full = parameters.copy()
        full[free] = values
        return full

    def residuals(values: Vector) -> Vector:
        checkpoint()
        return (curve(at_free(values))[0] - y) * scaled

    def jacobian(values: Vector) -> Vector:
        return curve(at_free(values))[1][:, free]

    used = 0
    # A mixture that ends at 0 or 1 is a plain shape: it is held there and the rest fitted again.
    for _ in range(count + 1):
        try:
            solved = optimize.least_squares(
                residuals,
                parameters[free],
                jac=jacobian,
                bounds=(lower[free], upper[free]),
                x_scale="jac",
                max_nfev=max(rounds - used, 10),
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
        used += solved.nfev
        parameters = at_free(solved.x)
        if size == 3:
            break
        mixtures = np.arange(3, count * size, size)
        edges = [i for i in mixtures if free[i] and not 1e-5 < parameters[i] < 1 - 1e-5]
        if not edges:
            break
        parameters[edges] = np.round(parameters[edges])
        free[edges] = False

    total, slopes = curve(parameters)
    # Undamped steps end closer to the minimum than the tolerance of the search.
    for polishing in range(1 if deciding else 4):
        slopes = slopes[:, free]
        norms = np.linalg.norm(slopes, axis=0)
        norms[norms == 0] = 1
        left, singular, right = np.linalg.svd(slopes / norms, full_matrices=False)
        if len(singular) and singular[-1] <= singular[0] * 1e-9:
            raise Unidentified(_blamed(right[-1], free, parameters, count, size))
        if polishing == 3:
            break
        checkpoint()
        change = (right.T @ ((left.T @ ((y - total) * scaled)) / singular)) / norms
        step = at_free(parameters[free] + change)
        if np.any(step < lower) or np.any(step > upper):
            break
        nearer, there = curve(step)
        if np.sum(((nearer - y) * scaled) ** 2) > np.sum(((total - y) * scaled) ** 2):
            break
        parameters, total, slopes = step, nearer, there
    rss = float(np.sum(((total - y) * scaled) ** 2))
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


def _spread(bends: Vector) -> float:
    """The standard deviation of the noise in second differences, which peaks do not sway."""
    return 1.4826 * float(np.median(np.abs(bends - np.median(bends)))) / math.sqrt(6)


def _smoothed(y: Vector) -> bool:
    """Whether the noise of neighbours is related. Peaks hardly show in differences this high."""
    near = far = y
    for _ in range(SMOOTHED_ORDER):
        near, far = np.diff(near), far[2:] - far[:-2]
    if not len(far):
        return False
    return bool(np.median(np.abs(far)) > SMOOTHED_FACTOR * np.median(np.abs(near)))


def _quiet_noise(smooth: Vector, sigma: float) -> float:
    """What noise a smoothing left, where the curve is quietest.

    Noise that an instrument has smoothed, or that drifts, is left by it in larger part than the
    noise from reading to reading lets expect.
    """
    seen = 0.0
    for lag in (int(times * sigma) for times in QUIET_LAGS):
        bends = smooth[2 * lag :] - 2 * smooth[lag:-lag] + smooth[: -2 * lag]
        parts = min(QUIET_PARTS[1], len(bends) // max(8, 2 * lag))
        if parts >= QUIET_PARTS[0]:
            spreads = [_spread(part) for part in np.array_split(bends, parts)]
            seen = max(seen, QUIET_FACTOR * float(np.quantile(spreads, QUIET_SHARE)))
    return seen


def find_peaks(y: Vector) -> list[int]:
    """The places of the maxima that stand out of the noise, from narrow to wide.

    ``y`` is in the order of x. A prominence does not ask for a baseline: a slope or a wave under
    the peaks is no maximum of its own unless it is about as narrow as a tenth of the data. The
    smoothing is Gaussian because that alone never makes a maximum which was not there before.
    """
    if len(y) < 5 or not np.ptp(y):
        return []
    # Rounded readings are often the same, and then their differences do not show the rounding.
    noise = max(_spread(np.diff(y, 2)), float(np.diff(np.unique(y)).min()) / 2)
    smoothed = _smoothed(y)
    # One or two readings that stand alone, as a cosmic ray leaves them, are no peak: the median
    # of five takes them out. The fit still has them.
    y = ndimage.median_filter(y, 5, mode="nearest")
    kept: list[int] = []
    sigma = 1.0
    while sigma <= max(1.0, len(y) / 30):
        smooth = ndimage.gaussian_filter1d(y, sigma, mode="reflect")
        # What is left of white noise by a Gaussian of this width.
        white = noise / math.sqrt(2 * sigma * math.sqrt(math.pi))
        reach = 2 * math.sqrt(2 * math.log(len(y) / sigma)) + PROMINENCE_SPARE
        across = float(np.ptp(y))
        # Among peaks that stand side by side no part is quiet, so this is not asked without need.
        quiet = min(reach * _quiet_noise(smooth, sigma), QUIET_MOST * across) if smoothed else 0.0
        least = max(reach * white, quiet, PROMINENCE_FLOOR * across)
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


def _fewer_points(
    x: Vector, y: Vector, centres: Vector, widths: list[float]
) -> tuple[Vector, Vector, Vector]:
    """Means of neighbours and their weights: few enough to try fits on, close where a peak is.

    They only choose between fits; the numbers come from a fit to every observation.
    """
    if len(x) <= DECIDING_POINTS:
        return x, y, np.ones(len(x))
    apart = np.full(len(x), 2 * DECIDING_PER_WIDTH / DECIDING_POINTS)
    for centre, width in zip(centres, widths, strict=True):
        near = np.abs(x - centre) / DECIDING_PER_DISTANCE
        apart = np.minimum(apart, np.maximum(width / DECIDING_PER_WIDTH, near))
    steps = np.minimum(1, np.diff(x, prepend=x[0]) / apart)
    starts = np.unique(np.floor(np.cumsum(steps)), return_index=True)[1]
    sizes = np.diff(np.r_[starts, len(x)])
    means = (np.add.reduceat(values, starts) / sizes for values in (x, y))
    return *means, np.sqrt(sizes)


def _widths(x: Vector, y: Vector, centres: Vector) -> list[float]:
    """How wide the curve is at each centre, as far as its neighbours let it be seen."""
    window = min(len(x) - 1 + len(x) % 2, max(5, len(x) // 200 * 2 + 1))
    windows = [window]
    while windows[-1] > 5:
        windows.append(max(5, windows[-1] // 4 * 2 + 1))
    smoothed = [signal.savgol_filter(y, window, 2) if window > 2 else y for window in windows]
    span = float(np.ptp(x))
    widths = []
    for centre in centres:
        at = int(np.argmin(np.abs(x - centre)))
        others = np.abs(centres[centres != centre] - centre)
        reach = min(span / 4, float(others.min()) if len(others) else span / 4)
        near = np.abs(x - centre) <= 2 * reach
        near[at] = True
        # The smoothing that is widest and still narrower than the peak shows its width best.
        for window, smooth in zip(windows, smoothed, strict=True):
            half = (smooth[at] + smooth[near].min()) / 2
            sides = [
                abs(float(x[side][below[0]]) - centre)
                for side in (slice(at, None), slice(at, None, -1))
                if len(below := np.flatnonzero(smooth[side] < half))
            ]
            width = min([2 * side for side in sides] + [1.5 * reach])
            if np.count_nonzero(np.abs(x - centre) <= width / 2) >= window:
                break
        widths.append(max(span * 1e-5, width))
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


def _patterned(residuals: Vector) -> bool:
    """Whether neighbours are related, by Durbin and Watson's ratio.

    It is about 2, give or take 2 / sqrt(n), when they are not. Residuals nobody sees are none."""
    n, rss = len(residuals), float(residuals @ residuals)
    if rss <= n * INVISIBLE**2:
        return False
    return float(np.sum(np.diff(residuals) ** 2)) / rss < 2 - PATTERN_ERRORS * 2 / math.sqrt(n)


def _shares(shape: Shape, x: Vector, residuals: Vector, weight: Vector, rows: Vector) -> Vector:
    """The variance of the residuals around each peak, as a share of that of the whole curve."""
    squares = weight * residuals**2
    whole = squares.sum() / len(x)
    shares = np.ones(len(rows))
    for index, (_, centre, width, _) in enumerate(rows):
        near = np.abs(x - centre) <= 1.5 * width
        if near.sum() > SIZE[shape]:
            shares[index] = min(1.0, squares[near].sum() / (near.sum() - SIZE[shape]) / whole)
    return shares


def _unshown(
    shape: Shape, solution: Solution, centres: Vector, shares: Vector | None = None
) -> tuple[int, Lost] | None:
    """A peak that the fit took to where the data show none, or whose size they leave open.

    ``shares`` are the parts of the variance that count for each peak."""
    found = estimates(shape, solution, len(centres))
    for index, (peak, centre) in enumerate(zip(found, centres, strict=True)):
        at, width = peak["centre"].value, peak["width"].value
        if abs(at) >= 1 - ROUNDING:
            # Only a place near the edge can be the flank of a peak beyond it.
            return index, "peaks-outside" if abs(at - centre) <= FLANK else "peaks-indistinct"
        if abs(at - centre) > max(width, 2 * STRAY) or width >= 2:
            return index, "peaks-indistinct"
        if peak["height"].value <= ROUNDING:
            return index, "peaks-indistinct"
        for other, start in zip(found, centres, strict=True):
            # It left its place for a peak that was there already, to share the shape of that one.
            beside, stayed = abs(at - other["centre"].value), abs(other["centre"].value - start)
            moved = abs(at - centre)
            if stayed < moved and moved > max(2 * beside, other["width"].value / 2):
                return index, "peaks-indistinct"
    if not found:
        return None

    def strength(peak: dict[str, Estimate], name: str) -> float:
        value, se = peak[name]
        return (value / se) ** 2 if se else math.inf

    # Leaving a peak out costs about this much of the fit, which has to be worth its parameters.
    heights = [strength(peak, "height") / (2 * SIZE[shape] + AIC_MARGIN) for peak in found]
    areas = [strength(peak, "area") / AREA_ERRORS**2 for peak in found]
    worth = np.minimum(heights, areas) / (1 if shares is None else np.maximum(shares, 1e-12))
    weakest = int(np.argmin(worth))
    return (weakest, "peaks-indistinct") if worth[weakest] <= 1 else None


def _double(
    shape: Shape, x: Vector, y: Vector, weight: Vector, design: Vector, solution: Solution
) -> int | None:
    """The smaller of two neighbours that one peak explains as well."""
    size = SIZE[shape]
    count = (len(solution.parameters) - design.shape[1]) // size
    rows, baseline = _split(shape, solution.parameters, count)
    found = estimates(shape, solution, count)
    scale = float(np.ptp(y))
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
            fewer = solve(shape, x, y, design, start, weight)
        except PreparationError:
            continue
        if fewer.aic(scale) <= solution.aic(scale) + AIC_MARGIN:
            return smaller
    return None


def _best(
    shape: Shape,
    x: Vector,
    y: Vector,
    weight: Vector,
    baseline: Baseline,
    centres: Vector,
    keep: bool,
) -> Solution:
    """The fit on the asked baseline; a curved one is as stiff as the data allow.

    To ``keep`` the peaks, no baseline is taken that bends until one of them is not shown."""
    degrees = {"constant": (0,), "line": (1,), "curve": CURVE_DEGREES}[baseline]
    design = _polynomials(x, degrees[0])
    best = solve(shape, x, y, design, _start(shape, x, y, design, centres), weight)
    scale = float(np.ptp(y))
    peaks = len(best.parameters) - len(design[0])
    for degree in degrees[1:]:
        more = np.zeros(peaks + degree + 1)
        more[: len(best.parameters)] = best.parameters
        try:
            tried = solve(shape, x, y, _polynomials(x, degree), more, weight)
        except PreparationError:
            continue
        if tried.aic(scale) < best.aic(scale) - AIC_MARGIN and not (
            keep and _unshown(shape, tried, centres) and not _unshown(shape, best, centres)
        ):
            best = tried
    return best


def _fit(
    shape: Shape,
    x: Vector,
    y: Vector,
    baseline: Baseline,
    centres: Vector,
    asked: bool,
    keep: bool = False,
) -> tuple[Solution, int] | tuple[int, Lost]:
    """The fit and the degree of its baseline; or a peak that the data do not show, and why."""
    size, count = SIZE[shape], len(centres)

    def unshown(
        solution: Solution, x: Vector, y: Vector, weight: Vector
    ) -> tuple[int, Lost] | None:
        residuals = y - solution.fitted
        if not (asked and count and _patterned(residuals)):
            return _unshown(shape, solution, centres)
        # Other peaks may be left out on purpose: one is judged by the fit where it stands.
        rows = _split(shape, solution.parameters, count)[0]
        return _unshown(shape, solution, centres, _shares(shape, x, residuals, weight, rows))

    few_x, few_y, weight = _fewer_points(x, y, centres, _widths(x, y, centres))
    try:
        solution = _best(shape, few_x, few_y, weight, baseline, centres, keep)
        if lost := unshown(solution, few_x, few_y, weight):
            return lost
        degree = len(solution.parameters) - count * size - 1
        design = _polynomials(few_x, degree)
        double = _double(shape, few_x, few_y, weight, design, solution)
        if double is not None:
            return double, "peaks-indistinct"
        begin = solution.parameters
        if size == 4:
            # A mixture that was held at its bound is free again with all the data.
            begin[3 : count * size : size] = np.clip(begin[3 : count * size : size], 0.01, 0.99)
        solution = solve(shape, x, y, _polynomials(x, degree), begin)
    except Unidentified as error:
        if error.peak is None:
            raise
        return error.peak, "peaks-indistinct"
    return unshown(solution, x, y, np.ones(len(x))) or (solution, degree)


def _own_tops(
    shape: Shape, solution: Solution, count: int, places: Vector, data: Vector
) -> set[int]:
    """The peaks nearest to a top of the fitted curve; none when the data do not show each top."""
    rows, baseline = _split(shape, solution.parameters, count)
    curve = _polynomials(places, len(baseline) - 1) @ baseline
    for height, centre, width, mixture in rows:
        _, gaussian, lorentzian = _unit_peak(places, centre, width)
        curve = curve + height * (mixture * lorentzian + (1 - mixture) * gaussian)
    noise = float(np.std(data - curve))
    tops, seen = signal.find_peaks(curve, prominence=OWN_TOP * float(np.ptp(curve)))

    def level(at: int, within: float) -> Vector:
        """The data around a place, as far as the curve hardly leaves its level there."""
        ends = np.flatnonzero(np.abs(curve - curve[at]) > within)
        after = int(np.searchsorted(ends, at))
        low = ends[after - 1] + 1 if after else 0
        return data[low : ends[after] if after < len(ends) else len(data)]

    own = set()
    for top, *bases in zip(tops, seen["left_bases"], seen["right_bases"], strict=True):
        valley = max(bases, key=lambda base: curve[base])
        high, low = (level(at, (curve[top] - curve[valley]) / 4) for at in (top, valley))
        error = noise * math.sqrt(1 / len(high) + 1 / len(low))
        if high.mean() - low.mean() < VALLEY_ERRORS * error:
            return set()
        own.add(int(np.argmin(np.abs(rows[:, 1] - places[top]))))
    return own


def _completed(
    shape: Shape,
    x: Vector,
    y: Vector,
    baseline: Baseline,
    found: Vector,
    centres: Vector,
    fit: tuple[Solution, int],
) -> tuple[Vector, tuple[Solution, int]]:
    """The peaks and their fit, with those that were missed or given up while it left a pattern.

    A peak is missed where it hardly stands out beside a larger one, or was given up for a baseline
    that bends in its place; what the fit leaves over shows it plainly. One is added at a time, the
    one that explains most, and only when it is worth to the fit what is asked of any other peak.
    """
    scale = float(np.ptp(y))
    # The order of readings at the same x, which is that of the rows, must not count.
    y = y[np.lexsort((y, x))]
    places, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    data = np.bincount(inverse, weights=y) / counts
    least = 2 * float(np.median(np.diff(places)))

    def left(solution: Solution) -> Vector:
        return np.bincount(inverse, weights=y - solution.fitted) / counts

    def attempt(places: Vector) -> tuple[Solution, int] | None:
        checkpoint()
        try:
            solution, degree = _fit(shape, x, y, baseline, places, False, keep=True)
        except PreparationError:
            # The first fit stands, whatever becomes of this one.
            return None
        return (solution, int(degree)) if isinstance(solution, Solution) else None

    def shown(more: Vector, solution: Solution) -> bool:
        """Whether the peaks that ``first`` lacks take most of what it leaves, and show."""
        if solution.rss > LEFT_OVER * first[1][0].rss:
            return False
        new = {index for index, place in enumerate(more) if place not in first[0]}
        return new <= _own_tops(shape, solution, len(more), places, data)

    first = centres, fit
    if not _patterned(left(fit[0])):
        return first
    if len(centres) < len(found):
        again = attempt(found)
        if again and again[0].aic(scale) < fit[0].aic(scale):
            centres, fit = found, again
            # These were seen in the data themselves, so a pattern may stay, as that of a shoulder.
            if shown(centres, fit[0]):
                first = centres, fit
    for _ in range(min(ADDED, MAX_PEAKS - len(centres))):
        rest = left(fit[0])
        if not _patterned(rest):
            break
        over = places[find_peaks(rest)]
        # Where a peak stands already another one cannot be told from it.
        over = over[[bool(np.all(np.abs(centres - place) > least)) for place in over]]
        # What a peak of its own width at the place would take from the squares that are left.
        asks = []
        for place, width in zip(over, _widths(places, rest, over), strict=True):
            unit = _unit_peak(places, place, width)[1]
            asks.append(max(0.0, float(unit @ rest)) ** 2 / float(unit @ unit))
        best = None
        for place in over[np.argsort(asks)[::-1][:TRIED]]:
            index = int(np.searchsorted(centres, place))
            more = np.insert(centres, index, place)
            tried = attempt(more)
            if (
                tried
                and index in _own_tops(shape, tried[0], len(more), places, data)
                and (best is None or tried[0].aic(scale) < best[1][0].aic(scale))
            ):
                best = more, tried
        worth = 2 * SIZE[shape] + AIC_MARGIN
        if best is None or best[1][0].aic(scale) > fit[0].aic(scale) - worth:
            break
        centres, fit = best
    # Peaks of another shape leave a pattern whatever is added.
    if len(centres) > len(first[0]) and not _patterned(left(fit[0])) and shown(centres, fit[0]):
        return centres, fit
    return first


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

    def outside(position: float) -> PreparationError:
        return PreparationError(
            "peaks-outside",
            f"The top of the peak at {position:g} is outside the data ({low:g} to {high:g}).",
            x=f"{position:.6g}",
            low=f"{low:.6g}",
            high=f"{high:.6g}",
        )

    if positions is None:
        # Readings at the same x are one place of the curve.
        places, inverse, counts = np.unique(u, return_inverse=True, return_counts=True)
        centres = places[find_peaks(np.bincount(inverse, weights=v) / counts)]
    else:
        for position in positions:
            if not low <= position <= high:
                raise outside(position)
        centres = (np.asarray(positions, dtype=float) - middle) / half
    if len(centres) > MAX_PEAKS:
        raise PreparationError(
            "peaks-many",
            f"At most {MAX_PEAKS} peaks are fitted together; here there are {len(centres)}.",
            n=len(centres),
            limit=MAX_PEAKS,
        )
    found = centres
    while not isinstance(
        (fit := _fit(shape, u, v, baseline, centres, positions is not None))[0], Solution
    ):
        lost, code = fit
        # What was found and is no peak is left out; somebody who asked for one is told.
        if positions is None:
            centres = np.delete(centres, lost)
            continue
        place = f"{positions[lost]:.6g}"
        if code == "peaks-outside":
            raise outside(positions[lost])
        raise PreparationError(
            "peaks-indistinct", f"The data do not show a peak of its own at {place}.", x=place
        )
    solution, degree = fit
    if positions is None and len(found):
        centres, (solution, degree) = _completed(
            shape, u, v, baseline, found, centres, (solution, degree)
        )
    count = len(centres)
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
        patterned=_patterned(v - solution.fitted),
        fitted=fitted,
        x=ends,
        baseline=_polynomials(drawn, degree) @ coefficients * scale + level,
        curves=[curves[index] for index in left_to_right],
    )
