"""Mixed model: groups by a repeated factor when some units have no reading at some levels.

The model is the one Prism fits: every cell of group and level has its own mean, each unit a random
intercept (compound symmetry), and the two variances are estimated by REML. The tests of the terms
weigh the cells equally (Type III) and take Kenward and Roger's (1997) covariance and degrees of
freedom, in the form the R package `pbkrtest` documents (Halekoh and Højsgaard 2014). With one
reading of every unit at every level they equal the repeated-measures ANOVA without its sphericity
correction, unless the variance of units is estimated at zero.

The covariance of a unit with n readings is ``s²(I + r·J)``, so each inverse and product the method
needs is again a multiple of I plus a multiple of J. Every sum over units is therefore a diagonal
plus ``M'·diag(w)·M`` of the table M of who was read when, one block per group, and no matrix is
as large as the number of readings.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ....cancellation import checkpoint
from ....refusals import PreparationError
from ....scientific_imports import scientific_module
from ...text import Text
from .adjust import level_pairs, t_comparisons
from .base import Inputs, Level, Method, Outcome, require_residual_variance
from .factorial import designed

if TYPE_CHECKING:
    from scipy import linalg, optimize, stats
else:
    linalg = scientific_module("scipy.linalg")
    optimize = scientific_module("scipy.optimize")
    stats = scientific_module("scipy.stats")

Array = NDArray[Any]
#: Where the criterion is first looked at: the variance of units over the residual one. Units that
#: differ by more than 10,000 times the spread within them are past its end and are refused.
RATIOS = np.concatenate([[0.0], np.geomspace(1e-6, 1e8, 57)])


@dataclass(frozen=True)
class Fit:
    means: Array
    #: The covariance of the means, as fitted and as Kenward and Roger adjust it.
    plain: Array
    adjusted: Array
    #: The derivatives of the inverse covariance by each variance, and the variances' covariance.
    slopes: tuple[Array, Array]
    spread: Array
    unit_variance: float
    residual_variance: float


def _too_few() -> PreparationError:
    return PreparationError(
        "stats-mixed-readings",
        "Too few units have readings at several levels to tell the variation between units "
        "from the variation within them.",
    )


def _unfit() -> PreparationError:
    return PreparationError(
        "stats-mixed-fit", "The mixed model did not converge for these readings."
    )


def solved(matrix: Array, right: Array) -> Array:
    """For the positive definite matrices of the fit. `numpy.linalg.solve` takes 40 ms at 100 levels
    on Windows, this 0.3 ms."""
    return np.asarray(linalg.cho_solve(linalg.cho_factor(matrix), right), float)


def _within_squares(present: list[Array], values: list[Array]) -> float:
    """The squares left once every unit has its own level; both variances need readings to spare.

    Only what a unit shows at several levels tells the variation within units apart.
    """
    rank, squares = 0, 0.0
    for block, value in zip(present, values, strict=True):
        shares = block / block.sum(axis=1)[:, None]
        inside = np.diag(block.sum(axis=0)) - block.T @ shares
        rank += int(np.linalg.matrix_rank(inside, hermitian=True))
        centred = value - block * (value.sum(axis=1) / block.sum(axis=1))[:, None]
        means = np.linalg.pinv(inside, hermitian=True) @ centred.sum(axis=0)
        rest = value - block * means
        rest -= block * (rest.sum(axis=1) / block.sum(axis=1))[:, None]
        squares += float((rest**2).sum())
    readings = sum(float(block.sum()) for block in present)
    units = sum(block.shape[0] for block in present)
    cells = sum(block.shape[1] for block in present)
    if readings - units - rank < 1 or units + rank - cells < 1:
        raise _too_few()
    return squares


def fit(readings: Array, member: NDArray[np.int64], groups: int) -> Fit:
    """`readings` has a row per unit and a column per level, NaN where a unit was not read."""
    seen = ~np.isnan(readings)
    levels = readings.shape[1]
    present = [seen[member == j].astype(float) for j in range(groups)]
    values = [np.where(seen, readings, 0.0)[member == j] for j in range(groups)]
    size = [block.sum(axis=1) for block in present]
    counts = np.concatenate(size)
    total, cells = int(counts.sum()), groups * levels
    require_residual_variance(_within_squares(present, values), readings[seen])

    def weighted(diagonal: float, weights: list[Array]) -> list[Array]:
        """``diagonal·(readings per cell) + M' diag(weights) M`` of every group."""
        return [
            diagonal * np.diag(block.sum(axis=0)) + block.T @ (weight[:, None] * block)
            for block, weight in zip(present, weights, strict=True)
        ]

    def solve(ratio: float) -> tuple[list[Array], list[Array], list[Array], float]:
        """Generalised least squares for the ratio of the variance of units to the residual one."""
        checkpoint()
        share = [ratio / (1 + n * ratio) for n in size]
        information = weighted(1.0, [-part for part in share])
        means, rests, squares = [], [], 0.0
        for block, value, part, matrix in zip(present, values, share, information, strict=True):
            right = value.sum(axis=0) - block.T @ (part * value.sum(axis=1))
            mean = solved(matrix, right)
            rest = value - block * mean
            sums = rest.sum(axis=1)
            squares += float((rest**2).sum() - part @ sums**2)
            means.append(mean)
            rests.append(sums)
        return information, means, rests, squares

    def criterion(ratio: float) -> float:
        information, _, _, squares = solve(ratio)
        return float(
            (total - cells) * np.log(squares)
            + np.log1p(counts * ratio).sum()
            + sum(np.linalg.slogdet(matrix)[1] for matrix in information)
        )

    def slope(ratio: float) -> float:
        """The derivative of the criterion: minus twice the REML log-likelihood."""
        information, _, rests, squares = solve(ratio)
        inverse = [1 / (1 + n * ratio) for n in size]
        gain = sum(float((w * s) @ (w * s)) for w, s in zip(inverse, rests, strict=True))
        traces = sum(
            float(np.trace(solved(matrix, block.T @ ((w**2)[:, None] * block))))
            for matrix, block, w in zip(information, present, inverse, strict=True)
        )
        return float(
            sum(float(n @ w) for n, w in zip(size, inverse, strict=True))
            - traces
            - (total - cells) * gain / squares
        )

    # The criterion can have more than one minimum; the best point of a grid brackets the lowest.
    best = int(np.argmin([criterion(float(point)) for point in RATIOS]))
    low, high = float(RATIOS[max(0, best - 1)]), float(RATIOS[min(RATIOS.size - 1, best + 1)])
    if slope(low) < 0 < slope(high):
        ratio = float(optimize.brentq(slope, low, high, xtol=1e-14, rtol=1e-14))
    elif best < 2 and slope(0.0) >= 0:
        ratio = 0.0  # the variance of units is estimated at zero, and kept in the model as zero
    else:
        raise _unfit()
    _, means, _, squares = solve(ratio)
    residual = squares / (total - cells)
    between = ratio * residual

    # Along a unit's common direction its inverse covariance is c; across it, a.
    a = 1 / residual
    c = [1 / (residual + n * between) for n in size]

    def blocks(diagonal: float, weights: list[Array]) -> Array:
        matrix = np.zeros((cells, cells))
        for j, block in enumerate(weighted(diagonal, weights)):
            matrix[j * levels : (j + 1) * levels, j * levels : (j + 1) * levels] = block
        return matrix

    def power(k: int) -> Array:
        """``X' V^-k X``."""
        return blocks(a**k, [(w**k - a**k) / n for w, n in zip(c, size, strict=True)])

    plain = np.linalg.inv(power(1))
    plain = (plain + plain.T) / 2
    # V = between·G1 + residual·G2 with G1 = J per unit and G2 = I.
    p = (blocks(0.0, [-(w**2) for w in c]), -power(2))
    q = {
        (0, 0): blocks(0.0, [n * w**3 for w, n in zip(c, size, strict=True)]),
        (0, 1): blocks(0.0, [w**3 for w in c]),
        (1, 1): power(3),
    }
    along = np.concatenate(c)
    traces = {
        (0, 0): float(((counts * along) ** 2).sum()),
        (0, 1): float((counts * along**2).sum()),
        (1, 1): float((along**2 + (counts - 1) * a**2).sum()),
    }
    info = np.empty((2, 2))
    moved = [plain @ matrix for matrix in p]
    for (i, j), trace in traces.items():
        info[i, j] = info[j, i] = (
            trace - 2 * float(np.sum(plain * q[i, j])) + float(np.sum(moved[i] * moved[j].T))
        )
    spread = 2 * np.linalg.inv(info)
    bias = sum(
        spread[i, j] * (q[min(i, j), max(i, j)] - p[i] @ plain @ p[j])
        for i in range(2)
        for j in range(2)
    )
    adjusted = plain + 2 * plain @ bias @ plain
    return Fit(
        np.concatenate(means), plain, (adjusted + adjusted.T) / 2, p, spread, between, residual
    )


def wald(model: Fit, contrasts: Array) -> tuple[float, int, float]:
    """The scaled F of Kenward and Roger, and its degrees of freedom."""
    q = contrasts.shape[0]
    along = contrasts @ model.plain
    parts = [solved(along @ contrasts.T, along @ s @ along.T) for s in model.slopes]
    a1 = a2 = 0.0
    for i in range(2):
        for j in range(2):
            a1 += model.spread[i, j] * float(np.trace(parts[i]) * np.trace(parts[j]))
            a2 += model.spread[i, j] * float(np.sum(parts[i] * parts[j].T))
    b = (a1 + 6 * a2) / (2 * q)
    g = ((q + 1) * a1 - (q + 4) * a2) / ((q + 2) * a2)
    scale = 3 * q + 2 * (1 - g)
    c1, c2, c3 = g / scale, (q - g) / scale, (q + 2 - g) / scale
    expected = 1 - a2 / q
    top, middle_term, last = 1 + c1 * b, 1 - c2 * b, 1 - c3 * b
    # Both vanish together in the balanced case with two degrees of freedom of error.
    share = 1.0 if abs(expected) < 1e-10 and abs(middle_term) < 1e-10 else expected / middle_term
    # `last` is zero in the smallest complete design (3 and 3 units at 2 levels): df is then 4.
    with np.errstate(divide="ignore"):
        rho = share**2 * (0.0 if abs(top) < 1e-10 else top) / np.float64(last) / q
    df = 4 + (q + 2) / (q * rho - 1)
    factor = 1.0 if abs(df - 2) < 1e-2 else df * expected / (df - 2)
    difference = contrasts @ model.means
    statistic = difference @ solved(contrasts @ model.adjusted @ contrasts.T, difference) / q
    # Very sparse readings leave no error to test against: the approximation then has no df, or a
    # negative scale that would make F negative.
    if not (np.isfinite(df) and df > 0 and factor > 0 and statistic >= 0):
        raise _too_few()
    return float(factor * statistic), q, float(df)


def differences(model: Fit, first: Any, second: Any) -> tuple[Array, Array]:
    """The standard errors and Kenward-Roger df of differences between two cells' means.

    `wald` for one degree of freedom, where its formulas reduce to df = 2 / a1.
    """
    along = model.plain[first] - model.plain[second]
    rows = np.arange(len(first))
    variance = along[rows, first] - along[rows, second]
    parts = [((along @ s) * along).sum(axis=1) / variance for s in model.slopes]
    share = sum(model.spread[i, j] * parts[i] * parts[j] for i in range(2) for j in range(2))
    adjusted = model.adjusted
    squares = adjusted[first, first] + adjusted[second, second] - 2 * adjusted[first, second]
    if not (np.all(share > 0) and np.all(squares > 0)):
        raise _too_few()
    return np.sqrt(squares), np.asarray(2 / share)


def missing_readings(readings: Array) -> dict[str, object]:
    """How many readings are missing, and whether units mostly leave before the last level."""
    missing = np.isnan(readings)
    # Every level after a unit's last reading.
    trailing = np.logical_and.accumulate(missing[:, ::-1], axis=1)
    left = int(trailing[:, 0].sum())
    return {
        "readings": int(missing.sum()),
        "units": int(missing.any(axis=1).sum()),
        "leftEarly": left,
        # Two or more units leave, and that is most of what is missing.
        "dropOut": left >= 2 and 2 * int(trailing.sum()) > int(missing.sum()),
    }


def mixed_model(inputs: Inputs) -> Outcome:
    readings = np.asarray(inputs.samples, float)
    groups = list(dict.fromkeys(inputs.labels))
    member = np.array([groups.index(label) for label in inputs.labels])
    levels = readings.shape[1]
    model = fit(readings, member, len(groups))

    def apart(n: int) -> Array:
        return np.column_stack([np.ones(n - 1), -np.eye(n - 1)])

    def even(n: int) -> Array:
        return np.full((1, n), 1 / n)

    terms: list[tuple[str, Array]] = [("repeated", np.kron(even(len(groups)), apart(levels)))]
    if len(groups) > 1:
        terms.insert(0, ("group", np.kron(apart(len(groups)), even(levels))))
        terms.append(("interaction", np.kron(apart(len(groups)), apart(levels))))
    effects: list[dict[str, object]] = []
    for term, contrasts in terms:
        statistic, df, error = wald(model, contrasts)
        effects.append(
            {
                "term": term,
                "statistic": {"name": "F", "value": statistic},
                "df": [float(df), error],
                "p": float(stats.f.sf(statistic, df, error)),
            }
        )
    outcome = designed(effects, list(inputs.times))
    outcome["units"] = readings.shape[0]
    outcome["variances"] = {"unit": model.unit_variance, "residual": model.residual_variance}
    outcome["missing"] = missing_readings(readings)
    if inputs.comparisons != "none":
        # Each comparison: where it is made, its two sides, and the cells they are.
        compared: list[tuple[Level, Level, Level, int, int]] = []
        if inputs.comparisons == "per_time":
            for k, time in enumerate(inputs.times):
                for i, j in combinations(range(len(groups)), 2):
                    compared.append((time, groups[i], groups[j], i * levels + k, j * levels + k))
        else:
            for j, group in enumerate(groups):
                for k, other in level_pairs(levels, inputs.comparisons):
                    compared.append(
                        (
                            group,
                            inputs.times[k],
                            inputs.times[other],
                            j * levels + k,
                            j * levels + other,
                        )
                    )
        first, second = np.array([row[3:] for row in compared]).T
        errors, degrees = differences(model, first, second)
        pairs = [
            (at, a, b, float(model.means[i] - model.means[j]), float(error))
            for (at, a, b, i, j), error in zip(compared, errors, strict=True)
        ]
        outcome["comparisons"] = t_comparisons(pairs, degrees.tolist(), inputs)
    return outcome


MIXED = (
    Method(
        "mixed_model",
        "repeated",
        Text("Mixed model (REML)", "混合模型（REML）"),
        "1",
        mixed_model,
        2,
        ("none", "per_time", "levels_first", "levels_all"),
        assumes=Text(
            "Missing readings are missing at random. The readings of a unit are equally correlated "
            "at every pair of levels (sphericity), and units and errors are roughly normal.",
            "缺失读数为随机缺失。同一单位在任意两个水平的读数相关性相同（球形性），"
            "单位效应与误差近似正态。",
        ),
        reference='afex::mixed(method = "KR"); emmeans(lmer.df = "kenward-roger")',
        note=Text(
            "A random intercept per unit, Type III tests with Kenward-Roger degrees of freedom. "
            "The groups at each level, and the levels within each group, are compared on the "
            "fitted model, with one error for all levels; the repeated-measures ANOVA uses each "
            "level's own error. Prism fits this model from 11.2 on; 8 to 11.1 use other degrees of "
            "freedom, so their p-values differ when readings are missing.",
            "每个单位一个随机截距；III 型检验，Kenward-Roger 自由度。"
            "各水平上的组间比较与组内各水平的比较都基于拟合的模型，所有水平共用一个误差；"
            "重复测量方差分析则用各水平自身的误差。Prism 从 11.2 起拟合的是这个模型；"
            "Prism 8 至 11.1 的自由度算法不同，有缺失读数时 p 值会不同。",
        ),
    ),
)
