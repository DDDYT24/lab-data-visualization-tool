"""Peaks against R's nls, NIST's certified values and data whose peaks are known."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from labviz_api.engine.fit import peaks
from labviz_api.refusals import PreparationError

FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "answer_keys" / "peaks.json").read_text("utf-8"))["cases"]
TOLERANCE = 1e-6


def spectrum(
    x: Any, rows: list[tuple[float, float, float, float]], noise: float, seed: int = 1
) -> Any:
    y = np.random.default_rng(seed).normal(0, noise, len(x)) if noise else np.zeros(len(x))
    for height, centre, width, mixture in rows:
        _, gaussian, lorentzian = peaks._unit_peak(x, centre, width)
        y = y + height * (mixture * lorentzian + (1 - mixture) * gaussian)
    return y


@pytest.mark.parametrize(
    ("case", "found"),
    [
        pytest.param(case, found, id=f"{case['case']}, {'found' if found else 'given'}")
        for case in CASES
        for found in (False, True)
        # The smaller of these two is a shoulder without a maximum of its own.
        if not (found and case["case"] == "two overlapping gaussians")
    ],
)
def test_peaks_agree_with_r(case: dict[str, Any], found: bool) -> None:
    positions = None if found else case["positions"][::-1]
    fit = peaks.fit_peaks(case["x"], case["y"], case["shape"], case["baseline"], positions)
    assert (fit.degree, fit.df) == (case["degree"], case["df"])
    assert fit.rss == pytest.approx(case["rss"], rel=1e-9)
    assert len(fit.peaks) == len(case["peaks"])
    for ours, theirs in zip(fit.peaks, case["peaks"], strict=True):
        for name, expected in theirs.items():
            assert tuple(getattr(ours, name)) == pytest.approx(expected, rel=TOLERANCE), name


@pytest.mark.parametrize("name", ["Gauss1", "Gauss2", "Gauss3"])
def test_peaks_agree_with_the_certified_values_of_nist(name: str) -> None:
    lines = (FIXTURES / "nist" / f"{name}.dat").read_text("ascii").splitlines()
    # "b1 =   97.0   94.0   9.8778210871E+01   5.7527312730E-01": two starts, value, error.
    table = np.array([[float(v) for v in line.split()[2:6]] for line in lines[40:48]])
    certified = table[:, 2:]
    data = np.array([[float(v) for v in line.split()] for line in lines[60:310]])
    y, x = data.T
    (scale, _), (rate, _) = certified[:2]
    # NIST's baseline is a decay. With its certified rate, and the derivative by that rate as a
    # column of its own, the least-squares problem has the same minimum and the same errors.
    decay = np.exp(-rate * x)
    design = np.column_stack([decay, x * decay])
    to_width = 2 * math.sqrt(math.log(2))
    start = np.r_[table[2:, 0] * np.tile([1, 1, to_width], 2), table[0, 0], 0]
    solution = peaks.solve("gaussian", x, y, design, start)
    assert solution.rss == pytest.approx(
        float(next(line for line in lines if "Residual Sum" in line).split()[-1]), rel=1e-9
    )
    assert solution.parameters[6] == pytest.approx(scale, rel=TOLERANCE)
    for index, row in enumerate(peaks.estimates("gaussian", solution, 2)):
        height, centre, width = certified[2 + 3 * index : 5 + 3 * index]
        assert tuple(row["height"]) == pytest.approx(height, rel=TOLERANCE)
        assert tuple(row["centre"]) == pytest.approx(centre, rel=TOLERANCE)
        assert tuple(row["width"]) == pytest.approx(width * to_width, rel=TOLERANCE)


def test_the_scale_and_the_order_of_the_data_change_nothing() -> None:
    case = CASES[2]
    x, y = np.array(case["x"]), np.array(case["y"])
    plain = peaks.fit_peaks(x.tolist(), y.tolist(), "lorentzian", "line")
    mixed = np.random.default_rng(3).permutation(len(x))
    moved = peaks.fit_peaks(
        (x[mixed] * 1e-3 + 7).tolist(), (y[mixed] * 1e9).tolist(), "lorentzian", "line"
    )
    for a, b in zip(plain.peaks, moved.peaks, strict=True):
        assert b.centre.value == pytest.approx(a.centre.value * 1e-3 + 7, rel=1e-9)
        assert tuple(b.area) == pytest.approx([v * 1e6 for v in a.area], rel=1e-6)
    assert moved.fitted == pytest.approx(plain.fitted[mixed] * 1e9, rel=1e-7)


def test_the_drawn_curve_is_the_fit() -> None:
    case = CASES[4]
    fit = peaks.fit_peaks(case["x"], case["y"], case["shape"], case["baseline"])
    assert fit.x[0] == min(case["x"]) and fit.x[-1] == max(case["x"])
    total = fit.baseline + sum(fit.curves)
    assert np.interp(case["x"], fit.x, total) == pytest.approx(fit.fitted, abs=0.2)
    assert float(np.sum((fit.fitted - case["y"]) ** 2)) == pytest.approx(fit.rss, rel=1e-9)
    for peak, curve in zip(fit.peaks, fit.curves, strict=True):
        assert max(curve) == pytest.approx(peak.height.value, rel=1e-3)


@pytest.mark.parametrize(("apart", "told"), [(1.0, True), (0.25, False)])
def test_two_peaks_too_close_are_refused_by_place(apart: float, told: bool) -> None:
    x = np.linspace(0, 20, 400)
    y = spectrum(x, [(100, 10 - apart, 2, 0), (100, 10 + apart, 2, 0)], 1)
    positions = [10 - apart, 10 + apart]
    if told:
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant", positions)
        assert [peak.area.value for peak in fit.peaks] == pytest.approx([212.9] * 2, rel=0.05)
        return
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant", positions)
    assert refused.value.code == "peaks-indistinct"
    assert refused.value.params["x"] in {f"{place:g}" for place in positions}


def test_a_peak_where_there_is_none_is_refused() -> None:
    x = np.linspace(0, 20, 400)
    y = spectrum(x, [(100, 6, 2, 0)], 1)
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant", [6, 15])
    assert (refused.value.code, refused.value.params["x"]) == ("peaks-indistinct", "15")


def test_noise_alone_has_no_peak() -> None:
    x = np.linspace(0, 1, 500)
    fits = [
        peaks.fit_peaks(x.tolist(), spectrum(x, [], 1, seed).tolist(), "gaussian", "line")
        for seed in range(10)
    ]
    assert [fit.peaks for fit in fits] == [[]] * 10
    assert all(fit.df == 498 for fit in fits)


def test_every_place_that_cannot_be_fitted_is_named() -> None:
    x = np.linspace(0, 40, 81)
    y = spectrum(x, [(50, 12, 4, 0), (80, 26, 5, 0)], 0.8) + 10 + 0.2 * x
    asked: list[list[float]] = [
        [12, 26, 26 + beside] for beside in (0, 0.001, 0.1, -0.1, 0.4, 1, -2)
    ]
    # Between two readings, closer to each other than these are.
    asked += [
        [26, 26.1, 26.2],
        [12, 12.001, 26],
        *([12.0, 26.0, float(at)] for at in range(0, 41, 5)),
    ]
    for places in asked:
        with pytest.raises(PreparationError) as refused:
            peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "line", places)
        assert refused.value.code == "peaks-indistinct", places
        assert float(refused.value.params["x"]) in places


@pytest.mark.parametrize("seed", range(1, 7))
def test_a_place_far_from_the_edge_is_never_called_outside_the_data(seed: int) -> None:
    x = np.linspace(0, 40, 81)
    y = spectrum(x, [(80, 26, 5, 0)], 0.8, seed) + 10 + 0.2 * x
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "line", [12, 26])
    assert (refused.value.code, refused.value.params["x"]) == ("peaks-indistinct", "12")


def test_a_peak_whose_top_is_not_in_the_data_is_refused() -> None:
    x = np.linspace(0, 100, 500)
    y = spectrum(x, [(100, -3, 8, 0.3), (50, 50, 8, 0.3)], 1)
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [0, 50])
    assert (refused.value.code, refused.value.params["x"]) == ("peaks-outside", "0")
    found = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve")
    assert [round(peak.centre.value) for peak in found.peaks] == [50]


def test_one_of_many_peaks_can_be_placed_alone() -> None:
    x = np.linspace(100, 549.5, 900)
    y = spectrum(x, [(60, 107.5 + 15 * i, 4, 0) for i in range(30)], 0.3) + 10
    fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [331.5])
    assert [peak.centre.value for peak in fit.peaks] == pytest.approx([332.5], abs=0.1)
    # The others are left in the residuals, and that is said.
    assert fit.patterned
    with pytest.raises(PreparationError):
        peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [325])


def test_dips_are_no_peaks() -> None:
    x = np.linspace(0, 100, 500)
    y = 200 - spectrum(x, [(100, 30, 6, 0.3), (60, 60, 8, 0.5)], 1)
    assert not peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve").peaks


def smoothed(points: int, seed: int) -> Any:
    """Noise as an instrument gives it that averages over nine readings, with a deviation of 1."""
    white = np.random.default_rng(seed).normal(0, 3, points + 8)
    return np.convolve(white, np.ones(9) / 9, "valid")


def test_smoothed_and_rounded_noise_is_not_taken_for_peaks() -> None:
    x = np.linspace(0, 100, 1000)
    rows = [(50.0, 30.0, 6.0, 0.3), (35.0, 60.0, 8.0, 0.5)]
    found = [len(peaks.find_peaks(spectrum(x, rows, 0) + smoothed(1000, s))) for s in range(20)]
    assert found.count(2) >= 19
    rounded = [np.round(np.random.default_rng(s).normal(0, 0.4, 1000)) for s in range(20)]
    assert not any(peaks.find_peaks(y) for y in rounded)


@pytest.mark.parametrize("points", [200, 1500])
def test_peaks_that_stand_side_by_side_are_no_noise(points: int) -> None:
    x = np.arange(float(points))
    centres = np.arange(10, points - 5, 20.0)
    y = spectrum(x, [(100, centre, 8, 0) for centre in centres], 1)
    assert peaks.find_peaks(y) == pytest.approx(centres, abs=1)


@pytest.mark.parametrize("part", [0.12, 0.18, 0.25])
def test_a_small_peak_among_large_ones_is_found(part: float) -> None:
    x = np.linspace(0, 1000, 500)
    rows = [(100 * (part if i == 4 else 1), 62.5 + 125 * i, 40.0, 0.0) for i in range(8)]
    fit = peaks.fit_peaks(x.tolist(), spectrum(x, rows, 1).tolist(), "gaussian", "line")
    assert [peak.centre.value for peak in fit.peaks] == pytest.approx(
        [centre for _, centre, _, _ in rows], abs=3
    )


@pytest.mark.parametrize("place", [20, 60])
def test_a_place_is_not_filled_by_a_second_copy_of_another_peak(place: float) -> None:
    x = np.linspace(0, 100, 500)
    for seed in range(5):
        # Two Gaussians on one centre fit this shape better than one does.
        y = spectrum(x, [(100, 40, 8, 0.3)], 1, seed) + 20
        with pytest.raises(PreparationError) as refused:
            peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant", [40, place])
        assert refused.value.params["x"] == f"{place:g}"


def test_perfect_data_have_no_pattern() -> None:
    x = np.linspace(0, 10, 200)
    y = spectrum(x, [(10, 5, 1, 0)], 0)
    assert not peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "constant").patterned


def test_narrow_peaks_among_many_points_are_all_fitted() -> None:
    x = np.linspace(0, 1000, 20_000)
    rows = [(100.0, 25.0 + 50 * i, 0.15, 0.5) for i in range(20)]
    y = spectrum(x, rows, 1) + 20
    fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve")
    assert [peak.centre.value for peak in fit.peaks] == pytest.approx(
        [centre for _, centre, _, _ in rows], abs=0.005
    )
    assert not fit.patterned


def test_a_peak_does_not_wander_off_to_one_that_was_left_out() -> None:
    x = np.arange(1100, 1700, 2.0)
    rows = [(78.0, 1350.0, 92.0, 0.7), (55.0, 1500.0, 70.0, 0.3), (100.0, 1585.0, 52.0, 0.6)]
    y = spectrum(x, rows, 1.7, seed=6) + 40
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [1350, 1500])
    assert (refused.value.code, refused.value.params["x"]) == ("peaks-indistinct", "1500")
    # A hand is not exact: beside the peaks is good enough.
    near = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [1330, 1510, 1600])
    assert [peak.centre.value for peak in near.peaks] == pytest.approx([1350, 1500, 1585], abs=3)


@pytest.mark.parametrize(
    "rows",
    [
        # The second hardly stands out beside the third.
        [(40, 1.6, 0.6, 0), (22, 2.57, 0.55, 0), (55, 3.43, 0.75, 0), (45, 5.5, 0.6, 0)],
        # One that is missed bends the baseline until others are given up as well.
        [
            (30, 1.6, 0.7, 0),
            (40, 2.49, 0.6, 0),
            (30, 3.44, 0.8, 0),
            (22, 4.25, 0.6, 0),
            (45, 6.12, 0.7, 0),
            (40, 7.21, 0.6, 0),
        ],
    ],
    ids=["beside a larger one", "many"],
)
def test_a_clear_peak_is_not_left_out(rows: list[tuple[float, float, float, float]]) -> None:
    x = np.linspace(0, 9, 181)
    for seed in range(8):
        y = spectrum(x, rows, 0.5, seed) + 2 + 0.25 * x
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve")
        assert [peak.centre.value for peak in fit.peaks] == pytest.approx(
            [centre for _, centre, _, _ in rows], abs=0.1
        )
        assert not fit.patterned


@pytest.mark.parametrize("shape", ["gaussian", "pseudo_voigt"])
@pytest.mark.parametrize("ratio", [1.6, 2.0, 2.5])
def test_a_peak_with_a_wider_side_stays_one(shape: peaks.Shape, ratio: float) -> None:
    x = np.linspace(0, 10, 201)
    width = np.where(x < 5, 0.8, 0.8 * ratio)
    for seed in range(8):
        y = 2 + 0.3 * x + 40 * np.exp(-4 * np.log(2) * ((x - 5) / width) ** 2)
        y += np.random.default_rng(seed).normal(0, 0.4, len(x))
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), shape, "curve")
        assert len(fit.peaks) == 1
        assert fit.patterned


def test_peaks_with_a_tail_are_not_split() -> None:
    x = np.linspace(0, 9, 300)
    tops = [(40, 1.2), (25, 3.1), (55, 5.0), (30, 6.8)]
    for seed in range(8):
        y = np.random.default_rng(seed).normal(2, 0.4, 300)
        for height, at in tops:
            rise, fall = np.exp(-(((x - at) / 0.18) ** 2)), np.maximum(x - at, 0) / 0.3
            y += height * np.where(x < at, rise, np.exp(-(fall**1.3)))
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve")
        assert len(fit.peaks) == len(tops)


@pytest.mark.parametrize("shape", ["gaussian", "pseudo_voigt"])
@pytest.mark.parametrize("width", [0.1, 0.3, 0.6])
def test_a_step_is_not_followed_by_peaks(shape: peaks.Shape, width: float) -> None:
    x = np.linspace(0, 10, 100)
    for seed in range(8):
        noise = np.random.default_rng(seed).normal(0, 0.5, 100)
        y = 40 / (1 + np.exp(-(x - 5) / width)) + noise
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), shape, "curve")
        assert not fit.peaks
        assert fit.patterned


def test_a_flat_top_is_one_peak() -> None:
    x = np.linspace(0, 9, 100)
    for seed in range(8):
        y = np.minimum(30, spectrum(x, [(60, 2, 1.1, 0), (50, 6, 1.3, 0)], 0))
        y += np.random.default_rng(seed).normal(0, 0.5, 100)
        fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve")
        assert [peak.centre.value for peak in fit.peaks] == pytest.approx([2, 6], abs=0.1)


def test_a_second_look_that_fails_leaves_the_first_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.linspace(0, 9, 181)
    rows = [(40.0, 1.6, 0.6, 0.0), (22.0, 2.57, 0.55, 0.0), (55.0, 3.43, 0.75, 0.0)]
    y = spectrum(x, rows, 0.5) + 20
    fit_once = peaks._fit

    def failing(*args: Any, keep: bool = False) -> Any:
        if keep:
            raise PreparationError("fit-nonconvergent", "The nonlinear fit did not converge.")
        return fit_once(*args)

    monkeypatch.setattr(peaks, "_fit", failing)
    fit = peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant")
    assert len(fit.peaks) == 2
    assert fit.patterned


def test_the_order_of_readings_at_one_place_changes_no_peak() -> None:
    x = np.repeat(np.linspace(0, 10, 50), 3)
    for seed, rows in (
        (
            35,
            [
                (52.0, 2.15, 1.3, 0.0),
                (24.0, 5.01, 1.15, 0.0),
                (52.0, 6.1, 0.86, 0.0),
                (17.0, 7.28, 0.85, 0.0),
            ],
        ),
        (
            84,
            [
                (8.0, 1.33, 1.24, 0.0),
                (24.0, 4.89, 1.0, 0.0),
                (50.0, 5.83, 1.5, 0.0),
                (53.0, 8.38, 1.3, 0.0),
            ],
        ),
    ):
        y = spectrum(x, rows, 0.5, seed)
        counts = set()
        for turn in range(6):
            order = np.random.default_rng(turn).permutation(len(x))
            fit = peaks.fit_peaks(x[order].tolist(), y[order].tolist(), "gaussian", "line")
            counts.add(len(fit.peaks))
        assert len(counts) == 1


@pytest.mark.parametrize("wide", [1, 2])
def test_a_lone_reading_is_no_peak(wide: int) -> None:
    x = np.linspace(0, 100, 400)
    y = spectrum(x, [(100, 40, 9, 0.4)], 1, seed=3) + 20
    y[300 : 300 + wide] += 80
    y[0] += 15
    fit = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "line")
    assert [round(peak.centre.value) for peak in fit.peaks] == [40]


def test_a_peak_three_points_wide_is_found() -> None:
    x = np.arange(300.0)
    y = spectrum(x, [(100, 90, 3, 0.5), (20, 210, 3, 0.5)], 1.5, seed=4) + 20
    assert peaks.find_peaks(y) == [90, 210]


def test_a_mixture_at_its_bound_is_the_plain_shape() -> None:
    x = np.linspace(0, 20, 400)
    y = spectrum(x, [(100, 10, 2, 0)], 0.5, seed=5) - spectrum(x, [(1, 10, 6, 1)], 0)
    mixed = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "constant")
    plain = peaks.fit_peaks(x.tolist(), y.tolist(), "gaussian", "constant")
    assert tuple(mixed.peaks[0].mixture) == (0, 0)
    assert tuple(mixed.peaks[0].area) == pytest.approx(tuple(plain.peaks[0].area), rel=1e-6)


@pytest.mark.parametrize("points", [150, 2000])
@pytest.mark.parametrize("shape", ["gaussian", "lorentzian", "pseudo_voigt"])
def test_found_peaks_have_the_right_areas(shape: peaks.Shape, points: int) -> None:
    x = np.linspace(0, 100, points)
    mixture = {"gaussian": 0.0, "lorentzian": 1.0}.get(shape, 0.4)
    rows = [(60.0, 15.0, 5.0, mixture), (100.0, 38.0, 7.0, mixture), (35.0, 70.0, 6.0, mixture)]
    y = spectrum(x, rows, 0.5) + 40 * np.exp(-x / 40)
    fit = peaks.fit_peaks(x.tolist(), y.tolist(), shape, "curve")
    unit = mixture * peaks.LORENTZIAN_AREA + (1 - mixture) * peaks.GAUSSIAN_AREA
    assert len(fit.peaks) == 3
    for peak, (height, centre, width, _) in zip(fit.peaks, rows, strict=True):
        assert peak.centre.value == pytest.approx(centre, abs=0.2)
        assert abs(peak.area.value - height * width * unit) < max(
            5 * peak.area.se, 0.03 * peak.area.value
        )


@pytest.mark.parametrize(
    ("x", "y", "positions", "code"),
    [
        ([1, 2, 3, 4], [1, 2, 3, 4], None, "fit-too-few"),
        ([1, 2, 3, 4, 5, 6], [1, 3, 9, 4, 2, 1], [3, 5], "fit-too-few"),
        (list(range(10)), [5] * 10, None, "fit-parameter-boundary"),
        (list(range(50)), [i % 7 for i in range(50)], [60], "peaks-outside"),
        (list(range(50)), [i % 7 for i in range(50)], list(range(21)), "peaks-many"),
        (list(range(20_001)), [0] * 20_001, None, "peaks-many-points"),
    ],
)
def test_refusals(x: list[float], y: list[float], positions: Any, code: str) -> None:
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x, y, "gaussian", "line", positions)
    assert refused.value.code == code
