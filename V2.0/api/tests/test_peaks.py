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


def test_a_peak_does_not_wander_off_to_one_that_was_left_out() -> None:
    x = np.arange(1100, 1700, 2.0)
    rows = [(78.0, 1350.0, 92.0, 0.7), (55.0, 1500.0, 70.0, 0.3), (100.0, 1585.0, 52.0, 0.6)]
    y = spectrum(x, rows, 1.7, seed=6) + 40
    with pytest.raises(PreparationError) as refused:
        peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [1350, 1500])
    assert (refused.value.code, refused.value.params["x"]) == ("peaks-strayed", "1500")
    assert float(refused.value.params["to"]) == pytest.approx(1580, abs=15)
    # A hand is not exact: beside the peaks is good enough.
    near = peaks.fit_peaks(x.tolist(), y.tolist(), "pseudo_voigt", "curve", [1330, 1510, 1600])
    assert [peak.centre.value for peak in near.peaks] == pytest.approx([1350, 1500, 1585], abs=3)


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
