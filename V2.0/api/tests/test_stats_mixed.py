"""The mixed model against R's answer key (scripts/answer_keys/mixed.R: `afex::mixed` with
Kenward-Roger degrees of freedom, `emmeans` on the fitted model).

Tolerance, measured on 2026-12-19: both sides estimate the variances by iteration and `pbkrtest`
takes numerical steps, so F agrees within 5e-7, degrees of freedom within 2e-8 and p within 5e-6
relative (a p of 1e-70 follows F that closely). On complete data whose variance of
units is above zero the result is closed form and equals the repeated-measures ANOVA within 1e-9.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.refusals import PreparationError

KEY = Path(__file__).parent / "fixtures/answer_keys/mixed.json"
CASES = {case["case"]: case for case in json.loads(KEY.read_text(encoding="utf-8"))["cases"]}
MIXED, ANOVA = METHODS["mixed_model"], METHODS["repeated_anova"]


def inputs(case: dict[str, Any], adjustment: str = "holm") -> Inputs:
    return Inputs(
        [],
        samples=tuple([math.nan if v is None else v for v in row] for row in case["readings"]),
        labels=tuple(case["labels"]),
        times=tuple(case["times"]),
        comparisons="per_time" if len(case["groups"]) > 1 else "none",
        adjustment=adjustment,  # type: ignore[arg-type]
    )


def near(actual: float, expected: float, rel: float) -> bool:
    return actual == pytest.approx(expected, rel=rel, abs=1e-300)


@pytest.mark.parametrize("adjustment", ["holm", "sidak"])
@pytest.mark.parametrize("name", CASES)
def test_the_mixed_model_matches_r(name: str, adjustment: str) -> None:
    case = CASES[name]
    result = MIXED.compute(inputs(case, adjustment))
    assert [e["term"] for e in result["effects"]] == [e["term"] for e in case["effects"]]
    for mine, theirs in zip(result["effects"], case["effects"], strict=True):
        assert near(mine["statistic"]["value"], theirs["statistic"], 1e-6)
        assert mine["df"][0] == theirs["df"][0] and near(mine["df"][1], theirs["df"][1], 1e-7)
        assert near(mine["p"], theirs["p"], 1e-5)
    # lme4 stops at 7e-14 where the estimate is zero.
    assert result["variances"]["unit"] == pytest.approx(
        case["variances"]["unit"], rel=1e-6, abs=1e-9
    )
    assert near(result["variances"]["residual"], case["variances"]["residual"], 1e-7)
    if case["comparisons"] is None:
        assert result["comparisons"] is None
        return
    keyed = {(row["at"], tuple(row["groups"])): row for row in case["comparisons"][adjustment]}
    assert len(result["comparisons"]["rows"]) == len(keyed)
    for row in result["comparisons"]["rows"]:
        theirs = keyed[row["at"], tuple(row["groups"])]
        for field in ("estimate", "statistic", "df", "pUnadjusted", "p"):
            assert near(row[field], theirs[field], 1e-6)
        for field in ("lower", "upper"):
            assert row[field] == pytest.approx(theirs[field], abs=1e-6 * theirs["se"])


@pytest.mark.parametrize("which", ["levels_all", "levels_first"])
@pytest.mark.parametrize("name", CASES)
def test_levels_compared_on_the_fitted_model_match_r(name: str, which: str) -> None:
    case = CASES[name]
    key = case["levelsAll" if which == "levels_all" else "levelsFirst"]
    for adjustment in ("holm", "sidak"):
        one = replace(inputs(case, adjustment), comparisons=which)  # type: ignore[arg-type]
        rows = MIXED.compute(one)["comparisons"]["rows"]
        keyed = {(row["at"], tuple(row["groups"])): row for row in key[adjustment]}
        assert len(rows) == len(keyed)
        for row in rows:
            theirs = keyed[row["at"], tuple(row["groups"])]
            assert near(row["estimate"], theirs["estimate"], 1e-6)
            assert near(row["statistic"], theirs["statistic"], 1e-6)
            assert near(row["df"], theirs["df"], 1e-6)
            # A p of 1e-40 moves with the last digits of t.
            assert near(row["p"], theirs["p"], 1e-5)


def test_complete_readings_give_the_anova_without_correction() -> None:
    case = inputs(CASES["complete"])
    anova = ANOVA.compute(case)["effects"]
    for mine, theirs in zip(MIXED.compute(case)["effects"], anova, strict=True):
        assert near(mine["statistic"]["value"], theirs["statistic"]["value"], 1e-9)
        assert mine["df"] == pytest.approx(theirs["dfUncorrected"], rel=1e-9)
        assert near(mine["p"], theirs["pUncorrected"], 1e-8)


def test_the_units_and_readings_missing_are_counted() -> None:
    def missing(name: str) -> dict[str, Any]:
        return dict(MIXED.compute(inputs(CASES[name]))["missing"])

    assert missing("complete") == {"readings": 0, "units": 0, "leftEarly": 0, "dropOut": False}
    assert missing("drop-out") == {"readings": 10, "units": 4, "leftEarly": 4, "dropOut": True}
    # One unit that leaves is not a pattern, nor are gaps that fall anywhere.
    assert not missing("a unit with one reading")["dropOut"]
    assert not missing("10% missing at random")["dropOut"]


def test_the_fit_does_not_depend_on_the_scale_or_the_order_of_units() -> None:
    case = CASES["10% missing at random"]
    plain = inputs(case)
    scaled = Inputs(
        [],
        samples=tuple([v * 1e-9 + 5e-7 for v in row] for row in reversed(plain.samples)),
        labels=tuple(reversed(plain.labels)),
        times=plain.times,
    )
    first, second = (
        {e["term"]: e["statistic"]["value"] for e in MIXED.compute(one)["effects"]}
        for one in (plain, scaled)
    )
    assert first == pytest.approx(second, rel=1e-6)


N = math.nan


@pytest.mark.parametrize(
    ("readings", "code"),
    [
        # Every unit was read once: between and within cannot be told apart.
        ([[1.0, N], [2.0, N], [N, 3.0], [N, 5.0]], "stats-mixed-readings"),
        ([[1.0, 2.0], [2.0, N], [N, 3.0]], "stats-mixed-readings"),
        # Units differ by a constant, so nothing is left within them.
        ([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [5.0, N, 7.0], [4.0, 5.0, N]], "stats-zero-variance"),
        ([[1.0, 1.0], [1.0, 1.0], [1.0, N]], "stats-zero-variance"),
        # Units 9,000 times further apart than their readings: no minimum within the range searched.
        (
            [[9000.0 * u + (7 * u * k) % 5 for k in range(3)] for u in range(1, 8)],
            "stats-mixed-fit",
        ),
    ],
)
def test_readings_that_cannot_be_fitted_are_refused(readings: list[list[float]], code: str) -> None:
    with pytest.raises(PreparationError) as refused:
        MIXED.compute(
            Inputs(
                [], samples=tuple(readings), labels=("a",) * len(readings), times=("0", "1", "2")
            )
        )
    assert refused.value.code == code


def test_readings_too_sparse_for_the_approximation_are_refused() -> None:
    # The fit converges, but Kenward and Roger's scale is negative: R reports F = -0.009, p = 1.
    readings = [
        [N, -7.899, -7.938],
        [-4.421, N, N],
        [-3.916, N, -5.024],
        [N, -5.212, -4.478],
        [N, -3.468, N],
        [N, -5.315, -6.039],
    ]
    with pytest.raises(PreparationError) as refused:
        MIXED.compute(
            Inputs([], samples=tuple(readings), labels=tuple("aabbbb"), times=("0", "1", "2"))
        )
    assert refused.value.code == "stats-mixed-readings"
