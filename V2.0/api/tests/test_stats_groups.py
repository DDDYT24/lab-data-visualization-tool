"""Several groups and their comparisons against R's answer keys (scripts/answer_keys/groups.R).

Tolerance classes, measured on 2026-11-29 (SciPy 1.18.0 against R 4.6.2):
- omnibus tests, Dunn's z and the adjustments are closed form: 1e-8 relative;
- Tukey-Kramer and Games-Howell integrate the studentized range (SciPy and R's `ptukey`
  differently): p within 1e-8 and intervals within 1e-5 absolute (measured 6.4e-12 and 2.7e-8 for
  Tukey, 4.8e-9 and 9.0e-7 for Games-Howell);
- R integrates Dunnett's multivariate t at random and LabViz does not: p and intervals within 1e-3
  absolute (measured 1.4e-4 and 4.5e-4). The printed tables of Dunnett (1964) are the second key.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from scipy import stats

from labviz_api.engine.stats.methods import METHODS, Inputs, groups
from labviz_api.engine.stats.methods import dunnett as dunnett_module
from labviz_api.engine.stats.methods.adjust import adjust
from labviz_api.engine.stats.methods.base import Alternative, Comparisons
from labviz_api.engine.stats.methods.dunnett import ControlComparisons, dunnett
from labviz_api.refusals import PreparationError

ROOT = Path(__file__).resolve().parents[1]
KEYS = json.loads((ROOT / "tests/fixtures/answer_keys/groups.json").read_text(encoding="utf-8"))
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
DATA: dict[str, tuple[str, str, Comparisons]] = {
    "R05": ("R05_treatments_vs_control", "treatment", "dunnett"),
    "R06": ("R06_all_pairs", "treatment", "tukey"),
    "R07": ("R07_unequal_variances", "group", "games_howell"),
    "R08": ("R08_groups_nonnormal", "group", "dunn"),
}
# The absolute tolerance of a comparison's numbers, by comparison method.
INTEGRATED = {"tukey": (1e-8, 1e-5), "games_howell": (1e-8, 1e-5), "dunnett": (1e-3, 1e-3)}
CASES = [case for case in KEYS["cases"] if case["method"] != "adjust"]


@pytest.mark.parametrize("comparisons", ["tukey", "dunnett"])
def test_pooled_anova_refuses_constant_groups_before_follow_ups(comparisons: Comparisons) -> None:
    data = Inputs([], samples=([0.1] * 3, [0.3] * 3), labels=("A", "B"), comparisons=comparisons)
    with pytest.raises(PreparationError) as refused:
        METHODS["one_way_anova"].compute(data)
    assert refused.value.code == "stats-zero-variance"


def inputs(case: dict[str, Any]) -> Inputs:
    name, column, comparisons = DATA[case["data"]]
    with (FIXTURES / f"{name}.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = tuple(case["groups"])
    samples = tuple([float(r["value"]) for r in rows if r[column] == label] for label in labels)
    return Inputs(
        [],
        samples=samples,
        labels=labels,
        comparisons=comparisons,
        adjustment=case.get("adjustment", "holm"),
    )


def near(actual: float | None, expected: float | None, absolute: float | None) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if absolute is None:
        return actual == pytest.approx(expected, rel=1e-8, abs=1e-14)
    return abs(actual - expected) <= absolute


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_each_omnibus_test_and_its_comparisons_match_r(case: dict[str, Any]) -> None:
    given = inputs(case)
    result = METHODS[case["method"]].compute(given)
    assert near(result["statistic"]["value"], case["statistic"], None)
    assert all(near(a, b, None) for a, b in zip(result["df"], case["parameter"], strict=True))
    assert near(result["p"], case["p"], None)
    rows = {tuple(row["groups"]): row for row in result["comparisons"]["rows"]}
    assert len(rows) == len(case["comparisons"])
    p_tol, interval_tol = INTEGRATED.get(given.comparisons, (None, None))
    for expected in case["comparisons"]:
        row = rows[tuple(expected["groups"])]
        assert near(row["p"], expected["p"], p_tol)
        if expected["estimate"] is not None:
            assert near(row["estimate"], expected["estimate"], None)
            assert near(row["lower"], expected["lower"], interval_tol)
            assert near(row["upper"], expected["upper"], interval_tol)
        if expected["statistic"] is not None:
            assert near(row["statistic"], expected["statistic"], None)


# Dunnett (1964), Biometrics 20:482, Tables II and III: two-sided critical values for this many
# groups of the control's size, by confidence and degrees of freedom.
COMPARED = (*range(1, 13), 15, 20)
PRINTED = {
    (0.95, 5): "2.57 3.03 3.29 3.48 3.62 3.73 3.82 3.90 3.97 4.03 4.09 4.14 4.26 4.42",
    (0.95, 10): "2.23 2.57 2.76 2.89 2.99 3.07 3.14 3.19 3.24 3.29 3.33 3.36 3.45 3.57",
    (0.95, 20): "2.09 2.38 2.54 2.65 2.73 2.80 2.86 2.90 2.95 2.98 3.02 3.05 3.12 3.22",
    (0.99, 5): "4.03 4.63 4.98 5.22 5.41 5.56 5.69 5.80 5.89 5.98 6.05 6.12 6.30 6.52",
    (0.99, 10): "3.17 3.53 3.74 3.88 3.99 4.08 4.16 4.22 4.28 4.33 4.37 4.42 4.52 4.65",
    (0.99, 20): "2.85 3.13 3.29 3.40 3.48 3.55 3.60 3.65 3.69 3.73 3.77 3.80 3.87 3.97",
}


@pytest.mark.parametrize(("confidence", "df"), PRINTED)
def test_dunnett_gives_the_critical_values_of_the_printed_tables(
    confidence: float, df: int
) -> None:
    # Two decimals are printed; the row for 99 % and 5 df is up to one more unit too high.
    slack = 0.011 if (confidence, df) == (0.99, 5) else 0.0052
    for k, printed in zip(COMPARED, PRINTED[confidence, df].split(), strict=True):
        joint = ControlComparisons([4] * k, 4, df, two_sided=True)
        assert joint.critical(confidence) == pytest.approx(float(printed), abs=slack), k


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_dunnett_agrees_with_scipys_p_in_unequal_groups(alternative: Alternative) -> None:
    control = [4.1, 5.0, 4.6, 5.3, 4.9, 4.4, 5.1]
    samples = [[5.6, 6.1, 5.2], [4.2, 4.9, 3.8, 4.5, 4.0], [5.5, 4.8, 6.0, 5.9]]
    expected = stats.dunnett(*samples, control=control, alternative=alternative, rng=1)
    rows = dunnett(samples, control, alternative, 0.95)
    assert [row["statistic"] for row in rows] == pytest.approx(list(expected.statistic), rel=1e-12)
    assert [row["p"] for row in rows] == pytest.approx(list(expected.pvalue), abs=1e-3)
    for row in rows:
        assert (row["lower"] is None, row["upper"] is None) == (
            alternative == "less",
            alternative == "greater",
        )


@pytest.mark.parametrize("two_sided", [True, False])
def test_dunnett_has_points_enough_for_a_tiny_control(
    monkeypatch: pytest.MonkeyPatch, two_sided: bool
) -> None:
    # The control's deviation then decides nearly alone, and the integrand is almost a step.
    def critical() -> float:
        return ControlComparisons([50_000] * 2, 2, 99_999, two_sided).critical(0.9)

    found = critical()
    monkeypatch.setattr(dunnett_module, "SHIFT_POINTS", 4 * dunnett_module.SHIFT_POINTS + 1)
    assert found == pytest.approx(critical(), abs=1e-9)
    assert found > stats.t.isf(0.05 if two_sided else 0.1, 99_999)


def test_the_interval_of_dunnett_and_its_p_say_the_same() -> None:
    # The limit nearest zero is zero where p is one minus the confidence.
    control, sample = [1.0, 2.0, 3.0, 4.0], [3.0, 4.5, 5.0, 6.0]
    others = [[1.5, 2.5, 3.5, 2.0], [2.0, 2.5, 3.0, 4.0]]
    p = dunnett([sample, *others], control, "two-sided", 0.95)[0]["p"]
    assert p is not None
    row = dunnett([sample, *others], control, "two-sided", 1 - p)[0]
    assert row["lower"] == pytest.approx(0, abs=1e-7)


def test_the_adjustments_match_p_adjust() -> None:
    (case,) = [case for case in KEYS["cases"] if case["method"] == "adjust"]
    for method, expected in case["adjusted"].items():
        assert adjust(case["p"], method) == pytest.approx(expected, rel=1e-12)


def test_an_omnibus_test_alone_lists_no_comparisons() -> None:
    case = CASES[0]
    given = inputs(case)
    alone = METHODS[case["method"]].compute(Inputs([], samples=given.samples, labels=given.labels))
    assert alone["comparisons"] is None


@pytest.mark.parametrize("k", [3, 12])
@pytest.mark.parametrize("df", [1.0, 1.5, 4.2, 60.0, 1e4])
def test_the_fast_studentized_range_is_scipys(k: int, df: float) -> None:
    for q in (2.5, 6.0, 25.0):
        expected = float(stats.studentized_range.sf(q, k, df))
        assert groups._range_sf(q, k, df) == pytest.approx(expected, rel=1e-8, abs=1e-11)
