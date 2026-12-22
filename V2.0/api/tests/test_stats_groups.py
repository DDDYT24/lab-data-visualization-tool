"""Several groups and their comparisons against R's answer keys (scripts/answer_keys/groups.R).

Tolerance classes, measured on 2026-11-29 (SciPy 1.18.0 against R 4.6.2):
- omnibus tests, Dunn's z and the adjustments are closed form: 1e-8 relative;
- Tukey-Kramer and Games-Howell integrate the studentized range (SciPy and R's `ptukey`
  differently): p within 1e-8 and intervals within 1e-5 absolute (measured 6.4e-12 and 2.7e-8 for
  Tukey, 4.8e-9 and 9.0e-7 for Games-Howell);
- Dunnett integrates the multivariate t by randomized quasi-Monte Carlo on both sides: p and
  intervals within 1e-3 absolute (measured 1.6e-4 and 2.5e-4); its seed is fixed, so a result
  repeats.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from scipy import stats

from labviz_api.engine.stats.methods import METHODS, Inputs, groups
from labviz_api.engine.stats.methods.adjust import adjust
from labviz_api.engine.stats.methods.base import Comparisons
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


def inputs(case: dict[str, Any], seed: int = 20261129) -> Inputs:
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
        seed=seed,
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


def test_dunnett_repeats_for_its_seed() -> None:
    (case,) = [case for case in CASES if case["data"] == "R05"]
    first = METHODS["one_way_anova"].compute(inputs(case))
    assert METHODS["one_way_anova"].compute(inputs(case)) == first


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
