"""The location tests against R's answer keys (scripts/answer_keys/location.R).

Tolerance classes: closed-form and exact results agree to 1e-8 relative; the normal-approximation
Wilcoxon intervals and estimates are roots on a step function, which R finds to `tol.root`
(1e-4), so they agree to that.
"""

from __future__ import annotations

import csv
import json
from math import nextafter
from pathlib import Path
from typing import Any

import pytest

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.location import LOCATION
from labviz_api.engine.stats.methods.ranks import ROOT_TOL, rank_sum, signed_rank
from labviz_api.refusals import PreparationError

ROOT = Path(__file__).resolve().parents[1]
KEYS = json.loads((ROOT / "tests/fixtures/answer_keys/location.json").read_text(encoding="utf-8"))
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
# Reference data: file, group column, value column, pairing column.
DATA = {
    "R01": ("R01_two_groups_unpaired", "group", "value", None),
    "R02": ("R02_two_groups_skewed", "group", "count", None),
    "R03": ("R03_paired", "condition", "value", "slice"),
    "R04": ("R04_paired_nonnormal", "condition", "value", "mouse"),
    "R10": ("R10_technical_repeats", "group", "value", None),
    "R19": ("R19_normalised", "condition", "ratio", None),
}


def rows(name: str) -> list[dict[str, str]]:
    with (FIXTURES / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def inputs(case: dict[str, Any]) -> Inputs:
    options = {
        "mu": case["mu"],
        "alternative": case["alternative"],
        "confidence": case["confidence"],
    }
    method = METHODS[case["method"]]
    if case["inputs"]:
        given = case["inputs"]
        if method.family == "paired_readings":
            return Inputs(given["second"], given["first"], **options)
        return Inputs(given["x"], given.get("y"), **options)
    name, group, value, pair = DATA[case["data"]]
    table = rows(name)
    if method.family == "one_sample":
        return Inputs([float(r[value]) for r in table if r[group] == case["groups"][0]], **options)
    first, second = case["groups"]
    if case["data"] == "R10":
        # The test reads the animal means, as a chart of units does.
        means: dict[str, list[float]] = {}
        for r in table:
            means.setdefault(r["animal"], []).append(float(r[value]))
        group_of = {r["animal"]: r[group] for r in table}
        values = {a: sum(v) / len(v) for a, v in means.items()}
        x = [values[a] for a in values if group_of[a] == first]
        y = [values[a] for a in values if group_of[a] == second]
        return Inputs(x, y, **options)
    a = [r for r in table if r[group] == first]
    b = [r for r in table if r[group] == second]
    if pair:
        later = {r[pair]: float(r[value]) for r in b}
        # A paired test compares the second reading minus the first.
        return Inputs([later[r[pair]] for r in a], [float(r[value]) for r in a], **options)
    return Inputs([float(r[value]) for r in a], [float(r[value]) for r in b], **options)


def close(actual: float | None, expected: float | None, *, absolute: float | None = None) -> bool:
    if expected is None or actual is None:
        return actual is None and expected is None
    if absolute is not None:
        return abs(actual - expected) <= absolute
    return actual == pytest.approx(expected, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("case", KEYS["cases"], ids=lambda case: case["case"])
def test_each_method_matches_its_r_answer_key(case: dict[str, Any]) -> None:
    result = METHODS[case["method"]].compute(inputs(case))
    estimate = case["estimate"]
    # t.test reports both group means for two groups; LabViz reports their difference.
    if isinstance(estimate, list):
        estimate = estimate[0] - estimate[1]
    interval = case["interval"] or [None, None]
    rooted = result["exact"] is False
    absolute = ROOT_TOL if rooted else None
    assert close(result["statistic"]["value"], case["statistic"])
    assert close(result["df"], case["parameter"])
    assert close(result["p"], case["p"])
    assert close(result["estimate"]["value"], estimate, absolute=absolute)
    assert close(result["estimate"]["lower"], interval[0], absolute=absolute)
    assert close(result["estimate"]["upper"], interval[1], absolute=absolute)
    # R's method name says when it used the exact distribution.
    if result["exact"] is not None:
        assert result["exact"] == ("exact" in case["rMethod"])


@pytest.mark.parametrize(
    ("method", "values"),
    [
        ("one_sample_t", Inputs([0.1] * 3)),
        ("one_sample_t", Inputs([0.1, 0.1, nextafter(0.1, 1)])),
        ("paired_t", Inputs([0.1] * 3, [0.3] * 3)),
        ("welch_t", Inputs([0.1] * 6, [0.1] * 3)),
        ("student_t", Inputs([0.1] * 3, [0.3] * 3)),
    ],
)
def test_t_tests_refuse_effectively_constant_data(method: str, values: Inputs) -> None:
    with pytest.raises(PreparationError) as refused:
        METHODS[method].compute(values)
    assert refused.value.code == "stats-zero-variance"


def test_the_keys_cover_every_location_method_and_both_wilcoxon_routes() -> None:
    covered = {case["method"] for case in KEYS["cases"]}
    assert covered == {entry.key for entry in LOCATION}
    routes = {
        ("exact" in case["rMethod"]) for case in KEYS["cases"] if "Wilcoxon" in case["rMethod"]
    }
    assert routes == {True, False}


def test_a_very_small_p_of_a_rank_test_is_not_zero() -> None:
    # R takes the two-sided p from 1 and prints 0 here; its one-sided p comes from the tail:
    # x <- 1:80 + 100; y <- 1:80; 2 * wilcox.test(x, y, alternative = "greater")$p.value and
    # 2 * wilcox.test(1:80 / 7, alternative = "greater", exact = FALSE)$p.value (R 4.6.2; the
    # correction for continuity is the same on both sides).
    high, low = [float(i + 100) for i in range(1, 81)], [float(i) for i in range(1, 81)]
    for first, second in ((high, low), (low, high)):
        assert rank_sum(first, second).p == pytest.approx(9.385827100658e-28, rel=1e-10)
    assert signed_rank([value / 7 for value in low], 0.0).p == pytest.approx(
        7.999532481409e-15, rel=1e-10
    )
