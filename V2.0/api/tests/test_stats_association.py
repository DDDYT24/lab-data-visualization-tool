"""Association and the assumption checks against R's answer keys.

Keys: scripts/answer_keys/association.R.
All closed form or exact: 1e-8 relative (measured on 2026-11-29: within 4e-14 absolute). Spearman
follows `cor.test`'s default up to 9 pairs without ties (exact) and `exact = FALSE` beyond it, where
R's default Edgeworth series reaches 0 (kept in the key as `pDefault`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.association import _at_least
from labviz_api.engine.stats.methods.assumptions import checks, equal_spread, normality

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
CASES = {
    case["case"]: case
    for case in json.loads(
        (ROOT / "tests/fixtures/answer_keys/association.json").read_text(encoding="utf-8")
    )["cases"]
}
CORRELATIONS = [case for case in CASES.values() if case["method"] in {"pearson", "spearman"}]


def rows(name: str) -> list[dict[str, str]]:
    with (FIXTURES / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual: float | None, expected: float | None) -> bool:
    if expected is None:
        return actual is None
    return actual == pytest.approx(expected, rel=1e-8, abs=1e-14)


@pytest.mark.parametrize("case", CORRELATIONS, ids=lambda case: case["case"])
def test_each_correlation_matches_cor_test(case: dict[str, Any]) -> None:
    if case["inputs"]:
        x, y = case["inputs"]["x"], case["inputs"]["y"]
    else:
        table = rows("R18_association")
        x = [float(r["predictor"]) for r in table]
        y = [float(r["response"]) for r in table]
    given = Inputs(x, y, alternative=case["alternative"], confidence=case["confidence"])
    result = METHODS[case["method"]].compute(given)
    assert close(result["statistic"]["value"], case["statistic"])
    assert close(result["p"], case["p"])
    assert close(result["estimate"]["value"], case["estimate"])
    interval = case["interval"] or [None, None]
    assert close(result["estimate"]["lower"], interval[0])
    assert close(result["estimate"]["upper"], interval[1])
    if case["method"] == "spearman":
        assert result["exact"] == (len(x) <= 9 and "ties" not in case["case"])


def test_spearman_does_not_report_r_s_zero_from_the_edgeworth_series() -> None:
    case = CASES["R18 Spearman"]
    assert case["pDefault"] == 0
    table = rows("R18_association")
    given = Inputs([float(r["predictor"]) for r in table], [float(r["response"]) for r in table])
    assert 0 < METHODS["spearman"].compute(given)["p"] < 1e-4


def test_the_exact_spearman_tails_are_as_89s() -> None:
    for point in CASES["AS 89"]["grid"]:
        n, q = point["n"], point["q"]
        mine = 1 - _at_least(n, q + 2) if point["lower"] else _at_least(n, q)
        assert mine == pytest.approx(point["p"], abs=1e-14), point


def test_shapiro_wilk_and_brown_forsythe_match_r() -> None:
    for expected in CASES["Shapiro-Wilk"]["tests"]:
        if expected["data"] == "synthetic":
            values = expected["values"]
        else:
            values = [
                float(r["value"])
                for r in rows(expected["data"])
                if r[expected["column"]] == expected["group"]
            ]
        result = normality(values)
        assert result is not None
        assert close(result["statistic"], expected["statistic"])
        assert close(result["p"], expected["p"])
    for expected in CASES["Brown-Forsythe"]["tests"]:
        table = rows(expected["data"])
        samples = [
            [float(r["value"]) for r in table if r[expected["column"]] == group]
            for group in expected["groups"]
        ]
        result = equal_spread(samples)
        assert result is not None
        assert close(result["statistic"], expected["statistic"])
        assert close(result["p"], expected["p"])
        assert result["df"] == expected["df"]


def test_a_check_that_cannot_be_computed_is_left_out() -> None:
    assert normality([1.0, 2.0]) is None
    assert normality([3.0, 3.0, 3.0]) is None
    assert equal_spread([[1.0, 2.0]]) is None
    assert equal_spread([[1.0, 2.0], [3.0]]) is None
    paired = checks([[0.1, 0.4, 0.2]], [{"group": "a"}], independent=False)
    assert paired["brownForsythe"] is None and paired["normality"][0]["n"] == 3
