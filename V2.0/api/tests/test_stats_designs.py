"""Two factors and repeated measures against R's answer keys.

Keys: scripts/answer_keys/two_factor.R (`car::Anova` type 3, emmeans) and repeated.R
(`afex::aov_car` with the Greenhouse-Geisser correction, emmeans' multivariate model). Both are
closed form: 1e-8 relative (measured on 2026-11-29: within 2e-13 absolute on every number).
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from scipy import stats

from labviz_api.engine.stats.methods import METHODS, Inputs

ROOT = Path(__file__).resolve().parents[1]
KEYS = ROOT / "tests/fixtures/answer_keys"
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
TWO = json.loads((KEYS / "two_factor.json").read_text(encoding="utf-8"))["cases"]
REPEATED = json.loads((KEYS / "repeated.json").read_text(encoding="utf-8"))["cases"]
ADJUSTMENTS = ("holm", "sidak", "bonferroni", "bh")
ROW_FIELDS = ("estimate", "lower", "upper", "statistic", "df", "p", "pUnadjusted")


def rows(name: str) -> list[dict[str, str]]:
    with (FIXTURES / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float) -> bool:
    return actual == pytest.approx(expected, rel=1e-8, abs=1e-12)


def two_factor(case: dict[str, Any], adjustment: str) -> Inputs:
    if case["rows"] is None:
        data = [(r["genotype"], r["treatment"], float(r["value"])) for r in rows("R09_two_factor")]
    else:
        data = [(r["a"], r["b"], r["value"]) for r in case["rows"]]
    cells = [(a, b) for a in case["groups"] for b in case["levels"]]
    return Inputs(
        [],
        samples=tuple([v for a, b, v in data if (a, b) == cell] for cell in cells),
        labels=tuple(a for a, _ in cells),
        factor_b=tuple(b for _, b in cells),
        comparisons="within_group",
        adjustment=adjustment,  # type: ignore[arg-type]
    )


def repeated(case: dict[str, Any], adjustment: str) -> Inputs:
    data = rows("R12_time_course")
    group = {r["animal"]: r["group"] for r in data}
    value = {(r["animal"], r["time_min"]): float(r["glucose"]) for r in data}
    units = [u for g in case["groups"] for u in case["units"] if group[u] == g]
    return Inputs(
        [],
        samples=tuple([value[u, t] for t in case["times"]] for u in units),
        labels=tuple(group[u] for u in units),
        times=tuple(case["times"]),
        comparisons="per_time" if case["comparisons"] else "none",
        adjustment=adjustment,  # type: ignore[arg-type]
    )


def check_effects(actual: list[dict[str, Any]], expected: list[dict[str, Any]]) -> None:
    assert [e["term"] for e in actual] == [e["term"] for e in expected]
    for mine, theirs in zip(actual, expected, strict=True):
        assert close(mine["statistic"]["value"], theirs["statistic"])
        assert close(mine["p"], theirs["p"])
        assert close(mine["sumOfSquares"], theirs["sumOfSquares"])
        assert all(close(a, b) for a, b in zip(mine["df"], theirs["df"], strict=True))
        for field in ("epsilon", "pUncorrected"):
            if theirs.get(field) is not None:
                assert close(mine[field], theirs[field])


def check_rows(actual: dict[str, Any], expected: list[dict[str, Any]], adjustment: str) -> None:
    assert actual["adjustment"] == adjustment
    assert actual["intervalAdjustment"] == ("sidak" if adjustment == "sidak" else "bonferroni")
    keyed = {(str(row["at"]), tuple(row["groups"])): row for row in expected}
    assert len(actual["rows"]) == len(keyed)
    for row in actual["rows"]:
        theirs = keyed[(str(row["at"]), tuple(row["groups"]))]
        assert all(close(row[field], theirs[field]) for field in ROW_FIELDS)


@pytest.mark.parametrize("adjustment", ADJUSTMENTS)
@pytest.mark.parametrize("case", TWO, ids=lambda case: case["case"])
def test_two_way_anova_and_its_comparisons_match_r(case: dict[str, Any], adjustment: str) -> None:
    result = METHODS["two_way_anova"].compute(two_factor(case, adjustment))
    assert result["statistic"] is None and result["p"] is None
    assert result["levels"] == case["levels"]
    check_effects(result["effects"], case["effects"])
    check_rows(result["comparisons"], case["comparisons"][adjustment], adjustment)


@pytest.mark.parametrize("adjustment", ADJUSTMENTS)
@pytest.mark.parametrize("case", REPEATED, ids=lambda case: case["case"])
def test_repeated_measures_and_their_comparisons_match_r(
    case: dict[str, Any], adjustment: str
) -> None:
    result = METHODS["repeated_anova"].compute(repeated(case, adjustment))
    assert result["levels"] == case["times"]
    check_effects(result["effects"], case["effects"])
    if case["comparisons"] is None:
        assert result["comparisons"] is None
    else:
        check_rows(result["comparisons"], case["comparisons"][adjustment], adjustment)


@pytest.mark.parametrize("adjustment", ADJUSTMENTS)
@pytest.mark.parametrize("which", ["levels_all", "levels_first"])
@pytest.mark.parametrize("case", REPEATED, ids=lambda case: case["case"])
def test_levels_compared_within_each_group_match_r(
    case: dict[str, Any], which: str, adjustment: str
) -> None:
    inputs = replace(repeated(case, adjustment), comparisons=which)  # type: ignore[arg-type]
    result = METHODS["repeated_anova"].compute(inputs)
    assert result["comparisons"]["method"] == which
    key = case["levelsAll" if which == "levels_all" else "levelsFirst"]
    check_rows(result["comparisons"], key[adjustment], adjustment)


def test_levels_of_one_group_are_paired_t_tests() -> None:
    (case,) = [case for case in REPEATED if len(case["groups"]) == 1]
    inputs = replace(repeated(case, "bonferroni"), comparisons="levels_first")
    for k, row in enumerate(METHODS["repeated_anova"].compute(inputs)["comparisons"]["rows"], 1):
        paired = stats.ttest_rel(
            [unit[k] for unit in inputs.samples], [u[0] for u in inputs.samples]
        )
        assert close(row["statistic"], paired.statistic) and close(
            row["pUnadjusted"], paired.pvalue
        )


def test_unequal_cells_make_type_ii_and_iii_differ() -> None:
    """R09's cells are 6, 6, 6 and 5: Type III is what is reported (car's Type II gives 2002.3)."""
    (case,) = [case for case in TWO if case["data"] == "R09"]
    result = METHODS["two_way_anova"].compute(two_factor(case, "holm"))
    assert result["effects"][0]["sumOfSquares"] == pytest.approx(1950.4673, rel=1e-7)


def test_two_readings_are_the_paired_t_test_squared() -> None:
    first, second = [1.0, 2.0, 0.5, 1.6], [2.5, 2.9, 2.2, 2.0]
    result = METHODS["repeated_anova"].compute(
        Inputs(
            [],
            samples=tuple([a, b] for a, b in zip(first, second, strict=True)),
            labels=("a",) * 4,
            times=("0", "1"),
        )
    )
    (effect,) = result["effects"]
    paired = stats.ttest_rel(second, first)
    assert effect["epsilon"] == pytest.approx(1.0)
    assert effect["statistic"]["value"] == pytest.approx(paired.statistic**2, rel=1e-12)
    assert effect["p"] == pytest.approx(paired.pvalue, rel=1e-10)
