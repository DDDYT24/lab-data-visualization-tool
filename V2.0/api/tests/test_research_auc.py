from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from scipy.stats import f_oneway
from test_research_charts import prepared_csv

from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart

REFERENCE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25/R12_time_course.csv"
ANSWER_KEY = Path(__file__).parent / "fixtures/answer_keys/auc.json"


def chart(body: str, auc: dict[str, Any], *, test: Any = None, **mapping: str) -> dict[str, Any]:
    return compute_chart(
        prepared_csv(body, **mapping),
        ScientificChartSpec.model_validate(
            {
                "kind": "xy",
                "auc": auc,
                "test": test,
            }
        ),
    )


def reference(baseline: str, *, compare: bool = False) -> dict[str, Any]:
    return chart(
        REFERENCE.read_text(encoding="utf-8"),
        {"baseline": baseline, "value": 120 if baseline == "value" else None},
        test={"method": "welch_anova"} if compare else None,
        value="glucose",
        x="time_min",
        sample="animal",
        experimentalUnit="animal",
        group="group",
    )


@pytest.mark.parametrize(
    ("baseline", "expected"),
    [
        ("zero", 27377.25),
        ("first", 16829.25),
        ("value", 12977.25),
    ],
)
def test_r12_area_per_animal(baseline: str, expected: float) -> None:
    result = reference(baseline)
    units = result["auc"]["units"]
    assert len(units) == 24
    unit = next(row for row in units if row["experimentalUnit"] == "g1-1")
    assert unit["area"] == pytest.approx(expected)
    assert unit["x"] == [0, 15, 30, 60, 90, 120]
    assert len(unit["inputObservationIds"]) == 6
    assert {ref for row in units for ref in row["inputObservationIds"]} == {
        point["observation"]["id"] for point in result["points"]
    }
    assert "Signed trapezoidal AUC" in build_research_plan(result)["disclosures"][-1]


def test_r12_group_comparison_counts_one_area_per_animal() -> None:
    result = reference("first", compare=True)
    analysis = result["analysis"]
    assert analysis["method"] == "welch_anova"
    assert analysis["inputTransform"] == "signed-trapezoidal-auc"
    assert analysis["parameters"]["auc"] == {"baseline": "first", "value": None}
    assert analysis["analysisUnit"] == "experimental_unit"
    assert analysis["observationCount"] == 144
    assert analysis["independentUnitCount"] == 24
    groups = [item["group"] for item in analysis["groups"]]
    assert [item["n"] for item in analysis["groups"]] == [8, 8, 8]
    units = result["auc"]["units"]
    samples = [[row["area"] for row in units if row["group"] == group] for group in groups]
    expected = f_oneway(*samples, equal_var=False)
    numbers = analysis["result"]
    assert numbers["statistic"]["value"] == pytest.approx(expected.statistic)
    assert numbers["p"] == pytest.approx(expected.pvalue)
    assert analysis["assumptions"] is not None


def test_auc_orders_times_averages_declared_repeats_and_preserves_negative_area() -> None:
    result = chart(
        "u,t,r,v\nmouse,3,1,0\nmouse,0,1,4\nmouse,3,2,2\nmouse,1,1,3\n",
        {"baseline": "first"},
        x="t",
        sample="u",
        experimentalUnit="u",
        technicalRepeat="r",
    )
    (unit,) = result["auc"]["units"]
    # (0, -1, -3) at x=(0, 1, 3) gives -0.5 and -4.
    assert unit["area"] == -4.5
    assert unit["baseline"] == 4.0
    assert len(unit["inputObservationIds"]) == 4


@pytest.mark.parametrize(
    ("body", "mapping", "test", "code"),
    [
        ("u,t,v\na,0,3\na,1,4\n", {}, None, "chart-unknown-summary-unit"),
        (
            "u,t,v\na,0,3\nb,1,4\n",
            {"sample": "u", "experimentalUnit": "u"},
            None,
            "auc-too-few-times",
        ),
        (
            "u,t,v\na,0,3\na,1,4\na,1,5\n",
            {"sample": "u", "experimentalUnit": "u"},
            None,
            "chart-ambiguous-repeat",
        ),
        ("u,t,v\na,0,3\na,1,4\n", {}, {"method": "pearson"}, "auc-test-kind"),
        (
            "u,g,t,v\na,A,0,1\na,A,2,3\nb,B,0,1\nb,B,3,3\n",
            {"sample": "u", "experimentalUnit": "u", "group": "g"},
            {"method": "welch_t"},
            "auc-window-mismatch",
        ),
    ],
)
def test_auc_refusals(body: str, mapping: dict[str, str], test: Any, code: str) -> None:
    with pytest.raises(PreparationError) as error:
        chart(body, {}, x="t", test=test, **mapping)
    assert error.value.code == code


@pytest.mark.parametrize(
    "auc",
    [
        {"baseline": "value"},
        {"baseline": "first", "value": 1},
        {"baseline": "value", "value": float("nan")},
    ],
)
def test_auc_baseline_requires_a_finite_constant_only_when_selected(auc: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScientificChartSpec.model_validate({"kind": "xy", "auc": auc})


def test_r_auc_answer_keys() -> None:
    if not ANSWER_KEY.exists():
        pytest.skip("R AUC answer key has not been generated")
    cases = json.loads(ANSWER_KEY.read_text(encoding="utf-8"))["cases"]
    for case in cases:
        if "baseline" in case:
            rows = reference(case["baseline"])["auc"]["units"]
            actual = {(row["experimentalUnit"], row["group"]): row["area"] for row in rows}
            expected = {(row["unit"], row["group"]): row["area"] for row in case["units"]}
            assert actual == pytest.approx(expected, rel=1e-12)
        else:
            numbers = reference("first", compare=True)["analysis"]["result"]
            assert numbers["statistic"]["value"] == pytest.approx(case["statistic"], rel=1e-10)
            assert numbers["df"] == pytest.approx(case["parameter"], rel=1e-10)
            assert numbers["p"] == pytest.approx(case["p"], rel=1e-10)
