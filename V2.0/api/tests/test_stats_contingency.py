"""Count-table entry and results against fisher.test and chisq.test."""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from scipy import stats
from test_research_api import project, settings, unlock

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.contingency import FISHER_2X2_MAX_TOTAL, FISHER_MAX_TOTAL
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, plan_hash
from labviz_api.research_count_chart import CountChartRequest, count_chart
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.research_tests import TestSpec as ChartTestSpec
from labviz_api.research_tests import check_kind

KEY = Path(__file__).parent / "fixtures/answer_keys/contingency.json"
CASES = json.loads(KEY.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_contingency_matches_r(case: dict[str, Any]) -> None:
    method = METHODS[case["method"]]
    assert method.family == "contingency"
    assert method.version == ("2" if case["method"] == "fisher_exact" else "1")
    counts = tuple(tuple(row) for row in case["counts"])
    result = method.compute(Inputs([], counts=counts, yates=case.get("correct", True)))
    assert result["p"] == pytest.approx(case["p"], rel=1e-12, abs=1e-14)
    assert result["df"] == case["parameter"]
    if case["statistic"] is None:
        assert result["statistic"] is None
        assert result["exact"] is True
    else:
        assert result["statistic"]["name"] == case["statisticName"]
        assert result["statistic"]["value"] == pytest.approx(case["statistic"], rel=1e-12)
        assert result["yatesApplied"] is case["yatesApplied"]
        assert result["exact"] is False


def test_m3_grid_columns_are_groups_and_rows_are_outcomes() -> None:
    preview = read_pasted(
        TableRequest(
            table_type="contingency",
            row_header="Outcome",
            cells=[
                ["", " Control ", "Treat", ""],
                [" Better ", "2.0", "0"],
                ["Same", "0", "2"],
                ["Worse", "1", "1"],
                ["", "", ""],
            ],
        )
    )
    assert preview["refusal"] is None
    assert preview["cells"][0] == ["Outcome", "Control", "Treat"]
    assert preview["table"] == {
        "groups": ["Control", "Treat"],
        "outcomes": ["Better", "Same", "Worse"],
        "counts": ((2, 0, 1), (0, 2, 1)),
    }
    result = METHODS["fisher_exact"].compute(Inputs([], counts=preview["table"]["counts"]))
    assert result["p"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        ([], "contingency-empty"),
        ([["Pass", "", ""], ["Fail", "", ""]], "contingency-empty"),
        ([["Pass", "0", "0"], ["Fail", "0", "0"]], "contingency-empty"),
        ([["Pass", "-1", "2"], ["Fail", "2", "1"]], "contingency-negative"),
        ([["Pass", "0.5", "1"], ["Fail", "2", "1"]], "contingency-noninteger"),
        ([["Pass", "", "1"], ["Fail", "2", "1"]], "contingency-noninteger"),
        ([["Pass", "1", "2"], ["Fail", "0", "0"]], "contingency-zero-margin"),
        ([["Pass", "1", "2"]], "contingency-shape"),
        ([["Pass", "1", "2"], ["Pass", "2", "1"]], "contingency-outcomes"),
    ],
)
def test_invalid_grids_return_registered_refusals(rows: list[list[str]], code: str) -> None:
    request = TableRequest(table_type="contingency", cells=[["", "A", "B"], *rows])
    preview = read_pasted(request)
    assert preview["table"] is None
    assert preview["refusal"]["code"] == code


def test_fisher_2x2_can_exceed_the_permutation_limit() -> None:
    counts = ((2, 1), (0, 5))
    assert sum(map(sum, counts)) > FISHER_MAX_TOTAL
    result = METHODS["fisher_exact"].compute(Inputs([], counts=counts))
    assert result["exact"] is True
    assert result["p"] == pytest.approx(3 / 28)


def test_fisher_2x2_preserves_the_extreme_tail_at_the_limit() -> None:
    half = FISHER_2X2_MAX_TOTAL // 2
    counts = ((half, 0), (0, half))
    expected = float(Fraction(2, comb(2 * half, half)))
    result = METHODS["fisher_exact"].compute(Inputs([], counts=counts))
    assert result["exact"] is True
    assert result["p"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_fisher_2x2_matches_an_integer_tail_at_the_limit() -> None:
    total = FISHER_2X2_MAX_TOTAL
    col = total // 3
    counts = ((3, 1), (col - 3, total - col - 1))
    weights = [comb(col, x) * comb(total - col, 4 - x) for x in range(5)]
    expected = Fraction(sum(weight for weight in weights if weight <= weights[3]), sum(weights))
    result = METHODS["fisher_exact"].compute(Inputs([], counts=counts))
    assert result["exact"] is True
    assert result["p"] == pytest.approx(float(expected), rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "counts",
    [
        ((1, 1), (1, FISHER_2X2_MAX_TOTAL - 2)),
        ((5_000_000_000, 5_000_000_000), (5_000_000_000, 5_000_000_000)),
    ],
)
def test_fisher_2x2_refuses_counts_above_the_safe_limit(
    counts: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    inputs = Inputs([], counts=counts)
    with pytest.raises(PreparationError) as refusal:
        METHODS["fisher_exact"].compute(inputs)
    assert refusal.value.code == "contingency-fisher-too-large"
    assert refusal.value.params == {"limit": FISHER_2X2_MAX_TOTAL}
    assert "Use Pearson's chi-square test." in str(refusal.value)
    assert 0 <= METHODS["chi_square"].compute(inputs)["p"] <= 1


@pytest.mark.parametrize("transpose", [False, True])
def test_fisher_cap_and_chi_square_alternative(transpose: bool) -> None:
    first = (2, 0, 1)
    counts: tuple[tuple[int, ...], ...] = (first, (0, 1, FISHER_MAX_TOTAL - 4))
    over: tuple[tuple[int, ...], ...] = (first, (0, 1, FISHER_MAX_TOTAL - 3))
    if transpose:
        counts = tuple(zip(*counts, strict=True))
        over = tuple(zip(*over, strict=True))
    assert sum(map(sum, counts)) == FISHER_MAX_TOTAL
    result = METHODS["fisher_exact"].compute(Inputs([], counts=counts))
    assert result["exact"] is True
    assert 0 < result["p"] <= 1

    assert sum(map(sum, over)) == FISHER_MAX_TOTAL + 1
    over_inputs = Inputs([], counts=over)
    with pytest.raises(PreparationError) as refusal:
        METHODS["fisher_exact"].compute(over_inputs)
    assert refusal.value.code == "contingency-fisher-too-large"
    assert refusal.value.params == {"limit": FISHER_MAX_TOTAL}
    assert "Use Pearson's chi-square test." in str(refusal.value)
    assert 0 <= METHODS["chi_square"].compute(over_inputs)["p"] <= 1


def test_contingency_cannot_run_on_a_measurement_chart() -> None:
    with pytest.raises(PreparationError) as refusal:
        check_kind(ChartTestSpec(method="fisher_exact"), "grouped_strip")
    assert refusal.value.code == "contingency-count-table"


def r17_grid() -> list[list[str]]:
    reference = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25/R17_proportions.csv"
    with reference.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    groups = list(dict.fromkeys(row["condition"] for row in rows))
    outcomes = list(dict.fromkeys(row["outcome"] for row in rows))
    counts = {(row["condition"], row["outcome"]): row["count"] for row in rows}
    return [["Outcome", *groups], *[[b, *(counts[a, b] for a in groups)] for b in outcomes]]


@pytest.mark.parametrize("style", ["stacked", "percent_stacked"])
def test_r17_count_chart_matches_the_r_answer_key(style: str) -> None:
    (reference,) = json.loads(KEY.with_name("contingency_r17.json").read_text(encoding="utf-8"))[
        "cases"
    ]
    chart = count_chart(CountChartRequest.model_validate({"cells": r17_grid(), "style": style}))
    result, plan = chart["analysis"], chart["plan"]
    assert result["statistic"]["value"] == pytest.approx(reference["statistic"], rel=1e-12)
    assert result["p"] == pytest.approx(reference["p"], rel=1e-12)
    assert result["df"] == reference["parameter"]
    assert result["yatesApplied"] is reference["yatesApplied"] is False
    assert RenderPlan.model_validate_json(json.dumps(plan)).plan_hash == plan_hash(plan)
    (panel,) = plan["panels"]
    assert [tick["label"] for tick in panel["axes"]["x"]["ticks"]] == reference["groups"]
    assert [entry["label"] for entry in panel["legend"]] == reference["outcomes"]
    expected = reference["percentages"] if style == "percent_stacked" else reference["counts"]
    lower, upper = panel["marks"]
    assert lower["y1"] == upper["y0"]
    for group, heights in enumerate(expected):
        assert [mark["y1"][group] - mark["y0"][group] for mark in panel["marks"]] == pytest.approx(
            heights
        )
    if style == "percent_stacked":
        assert upper["y1"] == [100, 100, 100]
    assert [note["text"] for note in panel["notes"]] == ["26 / 7", "20 / 28", "14 / 43"]
    for group, note in enumerate(panel["notes"]):
        assert upper["y1"][group] < note["y"] < panel["axes"]["y"]["domain"][1]


@pytest.mark.parametrize(
    ("counts", "minimum", "low_expected"),
    [
        (((1, 49, 50, 50, 50), (1, 49, 50, 50, 50)), 1, False),
        (((1, 49, 50, 50, 50), (0, 50, 50, 50, 50)), 0.5, True),
        (((2, 4, 50), (2, 4, 50)), 2, True),
    ],
)
def test_pearson_reports_expected_counts(
    counts: tuple[tuple[int, ...], ...], minimum: float, low_expected: bool
) -> None:
    cells = [["Outcome", "A", "B"]]
    cells += [[str(i), str(a), str(b)] for i, (a, b) in enumerate(zip(*counts, strict=True))]
    result = count_chart(CountChartRequest(cells=cells))["analysis"]
    assert result["method"] == "chi_square"
    assert result["minExpectedCount"] == pytest.approx(minimum)
    assert result["lowExpectedCounts"] is low_expected


def test_count_chart_api_accepts_fisher_and_enforces_its_existing_limit(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/table/chart"
        cells = [["Outcome", "A", "B"], ["Yes", "1", "8"], ["No", "9", "2"]]
        response = client.post(url, json={"cells": cells, "method": "fisher_exact"})
        assert response.status_code == 200, response.text
        result = response.json()["analysis"]
        expected = stats.fisher_exact([[1, 9], [8, 2]])
        assert result["method"] == "fisher_exact" and result["exact"]
        assert result["p"] == pytest.approx(expected.pvalue, rel=1e-12)
        assert result["statistic"] is result["df"] is None
        assert "minExpectedCount" not in result
        assert client.post(url, json={"cells": cells}).json()["analysis"]["method"] == "chi_square"
        cells[1][1] = str(FISHER_2X2_MAX_TOTAL)
        refused = client.post(url, json={"cells": cells, "method": "fisher_exact"})
        assert refused.status_code == 422
        assert refused.json()["code"] == "contingency-fisher-too-large"


def test_count_grid_refuses_underscores_in_numbers() -> None:
    cells = [["Outcome", "A", "B"], ["Yes", "1_5", "2"], ["No", "3", "4"]]
    result = read_pasted(TableRequest(table_type="contingency", cells=cells))
    assert result["refusal"]["code"] == "contingency-noninteger"


def test_r17_preview_and_export_share_the_plan(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/table/chart"
        body = {"cells": r17_grid(), "style": "percent_stacked"}
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        plan = response.json()["plan"]
        signatures = {"png": b"\x89PNG", "svg": b"<?xml", "pdf": b"%PDF", "tiff": b"II*\x00"}
        for format, signature in signatures.items():
            artifact = client.post(url, params={"format": format}, json=body)
            assert artifact.status_code == 200, artifact.text
            assert artifact.headers["X-LabViz-Plan-Hash"] == plan["planHash"]
            assert artifact.content.startswith(signature)
            if format == "svg":
                assert all(note["text"] in artifact.text for note in plan["panels"][0]["notes"])

        invalid = client.post(url, json={"cells": [["Outcome", "A", "B"], ["Yes", "-1", "1"]]})
        assert invalid.status_code == 422
        assert invalid.json()["code"] == "contingency-negative"
