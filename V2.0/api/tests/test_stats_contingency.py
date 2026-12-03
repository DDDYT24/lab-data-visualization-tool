"""Count-table entry and results against fisher.test and chisq.test."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.contingency import FISHER_MAX_TOTAL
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
    assert method.family == "contingency" and method.version == "1"
    counts = tuple(tuple(row) for row in case["counts"])
    assert sum(map(sum, counts)) <= FISHER_MAX_TOTAL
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


@pytest.mark.parametrize("width", [2, 3])
def test_fisher_cap_and_chi_square_alternative(width: int) -> None:
    first = (2,) + (0,) * (width - 2) + (1,)
    second = (0,) + (1,) * (width - 2) + (FISHER_MAX_TOTAL - width - 1,)
    counts = (first, second)
    assert sum(map(sum, counts)) == FISHER_MAX_TOTAL
    result = METHODS["fisher_exact"].compute(Inputs([], counts=counts))
    assert result["exact"] is True
    assert 0 < result["p"] <= 1

    over = Inputs([], counts=(first, (*second[:-1], second[-1] + 1)))
    with pytest.raises(PreparationError) as refusal:
        METHODS["fisher_exact"].compute(over)
    assert refusal.value.code == "contingency-fisher-too-large"
    assert refusal.value.params == {"limit": FISHER_MAX_TOTAL}
    assert 0 <= METHODS["chi_square"].compute(over)["p"] <= 1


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


def test_r17_preview_and_export_share_the_plan(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/table/chart"
        body = {"cells": r17_grid(), "style": "percent_stacked"}
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        plan = response.json()["plan"]
        signatures = {"png": b"\x89PNG", "svg": b"<?xml", "pdf": b"%PDF"}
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
