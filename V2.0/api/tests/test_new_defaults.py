"""What a new chart gets when nobody chose: a mean with a named error, and words that inform."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_dates import pasted
from test_group_order import GROUPS, TUMOUR, drawn, new_chart, prepared, tumour
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_outputs import preview_output

from labviz_api.main import create_app
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_styles import PALETTE_COLORS

COLUMN = {
    "kind": "table_to_long",
    "tableType": "column",
    "blocks": [{"label": name, "columns": [name]} for name in ("B", "A")],
}
TYPED = {"value": "value", "group": "group", "sample": "sample", "experimentalUnit": "unit"}


def typed(rows: str, **mapping: str) -> dict[str, Any]:
    return prepared(f"B,A\n{rows}".encode(), {**TYPED, **mapping}, [COLUMN])


def test_the_first_chart_of_three_treatments_needs_no_repair(tmp_path: Path) -> None:
    """Finding F5 of the 2.7 plan: control last, two groups in one green, no mean, a warning."""
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research/charts"
        revision = applied(client, identifier, tumour(), {"mapping": TUMOUR})
        chart = client.post(base, json={"revisionId": revision, "spec": {}}).json()
        spec = chart["spec"]
        assert drawn(chart) == GROUPS
        assert (spec["summary"], spec["summaryUnit"]) == ("mean_sd", "experimental_unit")
        plan = client.get(f"{base}/{chart['id']}/plan").json()
        points = [m for m in plan["panels"][0]["marks"] if m["kind"] == "points"]
        assert [m["color"] for m in points] == PALETTE_COLORS["distinct_12"][:3]
        assert any("Mean ± SD" in line for line in plan["disclosures"])
        report = client.get(f"{base}/{chart['id']}/preflight").json()
        assert report["findings"] == []


@pytest.mark.parametrize("kind", ["grouped_strip", "bar_points", "violin"])
def test_a_grouped_chart_draws_the_mean_and_sd(kind: str) -> None:
    result = new_chart(prepared(tumour(), TUMOUR), kind=kind)
    assert result["spec"]["summary"] == "mean_sd"
    assert all(group["summaryN"] == 8 and group["error"] > 0 for group in result["groups"])


def test_a_choice_is_never_replaced() -> None:
    data = prepared(tumour(), TUMOUR)
    result = new_chart(data, summary="none", summaryUnit="observation")
    assert (result["spec"]["summary"], result["spec"]["summaryUnit"]) == ("none", "observation")
    assert new_chart(data, kind="box_points")["spec"]["summary"] == "none"


@pytest.mark.parametrize(
    ("rows", "summary"), [("1,2\n3,4\n5,6\n", "mean_sd"), ("1,2\n3,\n", "mean")]
)
def test_too_few_values_for_an_sd_are_drawn_as_a_mean(rows: str, summary: str) -> None:
    assert new_chart(typed(rows), kind="bar_points")["spec"]["summary"] == summary


def test_the_unit_is_the_one_the_data_declare() -> None:
    named = {"value": "volume", "group": "treatment"}
    readings = new_chart(prepared(tumour(), named))["spec"]
    assert (readings["summary"], readings["summaryUnit"]) == ("mean_sd", "observation")
    samples = new_chart(prepared(tumour(), {**named, "sample": "mouse"}))["spec"]
    assert samples["summaryUnit"] == "sample"
    # The same mouse read twice, and nothing says why: no mean is made up.
    twice = tumour() + b"\n" + tumour().split(b"\n", 1)[1]
    assert new_chart(prepared(twice, TUMOUR))["spec"]["summary"] == "none"


def y_title(result: dict[str, Any]) -> str:
    return str(build_research_plan(result)["panels"][0]["axes"]["y"]["title"])


def test_a_typed_table_names_its_axis_only_when_it_has_a_unit() -> None:
    rows = "1,2\n3,4\n5,6\n"
    assert y_title(new_chart(typed(rows))) == ""
    assert y_title(new_chart(typed(rows, defaultUnit="mV"))) == "mV"
    # A file's column has a name of its own.
    assert y_title(new_chart(prepared(tumour(), TUMOUR))) == "volume"
    # A spec saved by 2.6 keeps what it drew.
    assert y_title(compute_chart(typed(rows), ScientificChartSpec.model_validate({}))) == "value"


def test_an_output_leaves_a_unit_nobody_named_blank(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        revision = applied(client, identifier, tumour(), {"mapping": TUMOUR})
        chart = client.post(f"{base}/charts", json={"revisionId": revision, "spec": {}}).json()
        figure = {
            "schemaVersion": 2,
            "panels": [
                {"id": "p", "label": "A", "layers": [{"kind": "chart", "chartId": chart["id"]}]}
            ],
        }
        board = client.post(f"{base}/figure-boards", json=figure).json()["id"]
        output = preview_output(client, base, board)
        saved = client.post(
            f"{base}/outputs",
            json={
                "token": output["token"],
                "notes": output["notes"],
                "reviewedIncludedData": True,
            },
        ).json()
        content = client.get(f"{base}/outputs/{saved['id']}/download").content
        assert output["manifest"]["panels"][0]["unit"] is None
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            source = archive.read("panels/A-source.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(source)))
        assert len(rows) == 24
        assert {(row["unit"], row["reportedUnit"]) for row in rows} == {("", "")}


@pytest.mark.parametrize(
    ("names", "title"),
    [(["Signal"], "Signal"), (["Signal", "Noise"], ""), (["S" * 161], "")],
)
def test_the_one_series_of_an_xy_table_names_the_y_axis(names: list[str], title: str) -> None:
    data = pasted([["Time", *names]] + [[str(i)] * (len(names) + 1) for i in range(4)])
    assert y_title(new_chart(data, kind="xy")) == title
    assert y_title(new_chart(data, kind="xy", valueTitle="Voltage")) == "Voltage"
    assert y_title(new_chart(data, kind="grouped_strip")) == ""
