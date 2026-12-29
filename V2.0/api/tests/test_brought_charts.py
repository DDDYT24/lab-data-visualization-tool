"""A figure that holds charts of other projects needs nothing of them afterwards."""

from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from test_count_figures import CELLS
from test_figure_layout import figure
from test_reproduction_bundle import same, saved_bundle
from test_table_projects import table_project
from test_template_difference import Lab, lab, source

from labviz_api.artifacts import local_artifact_store, sweep
from labviz_api.research_brought_charts import bring_chart

__all__ = ["lab"]

API = "/api/v1"


def other(lab: Lab, title: str) -> Lab:
    """Another project of the same person."""
    made = Lab.__new__(Lab)
    made.client, made.project = lab.client, table_project(lab.client, None, title=title)
    made.base = f"{API}/projects/{made.project}/research"
    return made


def bring(lab: Lab, there: Lab, chart: str) -> str:
    body = {"projectId": there.project, "chartId": chart}
    return str(lab.post("/figure-sources/project", body)["id"])


def catalog(lab: Lab) -> dict[str, dict[str, Any]]:
    charts = lab.client.get(lab.base + "/figure-sources").json()["charts"]
    return {chart["id"]: chart for chart in charts}


def test_charts_of_three_projects_make_one_figure_that_stays(lab: Lab, tmp_path: Path) -> None:
    own = lab.chart("R01", source("R01"))
    second, third = other(lab, "鼠肝"), other(lab, "Third")
    brought = [
        bring(lab, second, second.chart("R05", source("R05"))["id"]),
        bring(lab, third, third.chart("R12", source("R12"))["id"]),
    ]
    head = lab.head
    listed = catalog(lab)
    assert "origin" not in listed[own["id"]]
    assert [listed[key]["origin"]["title"] for key in brought] == ["鼠肝", "Third"]
    # They belong to figures: the charts beside the table and the project's picture stay its own.
    charts = lab.client.get(lab.base + "/charts").json()["charts"]
    assert [chart["id"] for chart in charts] == [own["id"]]
    summary = next(
        item
        for item in lab.client.get(f"{API}/projects").json()["projects"]
        if item["id"] == lab.project
    )
    assert own["id"] in summary["thumbnailUrl"]

    board = lab.board([own, *({"id": key} for key in brought)])
    before = lab.content(board)
    for there in (second, third):
        assert lab.client.delete(f"{API}/projects/{there.project}").status_code == 204
    database = lab.client.app.state.settings.database_path  # type: ignore[attr-defined]
    sweep(database, local_artifact_store(database))
    assert lab.head == head
    assert lab.content(board) == before
    assert len(same(saved_bundle(lab, board, tmp_path))) == 6
    # The data package has the rows of every project.
    checked = lab.post("/outputs/preview", {"boardId": board})
    frozen = {"token": checked["token"], "notes": checked["notes"], "reviewedIncludedData": True}
    made = lab.post("/outputs", frozen)["id"]
    package = lab.client.get(f"{lab.base}/outputs/{made}/download").content
    with zipfile.ZipFile(BytesIO(package)) as content:
        held = "".join(content.read(name).decode("utf8", "replace") for name in content.namelist())
    assert all(revision in held for revision in {listed[key]["revisionId"] for key in brought})
    lab.template(board)
    # A copy of the project keeps them, and where they come from.
    copy = lab.client.post(f"{API}/projects/{lab.project}/duplicate").json()["projectId"]
    copied = lab.client.get(f"{API}/projects/{copy}/research/figure-sources").json()["charts"]
    assert sorted(item["origin"]["title"] for item in copied if "origin" in item) == [
        "Third",
        "鼠肝",
    ]


def test_a_chart_is_brought_once_and_charts_of_one_table_fit_in_one_panel(lab: Lab) -> None:
    there = other(lab, "Other")
    first = there.chart("R01", source("R01"))
    violin = there.post("/charts", {"revisionId": first["revisionId"], "spec": {"kind": "violin"}})
    one, two = bring(lab, there, first["id"]), bring(lab, there, violin["id"])
    assert bring(lab, there, first["id"]) == one
    listed = catalog(lab)
    assert listed[one]["revisionId"] == listed[two]["revisionId"] != first["revisionId"]
    # Brought on from here, it still names the project it was made in.
    further = other(lab, "Further")
    assert catalog(further) == {}
    assert catalog_origin(further, bring(further, lab, one)) == "Other"
    # Brought back to where it was made, it is the chart that is there.
    assert bring(there, lab, one) == first["id"]
    assert set(catalog(there)) == {first["id"], violin["id"]}


def catalog_origin(lab: Lab, chart: str) -> str:
    return str(catalog(lab)[chart]["origin"]["title"])


def test_new_data_here_never_redraw_a_chart_of_another_project(lab: Lab) -> None:
    lab.chart("R01", source("R01"))
    # The same table under the same name: it could pass for an earlier version of the one here.
    there = other(lab, "Other")
    key = bring(lab, there, there.chart("R01", source("R01"))["id"])
    answer = lab.post("/figure-redraws", {"figure": figure([key], "A"), "revisionId": lab.head})
    assert answer["redrawn"] == [] and answer["charts"] == {}
    (kept,) = answer["kept"]
    assert (kept["panels"], kept["refusal"], kept["redrawable"]) == (["A"], None, True)


def test_a_count_chart_is_brought_with_its_cells(lab: Lab) -> None:
    there = other(lab, "Counts")
    made = there.post("/figure-sources/counts", {"cells": CELLS})["id"]
    key = bring(lab, there, made)
    assert bring(lab, there, made) == key
    assert catalog(lab)[key]["spec"]["title"] == "Alive / Dead (Control, Drug)"
    there.client.delete(f"{API}/projects/{there.project}")
    lab.board([{"id": key}])


def test_a_project_deleted_in_the_middle_gives_no_chart(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    there = other(lab, "Other")
    chart = there.chart("R01", source("R01"))["id"]
    real = bring_chart

    def late(*args: Any) -> str:
        assert lab.client.delete(f"{API}/projects/{there.project}").status_code == 204
        return real(*args)

    monkeypatch.setattr("labviz_api.research_figure_routes.bring_chart", late)
    body = {"projectId": there.project, "chartId": chart}
    refused = lab.client.post(lab.base + "/figure-sources/project", json=body)
    assert refused.json()["code"] == "chart-not-found"
    assert catalog(lab) == {}


@pytest.mark.parametrize("missing", ["chart", "project"])
def test_what_is_gone_is_refused_and_leaves_nothing(lab: Lab, missing: str) -> None:
    there = other(lab, "Other")
    chart = there.chart("R01", source("R01"))["id"]
    if missing == "project":
        lab.client.delete(f"{API}/projects/{there.project}")
    body = {"projectId": there.project, "chartId": "none" if missing == "chart" else chart}
    refused = lab.client.post(lab.base + "/figure-sources/project", json=body)
    assert refused.status_code in {404, 410}, refused.text
    assert refused.json()["code"] == f"{missing}-not-found"
    assert catalog(lab) == {}
