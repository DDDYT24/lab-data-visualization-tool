"""Saving a counts or survival table never displaces the measurements or what is built on them."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock

from labviz_api.main import create_app

MEASUREMENTS = [["Control", "Drug"], ["1", "4"], ["2", "5"], ["3", "9"]]
TABLES = {
    "contingency": [
        ["Outcome", "A", "B"],
        ["Alive", "2", "3"],
        ["Dead", "1", "2"],
        ["Lost", "1", "5"],
    ],
    "survival": [["time", "event", "group"], ["1", "1", "A"], ["2", "0", "A"], ["3", "1", "B"]],
}
STRUCK = {"contingency": [[3, 1], [3, 2]], "survival": [[2, 0]]}
CHART_TABLES = pytest.mark.parametrize("kind", TABLES)


class Research:
    """The research page of one project, as the browser uses it."""

    def __init__(self, client: TestClient, identifier: str) -> None:
        self.client = client
        self.url = f"/api/v1/projects/{identifier}/research"

    def send(self, method: str, path: str, **request: Any) -> Any:
        response = self.client.request(method, self.url + path, **request)
        assert response.status_code == 200, response.text
        return response.json()

    def view(self) -> dict[str, Any]:
        return dict(self.send("GET", ""))

    def save(
        self, kind: str, cells: list[list[str]], exclude: int | None = None, **table: Any
    ) -> dict[str, Any]:
        head = self.view()["revisionId"]
        read = self.send("POST", "/table", json={"tableType": kind, "cells": cells, **table})
        source = read.get("source") or read["table"]
        files = {"files": (source["name"], source["text"].encode())}
        form = {"plan": json.dumps(source["plan"])} | ({"expectedRevision": head} if head else {})
        preview = self.send("POST", "/preview", data=form, files=files)
        if exclude is not None:
            out = preview["data"]["observations"][exclude]["id"]
            plan = source["plan"] | {"exclusions": [{"observationId": out, "reason": "spilled"}]}
            preview = self.send(
                "POST", "/preview", data=form | {"plan": json.dumps(plan)}, files=files
            )
        body = {"token": preview["token"], "expectedRevision": head}
        return dict(self.send("POST", "/apply", json=body))

    def table(self, revision: str) -> dict[str, Any]:
        return dict(self.send("GET", "/table", params={"revision": revision})["table"])

    def chart(self, revision: str) -> Any:
        spec = {"kind": "grouped_strip", "title": "Kept"}
        return self.send("POST", "/charts", json={"revisionId": revision, "spec": spec})


def tables(view: dict[str, Any]) -> dict[str, str]:
    return {item["tableType"]: item["revisionId"] for item in view["tables"]}


@pytest.fixture
def research(tmp_path: Path) -> Any:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        yield Research(client, project(client))


@CHART_TABLES
def test_the_measurements_stay_current_with_charts_and_exclusions(
    research: Research, kind: str
) -> None:
    before = research.save("column", MEASUREMENTS, exclude=2)
    assert before["data"]["summary"]["excluded"] == 1 and before["tables"] == []
    chart = research.chart(before["revisionId"])

    after = research.save(kind, TABLES[kind], struck=STRUCK[kind])
    assert after["data"] == before["data"]
    assert (after["revisionId"], after["canUndo"]) == (before["revisionId"], before["canUndo"])
    # Usable at once: the grid of the measurements, the old chart and a new one from them.
    assert research.table(after["revisionId"])["cells"] == MEASUREMENTS
    listed = research.send("GET", "/charts")["charts"]
    assert [item["id"] for item in listed] == [chart["id"]]
    again = research.chart(after["revisionId"])
    assert again["resultSha256"] == chart["resultSha256"]

    saved = research.table(tables(after)[kind])
    assert (saved["cells"], saved["struck"]) == (TABLES[kind], STRUCK[kind])


@CHART_TABLES
def test_a_table_saved_again_is_the_one_that_opens(research: Research, kind: str) -> None:
    other = next(name for name in TABLES if name != kind)
    head = research.save("column", MEASUREMENTS)["revisionId"]
    first = tables(research.save(kind, TABLES[kind], struck=STRUCK[kind]))[kind]
    research.save(other, TABLES[other])
    view = research.save(kind, TABLES[kind])
    assert view["revisionId"] == head and tables(view).keys() == TABLES.keys()
    assert tables(view)[kind] != first and "struck" not in research.table(tables(view)[kind])
    assert "struck" in research.table(first)


def test_a_table_leaves_undo_and_redo_of_the_measurements_alone(research: Research) -> None:
    first = research.save("column", MEASUREMENTS)["revisionId"]
    second = research.save("column", [*MEASUREMENTS, ["8", "8"]])["revisionId"]
    undo = {"direction": "undo", "expectedRevision": second}
    assert research.send("POST", "/history", json=undo)["revisionId"] == first
    view = research.save("survival", TABLES["survival"])
    assert (view["revisionId"], view["canRedo"]) == (first, True)
    redo = {"direction": "redo", "expectedRevision": first}
    assert research.send("POST", "/history", json=redo)["revisionId"] == second


def step(research: Research, direction: str) -> dict[str, Any]:
    body = {"direction": direction, "expectedRevision": research.view()["revisionId"]}
    return dict(research.send("POST", "/history", json=body))


@pytest.mark.parametrize("again", TABLES)
def test_a_table_saved_after_undoing_the_measurements_keeps_the_way_back(
    research: Research, again: str
) -> None:
    first = research.save("contingency", TABLES["contingency"])["revisionId"]
    measured = [research.save("column", MEASUREMENTS)["revisionId"]]
    measured.append(research.save("column", [*MEASUREMENTS, ["8", "8"]])["revisionId"])
    step(research, "undo")
    assert step(research, "undo")["revisionId"] == first

    view = research.save(again, TABLES[again])
    saved = view["revisionId"]
    assert saved != first and tables(view)[again] == saved
    assert (view["canUndo"], view["canRedo"], view["measurementsId"]) == (True, True, None)
    for revision in measured:
        view = step(research, "redo")
        assert view["revisionId"] == view["measurementsId"] == revision
        # The table saved in between is kept beside the measurements.
        assert tables(view)[again] == saved
    assert view["canRedo"] is False
    assert step(research, "undo")["revisionId"] == measured[0]
    assert step(research, "undo")["revisionId"] == first
    assert step(research, "redo")["revisionId"] == measured[0]


def test_undoing_the_table_saved_in_between_keeps_the_way_back_too(research: Research) -> None:
    first = research.save("contingency", TABLES["contingency"])["revisionId"]
    measured = research.save("column", MEASUREMENTS)["revisionId"]
    step(research, "undo")
    saved = research.save("survival", TABLES["survival"])["revisionId"]
    assert step(research, "undo")["revisionId"] == first
    assert step(research, "redo")["revisionId"] == saved
    assert step(research, "redo")["revisionId"] == measured


def test_a_step_that_was_undone_does_not_come_back_over_a_newer_one(research: Research) -> None:
    """As in any editor. A redone table would hide the one saved after it."""
    cells = TABLES["contingency"]
    research.save("contingency", cells)
    research.save("contingency", [*cells[:-1], ["Lost", "9", "9"]])
    step(research, "undo")
    view = research.save("contingency", [*cells[:-1], ["Lost", "7", "7"]])
    assert view["canRedo"] is False
    # Measurements saved after undoing others take their place too.
    research.save("column", MEASUREMENTS)
    step(research, "undo")
    assert research.save("column", [*MEASUREMENTS, ["8", "8"]])["canRedo"] is False


@CHART_TABLES
def test_measurements_added_to_a_project_that_only_had_a_table(
    research: Research, kind: str
) -> None:
    only = research.save(kind, TABLES[kind], struck=STRUCK[kind])
    assert tables(only) == {kind: only["revisionId"]}, "there is nothing it could displace"
    view = research.save("column", MEASUREMENTS)
    assert view["data"]["summary"]["observations"] == 6
    assert tables(view) == {kind: only["revisionId"]}
    assert research.table(only["revisionId"])["struck"] == STRUCK[kind]


def test_only_the_current_measurements_open_as_a_grid(research: Research) -> None:
    old = research.save("column", MEASUREMENTS)["revisionId"]
    research.save("column", [*MEASUREMENTS, ["8", "8"]])
    refused = research.client.get(research.url + "/table", params={"revision": old})
    assert (refused.status_code, refused.json()["code"]) == (409, "research-conflict")


def displaced(research: Research, database: Path, kind: str) -> tuple[str, str]:
    """A project as 2.6 left it: the table is the head and the measurements stand before it."""
    data = research.save("column", MEASUREMENTS, exclude=2)["revisionId"]
    table = tables(research.save(kind, TABLES[kind], struck=STRUCK[kind]))[kind]
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE research_heads SET revision_id=?,future_json='[]'", (table,))
    return data, table


@CHART_TABLES
def test_an_older_project_whose_table_took_the_head_opens_and_loses_nothing(
    tmp_path: Path, kind: str
) -> None:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        research = Research(client, project(client))
        data, table = displaced(research, config.database_path, kind)
        opened = research.view()
        # As 2.6 shows it, and opening changes nothing in the file.
        assert (opened["revisionId"], opened["canUndo"]) == (table, True)
        assert opened["measurementsId"] == data and tables(opened) == {kind: table}
        assert research.table(table)["struck"] == STRUCK[kind]

        back = {"direction": "undo", "expectedRevision": table}
        measured = research.send("POST", "/history", json=back)
        assert (measured["revisionId"], measured["canRedo"]) == (data, True)
        assert measured["data"]["summary"]["excluded"] == 1
        assert tables(measured) == {kind: table}


@CHART_TABLES
def test_saving_a_table_in_such_a_project_gives_the_measurements_back(
    tmp_path: Path, kind: str
) -> None:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        research = Research(client, project(client))
        data, table = displaced(research, config.database_path, kind)
        view = research.save(kind, TABLES[kind])
        assert view["revisionId"] == view["measurementsId"] == data
        assert tables(view)[kind] != table
        # 2.6 can still redo to the older one.
        redo = {"direction": "redo", "expectedRevision": data}
        assert research.send("POST", "/history", json=redo)["revisionId"] == table


def test_a_copied_project_keeps_its_tables(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        research = Research(client, identifier)
        research.save("column", MEASUREMENTS)
        research.save("survival", TABLES["survival"])
        research.save("survival", TABLES["survival"], struck=STRUCK["survival"])
        copied = client.post(f"/api/v1/projects/{identifier}/duplicate")
        assert copied.status_code == 200, copied.text
        copy = Research(client, copied.json()["projectId"])
        view = copy.view()
        assert view["data"]["summary"]["observations"] == 6
        assert copy.table(tables(view)["survival"])["struck"] == STRUCK["survival"]
