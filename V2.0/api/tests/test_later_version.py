"""Work a later version saved, as after going back to this one: it says so, changes none of it, and
everything else in the project goes on."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_chart_tables_beside_data import MEASUREMENTS, Research
from test_figure_layout import figure
from test_research_api import project, settings, unlock

from labviz_api.main import create_app
from labviz_api.research_figure_board import refusal

SAVED = {
    "research_charts": "result_json",
    "research_figure_boards": "spec_json",
    "research_templates": "spec_json",
}


class Store:
    """The database between two starts of the program."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def ask(self, sql: str, *values: Any) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql, values)]

    def later(self, table: str, identifier: str, change: Callable[[dict[str, Any]], None]) -> str:
        """A copy of a saved row with something this version does not know."""
        (row,) = self.ask(f"SELECT * FROM {table} WHERE id=?", identifier)
        content = json.loads(row[SAVED[table]])
        change(content)
        row |= {"id": uuid4().hex, SAVED[table]: json.dumps(content)}
        row["created_at"] = "2099-01-01T00:00:00+00:00"
        self.insert(table, row)
        return str(row["id"])

    def insert(self, table: str, row: dict[str, Any]) -> None:
        places = ",".join("?" * len(row))
        self.ask(f"INSERT INTO {table} ({','.join(row)}) VALUES ({places})", *row.values())

    def saved(self) -> dict[str, list[dict[str, Any]]]:
        return {table: self.ask(f"SELECT * FROM {table} ORDER BY id") for table in SAVED}


@pytest.fixture
def work(tmp_path: Path) -> tuple[Store, str, dict[str, str]]:
    """A chart, a figure of it and a template from that, each beside one of a later version."""
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        research = Research(client, project(client))
        revision = research.save("column", MEASUREMENTS)["revisionId"]
        spec = {"kind": "grouped_strip", "summary": "mean_sd", "test": {"method": "welch_t"}}
        chart = research.send("POST", "/charts", json={"revisionId": revision, "spec": spec})["id"]
        boards = f"{research.url}/figure-boards?deferArtifacts=true"
        board = client.post(boards, json=figure([chart], "A")).json()["id"]
        body = {"boardId": board, "name": "Mine"}
        template = research.send("POST", "/templates", json=body)["id"]
    store = Store(config.database_path)
    return (
        store,
        research.url,
        {
            "chart": chart,
            "board": board,
            "template": template,
            "later chart": store.later(
                "research_charts", chart, lambda result: result["spec"].update(kind="peaks")
            ),
            "later board": store.later(
                "research_figure_boards", board, lambda spec: spec.update(insets=[])
            ),
            "later template": store.later(
                "research_templates", template, lambda spec: spec.update(schemaVersion=3)
            ),
        },
    )


def test_it_is_refused_by_name_and_hides_nothing(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path
) -> None:
    store, url, ids = work
    before = store.saved()
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        for answer in (
            client.get(f"{url}/charts/{ids['later chart']}/trace"),
            client.post(f"{url}/figure-boards", json=figure([ids["later chart"]], "A")),
            client.get(f"{url}/figure-boards/{ids['later board']}"),
            client.post(f"{url}/templates", json={"boardId": ids["later board"], "name": "New"}),
        ):
            assert (answer.status_code, answer.json()["code"]) == (422, "later-version")

        templates = client.get(f"{url}/templates").json()
        assert [item["id"] for item in templates["templates"]] == [ids["template"]]
        assert templates["later"] == 1
        for path in (f"charts/{ids['chart']}/trace", f"figure-boards/{ids['board']}"):
            assert client.get(f"{url}/{path}").status_code == 200
    assert store.saved() == before


def test_a_figure_it_left_waiting_can_still_be_drawn_there(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path
) -> None:
    store, _, ids = work
    (job,) = store.ask("SELECT * FROM research_figure_jobs WHERE board_id=?", ids["board"])
    store.insert("research_figure_jobs", job | {"board_id": ids["later board"], "state": "queued"})
    asked = "SELECT state,error FROM research_figure_jobs WHERE board_id=?"
    with TestClient(create_app(settings(tmp_path))):
        until = time.monotonic() + 20
        while store.ask(asked, ids["later board"])[0]["state"] in ("queued", "running"):
            assert time.monotonic() < until
            time.sleep(0.05)
    (left,) = store.ask(asked, ids["later board"])
    # A reason told by a code would say that the figure itself cannot be drawn.
    assert left["state"] == "failed" and left["error"] and refusal(left["error"]) is None
