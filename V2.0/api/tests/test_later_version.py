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
from local_profiles import keep_text, packed_text
from test_chart_tables_beside_data import MEASUREMENTS, Research
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_figure_jobs import wait_state

from labviz_api.main import create_app
from labviz_api.research_figure_store import REPEATABLE, refusal

#: Where each says what it is; the result of a chart is a packed text beside its row.
SAVED = {
    "research_charts": "spec_json",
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
        if table == "research_charts":
            content = json.loads(packed_text(self.path, table, identifier))
            change(content)
            row |= {
                "packed_sha256": keep_text(self.path, json.dumps(content)),
                "spec_json": json.dumps(content["spec"]),
            }
        else:
            content = json.loads(row[SAVED[table]])
            change(content)
            row[SAVED[table]] = json.dumps(content)
        row["id"] = uuid4().hex
        row["created_at"] = "2099-01-01T00:00:00+00:00"
        self.insert(table, row)
        # The panel header that is kept beside a chart says the same.
        for kept in self.ask("SELECT * FROM research_panel_headers WHERE id=?", identifier):
            header = json.loads(kept["header_json"])
            for content in (header, header.get("firstPage")):
                if content:
                    change(content)
            header["kind"] = header["spec"]["kind"]
            self.insert(
                "research_panel_headers",
                kept | {"id": row["id"], "header_json": json.dumps(header)},
            )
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
        wait_state(client, f"{research.url}/figure-boards/{board}")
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


def another_kind(result: dict[str, Any]) -> None:
    result["spec"].update(kind="peaks")


def another_shape(result: dict[str, Any]) -> None:
    result["spec"].update(kind="peaks")
    for name in ("points", "groups", "rows"):
        result.pop(name, None)


def another_field(result: dict[str, Any]) -> None:
    result["spec"].update(insets=[])


def another_summary(result: dict[str, Any]) -> None:
    result["spec"].update(summary="mode")


def another_figure(spec: dict[str, Any]) -> None:
    spec.update(schemaVersion=3)
    spec.pop("panels")


def another_test(result: dict[str, Any]) -> None:
    result["spec"]["test"].update(method="later_test")


@pytest.mark.parametrize(
    "change", [another_kind, another_shape, another_field, another_summary, another_test]
)
def test_no_part_of_the_program_takes_its_chart(
    work: tuple[Store, str, dict[str, str]],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
) -> None:
    store, url, ids = work
    chart = store.later("research_charts", ids["chart"], change)
    # A figure this version can read, with a chart that it cannot.
    board = store.later(
        "research_figure_boards",
        ids["board"],
        lambda spec: spec["panels"][0]["layers"][0].update(chartId=chart),
    )
    (job,) = store.ask("SELECT * FROM research_figure_jobs WHERE board_id=?", ids["board"])
    store.insert("research_figure_jobs", job | {"board_id": board, "state": "queued"})
    before = store.saved()
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        drawn = figure([chart], "A")
        for answer in (
            client.get(f"{url}/charts/{chart}"),
            client.get(f"{url}/charts/{chart}/trace"),
            client.post(f"{url}/figure-boards", json=drawn),
            client.post(f"{url}/figure-boards?deferArtifacts=true", json=drawn),
            client.post(f"{url}/templates", json={"boardId": board, "name": "New"}),
        ):
            assert (answer.status_code, answer.json()["code"]) == (422, "later-version")
        for path in ("charts", "figure-sources"):
            listed = client.get(f"{url}/{path}").json()
            assert [item["id"] for item in listed["charts"]] == [ids["chart"]]
            assert listed["later"] == 2

        until = time.monotonic() + 20
        while (seen := client.get(f"{url}/figure-boards/{board}").json())["artifactState"] in (
            "queued",
            "running",
        ):
            assert time.monotonic() < until
            time.sleep(0.05)
        # Not drawn without what is unknown, and the version that saved it can still draw it.
        assert (seen["artifactState"], seen["artifactRefusal"]) == ("failed", "later-version")
        again = client.post(f"{url}/figure-boards/{board}/retry")
        assert again.status_code < 300, again.text
    assert store.saved() == before


def unknown_field(plan: dict[str, Any]) -> None:
    plan["insets"] = []


def unknown_step(plan: dict[str, Any]) -> None:
    plan["steps"].append({"kind": "peaks"})


@pytest.mark.parametrize("cached", [True, False], ids=["with its snapshot", "without"])
@pytest.mark.parametrize("change", [unknown_field, unknown_step])
def test_a_table_prepared_in_an_unknown_way_is_refused_by_name(
    work: tuple[Store, str, dict[str, str]],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    cached: bool,
) -> None:
    store, url, ids = work
    (row,) = store.ask("SELECT id,plan_json FROM research_revisions")
    plan = json.loads(row["plan_json"])
    change(plan)
    store.ask("UPDATE research_revisions SET plan_json=?", json.dumps(plan))
    if cached:  # As the later version left it, which writes the table and its snapshot together.
        kept = json.loads(packed_text(store.path, "research_prepared", row["id"]))
        digest = keep_text(store.path, json.dumps(kept | {"plan": plan}))
        store.ask("UPDATE research_prepared SET packed_sha256=?", digest)
    else:
        store.ask("DELETE FROM research_prepared")
    before = store.saved()
    chart = {"revisionId": row["id"], "spec": {"kind": "grouped_strip", "summary": "mean_sd"}}
    drawn = figure([ids["chart"]], "A")
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        for path, body in (
            ("charts", chart),
            ("templates", {"boardId": ids["board"], "name": "New"}),
            ("figure-redraws", {"figure": drawn, "revisionId": row["id"]}),
            ("outputs/bundle", {"boardId": ids["board"], "reviewedIncludedData": True}),
        ):
            answer = client.post(f"{url}/{path}", json=body)
            assert (answer.status_code, answer.json()["code"]) == (422, "later-version"), path
        # The table is not opened without the part that is unknown, and no cell is named from it.
        for path in (f"table?revision={row['id']}", f"charts/{ids['chart']}/trace"):
            answer = client.get(f"{url}/{path}")
            assert (answer.status_code, answer.json().get("code")) == (422, "later-version"), path
        # The project opens, and what was saved from the table is still shown.
        if cached:
            assert client.get(url).json()["revisionId"] == row["id"]
        for path in (f"charts/{ids['chart']}", f"figure-boards/{ids['board']}"):
            assert client.get(f"{url}/{path}").status_code == 200
    assert store.saved() == before


def test_a_later_kind_of_table_is_counted_and_the_project_opens(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path
) -> None:
    store, url, _ = work
    cells = [["Outcome", "WT", "KO"], ["Yes", "8", "3"], ["No", "4", "9"]]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        research = Research(client, url.split("/")[4])
        research.save("contingency", cells)
        assert "laterTables" not in client.get(url).json()
    (row,) = [
        row
        for row in store.ask("SELECT * FROM research_revisions")
        if json.loads(row["plan_json"])["steps"][0]["kind"] == "chart_table"
    ]
    plan = json.loads(row["plan_json"])
    plan["steps"][0]["tableType"] = "roc"
    store.insert("research_revisions", row | {"id": uuid4().hex, "plan_json": json.dumps(plan)})
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        view = client.get(url).json()
    assert view["tables"] == [{"tableType": "contingency", "revisionId": row["id"]}]
    assert view["laterTables"] == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda panel: panel["legacySpec"].update(insets=[]),
        lambda panel: panel["legacySpec"]["fitting"].update(weights="1/y"),
        lambda panel: panel["legacySpec"]["fitting"].update(model="spline"),
        lambda panel: panel.update(rocChart=panel.pop("legacySpec")),
    ],
    ids=["unknown field", "unknown nested field", "unknown model", "unknown chart"],
)
def test_a_captured_chart_of_an_imported_file_is_not_drawn_without_what_is_unknown(
    work: tuple[Store, str, dict[str, str]],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
) -> None:
    store, url, _ = work
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        captured = client.post(f"{url}/figure-sources").json()["id"]
        saved = client.post(f"{url}/figure-boards", json=figure([captured], "A"))
        assert saved.status_code == 200, saved.text
        panel = json.loads(packed_text(store.path, "research_figure_sources", captured))
        change(panel)
        store.ask(
            "UPDATE research_figure_sources SET packed_sha256=? WHERE id=?",
            keep_text(store.path, json.dumps(panel)),
            captured,
        )
        for path, body in (
            ("figure-boards", figure([captured], "A", title="Again")),
            ("figure-drafts?session=s&sequence=1", figure([captured], "A")),
            ("templates", {"boardId": saved.json()["id"], "name": "New"}),
        ):
            answer = client.post(f"{url}/{path}", json=body)
            assert (answer.status_code, answer.json()["code"]) == (422, "later-version"), path


def test_a_copy_keeps_what_is_unknown_or_is_refused_by_name(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path
) -> None:
    store, url, ids = work
    duplicate = f"/api/v1/projects/{url.split('/')[4]}/duplicate"
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        copied = client.post(duplicate)
        assert copied.status_code == 200, copied.text
        owner = copied.json()["projectId"]
        for table, column in SAVED.items():
            rows = store.ask(f"SELECT {column} FROM {table} WHERE project_id=?", owner)
            assert len(rows) == 2
            assert any(
                '"insets"' in row[column]
                or '"peaks"' in row[column]
                or '"schemaVersion": 3' in row[column]
                for row in rows
            ), table
        # A figure of a later shape: which of its fields name a chart is not known.
        store.later("research_figure_boards", ids["board"], another_figure)
        answer = client.post(duplicate)
        assert (answer.status_code, answer.json()["code"]) == (422, "later-version")


def test_a_captured_chart_of_another_kind_is_not_offered(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path
) -> None:
    store, url, ids = work
    cells = [["Outcome", "WT", "KO"], ["Yes", "8", "3"], ["No", "4", "9"]]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        captured = client.post(f"{url}/figure-sources/counts", json={"cells": cells}).json()["id"]
    later = uuid4().hex
    content = json.loads(packed_text(store.path, "research_figure_sources", captured))
    content.pop("countChart")
    digest = keep_text(store.path, json.dumps(content | {"kind": "roc"}))
    (row,) = store.ask("SELECT * FROM research_figure_sources WHERE id=?", captured)
    store.insert(
        "research_figure_sources", row | {"id": later, "kind": "roc", "packed_sha256": digest}
    )
    (row,) = store.ask("SELECT * FROM research_panel_headers WHERE id=?", captured)
    header = json.dumps(json.loads(row["header_json"]) | {"kind": "roc"})
    store.insert("research_panel_headers", row | {"id": later, "header_json": header})
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        offered = client.get(f"{url}/figure-sources").json()
        assert {item["id"] for item in offered["charts"]} == {ids["chart"], captured}
        assert offered["later"] == 2
        for boards in (f"{url}/figure-boards", f"{url}/figure-boards?deferArtifacts=true"):
            answer = client.post(boards, json=figure([later], "A"))
            assert (answer.status_code, answer.json()["code"]) == (422, "later-version")


@pytest.mark.parametrize("kind", ["counts", "survival"])
def test_a_table_captured_with_an_unknown_setting_is_not_drawn_without_it(
    work: tuple[Store, str, dict[str, str]], tmp_path: Path, kind: str
) -> None:
    store, url, _ids = work
    body: dict[str, Any] = (
        {"cells": [["Outcome", "WT", "KO"], ["Yes", "8", "3"], ["No", "4", "9"]]}
        if kind == "counts"
        else {
            "tableType": "survival",
            "cells": [
                ["time", "event", "group"],
                ["3", "1", "WT"],
                ["5", "0", "WT"],
                ["2", "1", "KO"],
            ],
        }
    )
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        captured = client.post(f"{url}/figure-sources/{kind}", json=body).json()["id"]
        assert client.post(f"{url}/figure-boards", json=figure([captured], "A")).status_code == 200

    later = uuid4().hex
    (row,) = store.ask("SELECT * FROM research_figure_sources WHERE id=?", captured)
    result = json.loads(packed_text(store.path, "research_figure_sources", captured))
    result["countChart" if kind == "counts" else "survivalChart"]["request"].update(insets=[])
    digest = keep_text(store.path, json.dumps(result))
    store.insert("research_figure_sources", row | {"id": later, "packed_sha256": digest})
    (row,) = store.ask("SELECT * FROM research_panel_headers WHERE id=?", captured)
    store.insert("research_panel_headers", row | {"id": later})
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        answer = client.post(f"{url}/figure-boards", json=figure([later], "A"))
        assert (answer.status_code, answer.json()["code"]) == (422, "later-version")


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
        boards = client.get(f"{url}/figure-boards").json()
        assert [item["id"] for item in boards["boards"]] == [ids["board"]]
        assert boards["later"] == 1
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
    told = refusal(left["error"])
    assert left["state"] == "failed" and told and told["refusal"] in REPEATABLE
