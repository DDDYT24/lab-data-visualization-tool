"""A project without an imported file: a table, an empty table or an example (V2.7 M2)."""

from __future__ import annotations

import io
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_research_api import project, settings, unlock
from test_v23_recovery_rehearsal import app_at
from test_v23_recovery_rehearsal import unlock as unlock_profile

from labviz_api import research_new_chart, table_project_routes, table_projects
from labviz_api.main import create_app
from labviz_api.persistence.sqlite import SqliteProjectStore
from labviz_api.source_data import backup_data, restore_copy
from labviz_api.table_projects import EXAMPLES_PATH, titled

API = "/api/v1"
COLUMN = {"tableType": "column", "unit": "mV", "cells": [["A", "B"], ["1", "4"], ["2", "5"]]}
TABLES: dict[str, dict[str, Any]] = {
    "column": COLUMN,
    "xy": {"tableType": "xy", "cells": [["Dose", "A", ""], ["1", "4", "5"], ["2", "6", "7"]]},
    "grouped": {
        "tableType": "grouped",
        "cells": [
            ["Type", "A", "", "B", ""],
            ["WT", "1", "2", "3", "4"],
            ["KO", "2", "3", "4", "6"],
        ],
    },
    "contingency": {
        "tableType": "contingency",
        "cells": [["", "A", "B"], ["Yes", "2", "3"], ["No", "4", "1"]],
    },
    "survival": {
        "tableType": "survival",
        "cells": [["Group", "Time", "Event"], ["A", "2", "1"], ["B", "3", "0"], ["B", "4", "1"]],
    },
}
NOTES = {"legendEn": "L", "legendZh": "图", "methodsEn": "M", "methodsZh": "法"}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        yield client


def table_project(client: TestClient, table: dict[str, Any] | None = COLUMN, **body: Any) -> str:
    created = client.post(f"{API}/projects/table", json={"table": table, **body})
    assert created.status_code == 201, created.text
    session = created.json()
    assert session["source"]["kind"] == "table" and session["storageMode"] == "saved-local"
    assert session["job"]["stage"] == "ready"
    return str(session["projectId"])


def saved_time(client: TestClient, identifier: str) -> str | None:
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        row = connection.execute("SELECT updated_at FROM projects WHERE id = ?", (identifier,))
        found = row.fetchone()
    return str(found[0]) if found else None


def walk(
    client: TestClient,
    identifier: str,
    quick: dict[str, Any],
    changing: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], tuple[int, str | None]]:
    """Ask every route of a project once, in the order a person could, and note the answers.

    The routes that move the time of the project are added to `changing`.
    """
    root = f"{API}/projects/{identifier}"
    answers: dict[tuple[str, str], tuple[int, str | None]] = {}
    editor = {"session": "editor-0001"}
    names = {
        "chart_id": "none",
        "board_id": "none",
        "template_id": "none",
        "output_id": "none",
        "snapshot_id": "none",
        "token": "none",
        "operation_id": "operation-0001",
        "revision_number": "1",
        "format": "svg",
        "panel": "A",
    }

    def ask(method: str, path: str, **request: Any) -> Any:
        before = saved_time(client, identifier) if changing is not None else None
        response = client.request(method, root + path.format(**names), **request)
        if changing is not None and saved_time(client, identifier) != before:
            changing.add((method, path))
        document = response.json() if "json" in response.headers.get("content-type", "") else None
        code = document.get("code") if response.status_code >= 400 and document else None
        answers[method, path] = (response.status_code, code)
        return document if response.status_code < 400 else None

    ask("GET", "")
    session = ask("GET", "/workspace")["session"]
    ask("POST", "/save")
    ask(
        "PATCH",
        "/description",
        json={"description": "d", "expectedRevisionId": session["currentRevisionId"]},
    )
    ask("PATCH", "/title", json={"title": "Renamed"})
    ask("POST", "/duplicate")
    ask("GET", "/file")
    ask("GET", "/file/left-out")
    ask("POST", "/revisions/{revision_number}/restore")
    # The quick plot and what belongs to it.
    ask("GET", "/preview")
    ask("GET", "/quality")
    ask("PUT", "/quality-rules", json={"ranges": []})
    ask("PATCH", "/cleaning-decisions", json={"decisions": []})
    ask("PUT", "/chart", json={"chart": quick})
    ask("POST", "/chart-analysis", json={"chart": quick})
    ask("POST", "/exports", json={"chart": quick, "format": "png"})
    ask("POST", "/exports/tiff", json={"chart": quick})
    ask("POST", "/exports/operations/{operation_id}/cancel")
    ask("GET", "/exports/cleaned-data.csv")
    ask("GET", "/figures")
    ask("GET", "/figures/{snapshot_id}/preview")
    ask("GET", "/figures/{snapshot_id}/download")
    ask("DELETE", "/figures/{snapshot_id}")
    ask("POST", "/shares", json={"downloadsEnabled": True})
    ask("PATCH", "/shares/{token}", json={"downloadsEnabled": True})
    ask("DELETE", "/shares/{token}")
    # Tables.
    revision = ask("GET", "/research")["revisionId"]
    of_revision = {"revision": revision} if revision else {}
    ask("GET", "/research/page", params=of_revision)
    ask("GET", "/research/table", params=of_revision)
    source = ask("POST", "/research/table", json=COLUMN)["table"]
    ask("POST", "/research/table/proposal", json={"cells": COLUMN["cells"]})
    files = {"files": (source["name"], source["text"], "text/tab-separated-values")}
    ask("POST", "/research/inspect", files=files)
    ask("POST", "/research/prism", files={"file": ("a.pzfx", b"no prism file")})
    ask("POST", "/research/workbook", files={"file": ("a.xlsx", b"no workbook")})
    question = {"file": ("a.csv", source["text"]), "request": ("r", json.dumps({"table": COLUMN}))}
    ask("POST", "/research/workbook/compare", files=question)
    counts = {"cells": TABLES["contingency"]["cells"]}
    ask("POST", "/research/table/chart", json=counts)
    ask("POST", "/research/table/chart/preflight", json=counts)
    form = {"plan": json.dumps(source["plan"])} | (
        {"expectedRevision": revision} if revision else {}
    )
    staged = ask("POST", "/research/preview", data=form, files=files)
    ask("POST", "/research/apply", json={"token": staged["token"], "expectedRevision": revision})
    current = ask("GET", "/research")["revisionId"]
    ask("POST", "/research/history", json={"direction": "undo", "expectedRevision": current})
    current = ask("GET", "/research")["revisionId"]
    # Charts and figures.
    chart = ask("POST", "/research/charts", json={"revisionId": current, "spec": {}})
    names["chart_id"] = chart["id"]
    draft = {"table": COLUMN, "spec": {}}
    ask("POST", "/research/chart-drafts", params={**editor, "sequence": 1}, json=draft)
    ask("POST", "/research/chart-drafts/cancel", params={**editor, "sequence": 1})
    ask("POST", "/research/chart-drafts/png", params={**editor, "sequence": 2}, json=draft)
    ask("GET", "/research/charts")
    for path in ("", "/plan", "/trace", "/preflight", "/artifact/{format}"):
        ask("GET", "/research/charts/{chart_id}" + path)
    ask("POST", "/research/figure-sources")
    ask("POST", "/research/figure-sources/counts", json=counts)
    ask("POST", "/research/figure-sources/survival", json=TABLES["survival"])
    other = table_project(client)
    drawn_there = client.post(
        f"{API}/projects/{other}/research/charts",
        json={
            "revisionId": client.get(f"{API}/projects/{other}/research").json()["revisionId"],
            "spec": {},
        },
    ).json()["id"]
    brought = {"projectId": other, "chartId": drawn_there}
    ask("POST", "/research/figure-sources/project", json=brought)
    ask("GET", "/research/figure-sources")
    board = {"panelChartIds": [chart["id"]]}
    ask("POST", "/research/figure-drafts", params={**editor, "sequence": 1}, json=board)
    move = {"figure": board, "kind": "legend", "panel": "A", "by": [0.1, 0.1]}
    ask("POST", "/research/figure-moves", params={**editor, "sequence": 2}, json=move)
    names["board_id"] = ask("POST", "/research/figure-boards", json=board)["id"]
    ask("POST", "/research/figure-redraws", json={"figure": board, "revisionId": current})
    ask("GET", "/research/figure-boards")
    for path in ("", "/plans/{panel}", "/preflight", "/interaction", "/artifact/{format}"):
        ask("GET", "/research/figure-boards/{board_id}" + path)
    ask("POST", "/research/figure-boards/{board_id}/retry")
    ask("POST", "/research/figure-boards/{board_id}/cancel")
    # Templates and outputs.
    of_board = {"boardId": names["board_id"]}
    names["template_id"] = ask("POST", "/research/templates", json={**of_board, "name": "T"})["id"]
    ask("GET", "/research/templates")
    recipe = ask("GET", "/research/templates/{template_id}")
    ask("POST", "/research/templates/import", json=recipe)
    replacement = {"file": (source["name"], source["text"], "text/tab-separated-values")}
    drawn = ask(
        "POST",
        "/research/templates/{template_id}/preview",
        data={"expectedRevision": current},
        files=replacement,
    )
    ask("POST", "/research/templates/{template_id}/columns", files=replacement)
    ask(
        "POST",
        "/research/template-apply",
        json={"token": drawn["token"], "expectedRevision": current},
    )
    checked = ask("POST", "/research/outputs/preview", json=of_board)
    reviewed = {"reviewedIncludedData": True}
    frozen = {"token": checked["token"], "notes": NOTES, **reviewed}
    names["output_id"] = ask("POST", "/research/outputs", json=frozen)["id"]
    ask("GET", "/research/outputs")
    ask("GET", "/research/outputs/{output_id}/download")
    ask("POST", "/research/outputs/bundle", json={**of_board, **reviewed})
    ask("DELETE", "")
    ask("POST", "/restore")
    return answers


# What reads the imported file, and so has nothing to answer with.
NEEDS_FILE = {
    ("GET", "/preview"),
    ("GET", "/quality"),
    ("PUT", "/quality-rules"),
    ("PATCH", "/cleaning-decisions"),
    ("PUT", "/chart"),
    ("POST", "/chart-analysis"),
    ("POST", "/exports"),
    ("POST", "/exports/tiff"),
    ("GET", "/exports/cleaned-data.csv"),
    ("POST", "/shares"),
    ("POST", "/research/figure-sources"),
}
# What asks for the applied table, which a new import and an empty project do not have.
NEEDS_TABLE = {("GET", "/research/page"), ("GET", "/research/table"), ("POST", "/research/history")}


def test_every_project_route_answers_or_refuses_without_a_file(client: TestClient) -> None:
    imported = project(client)
    quick = client.get(f"{API}/projects/{imported}/workspace").json()["chart"]
    with_file = walk(client, imported, quick)
    with_table = walk(client, table_project(client), quick)
    empty = walk(client, table_project(client, None), quick)

    root = f"{API}/projects/{{project_id}}"
    served = {
        (method.upper(), path.removeprefix(root))
        for path, methods in client.get("/openapi.json").json()["paths"].items()
        if path.startswith(root)
        for method in methods
    }
    assert set(with_file) == set(with_table) == set(empty) == served

    refused = (409, "project-without-file")
    for route, answer in with_file.items():
        if route in NEEDS_FILE:
            assert answer == (200, None), route
            assert with_table[route] == empty[route] == refused, route
        elif route == ("PATCH", "/title"):
            # The other way round: an imported file's project is named by its quick plot.
            assert answer == (409, "project-title-of-chart")
            assert with_table[route] == empty[route] == (200, None)
        elif route in NEEDS_TABLE:
            assert with_table[route] == (200, None), route
            assert empty[route] == answer and answer[0] in (409, 422), route
        else:
            assert with_table[route] == empty[route] == answer, route
            assert answer[0] < 500, route


# What saves something in the project. No other route may move it to the front of the list.
CHANGES = {
    ("POST", "/save"),
    ("PATCH", "/description"),
    ("POST", "/research/apply"),
    ("POST", "/research/history"),
    ("POST", "/research/charts"),
    ("POST", "/research/figure-sources/counts"),
    ("POST", "/research/figure-sources/survival"),
    ("POST", "/research/figure-sources/project"),
    ("POST", "/research/figure-boards"),
    ("POST", "/research/templates"),
    ("POST", "/research/templates/import"),
    ("POST", "/research/template-apply"),
    ("POST", "/research/outputs"),
    ("POST", "/research/outputs/bundle"),
    ("POST", "/restore"),
}
CHANGES_OF_A_FILE = {
    ("PUT", "/quality-rules"),
    ("PATCH", "/cleaning-decisions"),
    ("PUT", "/chart"),
    ("POST", "/exports"),
    ("POST", "/shares"),
    ("POST", "/research/figure-sources"),
}


def test_only_what_saves_moves_the_time_of_a_project(client: TestClient) -> None:
    imported = project(client)
    quick = client.get(f"{API}/projects/{imported}/workspace").json()["chart"]
    with_file: set[tuple[str, str]] = set()
    walk(client, imported, quick, with_file)
    with_table: set[tuple[str, str]] = set()
    walk(client, table_project(client), quick, with_table)
    # An import has no research table yet, so there is no step to take back.
    assert with_file == (CHANGES | CHANGES_OF_A_FILE) - {("POST", "/research/history")}
    assert with_table == CHANGES | {("PATCH", "/title")}


def test_looking_at_the_projects_keeps_their_order_and_times(client: TestClient) -> None:
    def listed() -> list[tuple[str, str]]:
        projects = client.get(f"{API}/projects").json()["projects"]
        for item in projects:
            if item["thumbnailUrl"]:
                url = API + item["thumbnailUrl"].partition(API)[2]
                assert client.get(url).status_code == 200
            # The quick plot and the research workspace of the same project.
            for part in ("", "/workspace", "/research", "/research/charts", "/figures"):
                assert client.get(f"{API}/projects/{item['id']}{part}").status_code == 200
        return [(item["id"], item["updatedAt"]) for item in projects]

    identifiers = [table_project(client, title=str(number)) for number in range(3)]
    chart = ""
    for identifier in identifiers:
        base = f"{API}/projects/{identifier}/research"
        revision = client.get(base).json()["revisionId"]
        saved = client.post(base + "/charts", json={"revisionId": revision, "spec": {}})
        chart = saved.json()["id"]
    board = client.post(base + "/figure-boards", json={"panelChartIds": [chart]}).json()["id"]
    drawn(client, f"{base}/figure-boards/{board}")
    imported = project(client)
    first = listed()
    assert [identifier for identifier, _ in first] == [imported, *reversed(identifiers)]
    assert listed() == listed() == first

    base = f"{API}/projects/{identifiers[0]}/research"
    revision = client.get(base).json()["revisionId"]
    client.post(base + "/charts", json={"revisionId": revision, "spec": {}})
    assert [identifier for identifier, _ in listed()][:2] == [identifiers[0], imported]


def test_reading_still_prolongs_a_temporary_project(tmp_path: Path) -> None:
    app = create_app(replace(settings(tmp_path), local_access_key=None))

    def times() -> tuple[str, str]:
        with sqlite3.connect(tmp_path / "test.db") as connection:
            row = connection.execute("SELECT expires_at, updated_at FROM projects").fetchone()
        return str(row[0]), str(row[1])

    with TestClient(app) as guest:
        created = guest.post(f"{API}/projects/table", json={"table": COLUMN}).json()
        expires, updated = times()
        assert guest.get(f"{API}/projects/{created['projectId']}/research").status_code == 200
        later, unchanged = times()
        assert later > expires and unchanged == updated


@pytest.mark.parametrize("kind", TABLES)
def test_a_pasted_table_becomes_the_first_revision(client: TestClient, kind: str) -> None:
    identifier = table_project(client, TABLES[kind], title=" Mine ", batchLabel="Plate 1")
    base = f"{API}/projects/{identifier}/research"
    view = client.get(base).json()
    assert view["supported"] and view["canUndo"] is False
    table = client.get(base + "/table", params={"revision": view["revisionId"]}).json()["table"]
    # The reader names an unnamed column; the values are the pasted ones.
    assert table["cells"][1:] == TABLES[kind]["cells"][1:] and table["tableType"] == kind
    assert table["batchLabel"] == "Plate 1"
    [listed] = client.get(f"{API}/projects").json()["projects"]
    assert (listed["title"], listed["sourceKind"], listed["chartType"]) == ("Mine", "table", None)
    assert listed["storageMode"] == "saved-local" and listed["thumbnailUrl"] is None


def test_an_empty_table_is_a_project_that_can_be_filled(client: TestClient) -> None:
    identifier = table_project(client, None, locale="zh")
    root = f"{API}/projects/{identifier}"
    workspace = client.get(root + "/workspace").json()
    assert (workspace["preview"], workspace["quality"], workspace["chart"]) == (None, None, None)
    assert workspace["session"]["source"]["name"] == "在 LabViz 中录入的表格"
    assert client.get(f"{API}/projects").json()["projects"][0]["title"] == "未命名表格"
    assert client.get(root + "/research").json()["revisionId"] is None
    assert apply_table(client, root + "/research", COLUMN, None)


def apply_table(client: TestClient, base: str, table: dict[str, Any], revision: str | None) -> str:
    """Save a table the way the grid does: read, preview, apply."""
    read = client.post(base + "/table", json=table).json()
    source = read.get("source") or read["table"]
    preview = client.post(
        base + "/preview",
        data={"plan": json.dumps(source["plan"])}
        | ({"expectedRevision": revision} if revision else {}),
        files={"files": (source["name"], source["text"], "text/tab-separated-values")},
    )
    assert preview.status_code == 200, preview.text
    saved = client.post(
        base + "/apply", json={"token": preview.json()["token"], "expectedRevision": revision}
    )
    assert saved.status_code == 200, saved.text
    return str(saved.json()["revisionId"])


def test_a_server_without_a_local_profile_keeps_the_project_with_its_guest(tmp_path: Path) -> None:
    app = create_app(replace(settings(tmp_path), local_access_key=None))
    with TestClient(app) as guest:
        created = guest.post(f"{API}/projects/table", json={"table": COLUMN}).json()
        assert created["storageMode"] == "temporary-cloud" and created["job"]["stage"] == "ready"
        url = f"{API}/projects/{created['projectId']}/research"
        assert guest.get(url).json()["revisionId"]
        guest.cookies.clear()
        assert guest.get(url).status_code == 403


def test_what_cannot_start_a_project_creates_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    unreadable = client.post(
        f"{API}/projects/table",
        json={"table": {"tableType": "column", "cells": [["A"], ["not a number"]]}},
    )
    assert unreadable.status_code == 422 and unreadable.json()["code"] == "table-invalid-number"
    assert client.post(f"{API}/projects/table", json={"cells": []}).status_code == 422
    unknown = client.post(f"{API}/examples/unknown/projects", json={})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "example-not-found")

    def fail(*args: Any) -> None:
        raise RuntimeError("disk")

    monkeypatch.setattr(table_project_routes, "save_table", fail)
    with pytest.raises(RuntimeError, match="disk"):
        client.post(f"{API}/projects/table", json={"table": COLUMN})
    # An example is filled after the answer, so its job tells what happened.
    monkeypatch.setattr(table_project_routes, "build_example", fail)
    begun = client.post(f"{API}/examples/groups/projects", json={}).json()
    job = client.get(f"{API}/jobs/{begun['job']['id']}").json()
    assert (job["stage"], job["errorCode"]) == ("failed", "project-failed")
    assert client.get(f"{API}/projects").json()["projects"] == []


def test_an_example_tells_how_many_of_its_charts_are_drawn(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    save = research_new_chart.save_new_chart

    def watched(*args: Any) -> Any:
        [job] = [item for item in jobs() if item["stage"] == "profiling"]
        seen.append(job["progress"])
        return save(*args)

    def jobs() -> list[dict[str, Any]]:
        with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
            rows = connection.execute("SELECT stage, progress FROM jobs").fetchall()
        return [{"stage": stage, "progress": progress} for stage, progress in rows]

    monkeypatch.setattr(table_projects, "save_new_chart", watched)
    client.post(f"{API}/examples/six-panels/projects", json={})
    # The third of the six is a count chart, which is not one of these.
    assert [round(item) for item in seen] == [0, 17, 50, 67, 83]


def test_the_list_shows_the_last_drawing_and_where_it_is(client: TestClient) -> None:
    def summary(identifier: str) -> dict[str, Any]:
        projects = client.get(f"{API}/projects").json()["projects"]
        return next(item for item in projects if item["id"] == identifier)

    def thumbnail(identifier: str) -> str:
        url = str(summary(identifier)["thumbnailUrl"]).partition(API)[2]
        answer = client.get(API + url)
        assert answer.status_code == 200, answer.text
        with Image.open(io.BytesIO(answer.content)) as image:
            assert image.format == "PNG" and image.width <= 480
        return url

    identifier = table_project(client)
    assert (summary(identifier)["view"], summary(identifier)["thumbnailUrl"]) == ("data", None)
    base = f"{API}/projects/{identifier}/research"
    revision = client.get(base).json()["revisionId"]
    chart = client.post(base + "/charts", json={"revisionId": revision, "spec": {}}).json()["id"]
    assert summary(identifier)["view"] == "analysis"
    assert chart in thumbnail(identifier)
    board = client.post(base + "/figure-boards", json={"panelChartIds": [chart]}).json()["id"]
    drawn(client, f"{base}/figure-boards/{board}")
    assert summary(identifier)["view"] == "figures"
    assert board in thumbnail(identifier)

    # A project with an imported file opens on its quick plot until it has a research drawing.
    imported = project(client)
    assert (summary(imported)["view"], summary(imported)["thumbnailUrl"]) == (None, None)


@pytest.mark.parametrize(
    ("headers", "title"),
    [
        (["WT", "WT", "", "KO  1"], "WT, KO 1"),
        (["a" * 30, "b" * 30], "a" * 30 + " …"),
        (["a" * 90], "a" * 48),
        (["", " "], ""),
    ],
)
def test_the_names_of_a_table_make_a_title(headers: list[str], title: str) -> None:
    assert titled(headers) == title


def test_a_table_gives_its_project_a_name_until_it_has_one(client: TestClient) -> None:
    """Pasted tables were all called "Untitled table", so none could be told from another."""

    def title(identifier: str) -> str:
        return str(client.get(f"{API}/projects/{identifier}").json()["title"])

    named = titled(COLUMN["cells"][0])
    assert named and title(table_project(client, COLUMN)) == named
    corner = {"tableType": "grouped", "cells": [["", "WT", "KO"], ["a", "1", "2"], ["b", "3", "4"]]}
    assert title(table_project(client, corner)) == "WT, KO"

    typed = table_project(client, None, locale="zh")
    first = apply_table(client, f"{API}/projects/{typed}/research", COLUMN, None)
    assert title(typed) == named
    client.patch(f"{API}/projects/{typed}/title", json={"title": "Mine"})
    other = COLUMN | {"cells": [["A", "B"], ["1", "2"]]}
    apply_table(client, f"{API}/projects/{typed}/research", other, first)
    assert title(typed) == "Mine"


def test_the_list_counts_the_charts_and_figures_of_a_table(client: TestClient) -> None:
    identifier = table_project(client)
    research = f"{API}/projects/{identifier}/research"

    def listed() -> tuple[int, list[str]]:
        [item] = client.get(f"{API}/projects").json()["projects"]
        return item["drawingCount"], item["chartKinds"]

    assert listed() == (0, [])
    revision = client.get(research).json()["revisionId"]
    chart = client.post(research + "/charts", json={"revisionId": revision, "spec": {}}).json()
    bars = {"revisionId": revision, "spec": {"kind": "bar_points"}}
    assert client.post(research + "/charts", json=bars).status_code < 300
    kinds = sorted({chart["spec"]["kind"], "bar_points"})
    assert listed() == (2, kinds)
    board = {"panelChartIds": [chart["id"]], "title": "Both"}
    assert client.post(research + "/figure-boards", json=board).status_code < 300
    assert listed() == (3, sorted([*kinds, "figure"]))


def test_a_project_without_a_file_is_renamed(client: TestClient) -> None:
    identifier = table_project(client, title="First")
    root = f"{API}/projects/{identifier}"
    assert client.get(root).json()["title"] == "First"
    renamed = client.patch(root + "/title", json={"title": "  Plate 7 "})
    assert renamed.status_code == 200 and renamed.json()["title"] == "Plate 7"
    assert client.get(root + "/workspace").json()["session"]["title"] == "Plate 7"
    assert client.get(f"{API}/projects").json()["projects"][0]["title"] == "Plate 7"
    for title in ("", "   ", "x" * 201):
        assert client.patch(root + "/title", json={"title": title}).status_code == 422
    client.cookies.clear()
    assert client.patch(root + "/title", json={"title": "Taken"}).status_code == 403


def test_a_text_file_is_read_by_what_separates_its_columns(client: TestClient) -> None:
    identifier = table_project(client, None, title="plate", fileName="plate.txt")
    root = f"{API}/projects/{identifier}"
    assert client.get(root).json()["source"]["name"] == "plate.txt"
    for text in ("\r\nDose\tA, low\n1\t2\n", "Dose,A\n1,2\n", "Dose\n1\n"):
        read = client.post(root + "/research/inspect", files={"files": ("plate.txt", text)}).json()
        header = text.strip().splitlines()[0]
        columns = [name for name in read["columns"] if not name.startswith("__labviz")]
        assert columns == header.split("\t" if "\t" in header else ",")
        assert read["rows"] == 1


def test_a_repeated_request_returns_the_same_project(client: TestClient) -> None:
    for url, body, other in (
        (f"{API}/projects/table", {"table": COLUMN}, {"table": COLUMN, "title": "Other"}),
        (f"{API}/examples/groups/projects", {"locale": "en"}, {"locale": "zh"}),
    ):
        key = {"Idempotency-Key": f"start-{len(url)}"}
        first, again = (client.post(url, json=body, headers=key) for _ in range(2))
        assert first.status_code == again.status_code == 201
        assert first.json()["projectId"] == again.json()["projectId"]
        assert client.post(url, json=other, headers=key).status_code == 409
    assert len(client.get(f"{API}/projects").json()["projects"]) == 2


def test_a_locked_profile_starts_no_project(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.post(f"{API}/projects/table", json={}).status_code == 403
        assert client.post(f"{API}/examples/groups/projects", json={}).status_code == 403
        unlock(client)
        assert client.get(f"{API}/projects").json()["projects"] == []


def test_copy_delete_history_backup_and_restore(tmp_path: Path) -> None:
    original, backup, restored = (tmp_path / name for name in ("original", "backup", "restored"))
    with TestClient(app_at(original)) as client:
        unlock_profile(client)
        first = table_project(client)
        base = f"{API}/projects/{first}/research"
        start = client.get(base).json()["revisionId"]
        chart = client.post(base + "/charts", json={"revisionId": start, "spec": {}}).json()
        changed = {**COLUMN, "cells": [["A", "B"], ["1", "4"], ["2", "9"]]}
        latest = apply_table(client, base, changed, start)
        undo = {"direction": "undo", "expectedRevision": latest}
        assert client.post(base + "/history", json=undo).status_code == 200
        assert client.get(base).json()["revisionId"] == start
        redo = {"direction": "redo", "expectedRevision": start}
        assert client.post(base + "/history", json=redo).status_code == 200
        assert client.get(base).json()["revisionId"] == latest

        copy = client.post(f"{API}/projects/{first}/duplicate").json()
        assert copy["source"]["kind"] == "table"
        assert client.delete(f"{API}/projects/{first}").status_code == 204
        assert client.get(f"{API}/projects/{first}").status_code == 404
        [listed] = client.get(f"{API}/projects").json()["projects"]
        assert listed["id"] == copy["projectId"]
        base = f"{API}/projects/{copy['projectId']}/research"
        view = client.get(base).json()
        table = client.get(base + "/table", params={"revision": view["revisionId"]}).json()
        assert table["table"]["cells"] == changed["cells"]
        [copied] = client.get(base + "/charts").json()["charts"]
        assert copied["id"] != chart["id"]
        artifact = f"{base}/charts/{copied['id']}/artifact/svg"
        drawn = client.get(artifact).content
        empty = table_project(client, None)
    # A V2.5 server lists the modes it knows; these it leaves alone.
    with sqlite3.connect(original / "labviz.db") as connection:
        modes = {row[0] for row in connection.execute("SELECT storage_mode FROM projects")}
    assert modes == {"saved-table", "deleted:saved-table"}

    backup_data(original, backup)
    restore_copy(backup, restored)
    with TestClient(app_at(restored)) as client:
        assert client.get(base).status_code == 403
        unlock_profile(client)
        assert client.get(base).json()["revisionId"] == view["revisionId"]
        assert client.get(artifact).content == drawn
        assert client.get(f"{API}/projects/{empty}/workspace").json()["preview"] is None
        assert len(client.get(f"{API}/projects").json()["projects"]) == 2


def test_the_examples_are_named_and_synthetic(client: TestClient) -> None:
    examples = client.get(f"{API}/examples").json()["examples"]
    assert [item["slug"] for item in examples] == [
        "groups",
        "dose-response",
        "time-course",
        "counts",
        "survival",
        "six-panels",
    ]
    for item in examples:
        assert item["synthetic"] is True
        assert "synthetic" in item["title"]["en"] and "合成" in item["title"]["zh"]


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize(
    ("slug", "charts", "panels"),
    [
        ("groups", 1, 0),
        ("dose-response", 1, 0),
        ("time-course", 1, 0),
        ("counts", 0, 1),
        ("survival", 0, 1),
        ("six-panels", 5, 6),
    ],
)
def test_an_example_is_computed_exported_and_edited(
    client: TestClient, slug: str, charts: int, panels: int, locale: str
) -> None:
    created = client.post(f"{API}/examples/{slug}/projects", json={"locale": locale})
    assert created.status_code == 201, created.text
    # The answer comes before the charts are drawn; the job tells when they are.
    assert created.json()["job"]["stage"] == "queued"
    session = client.get(f"{API}/projects/{created.json()['projectId']}").json()
    assert session["job"]["stage"] == "ready"
    assert session["source"]["kind"] == "example"
    assert ("ynthetic" if locale == "en" else "合成") in session["source"]["name"]
    base = f"{API}/projects/{session['projectId']}/research"

    listed = client.get(base + "/charts").json()["charts"]
    saved = [client.get(f"{base}/charts/{item['id']}").json() for item in listed]
    assert len(saved) == charts
    for chart in saved:
        assert chart["spec"]["palette"] == "distinct_12"
        assert chart["spec"]["groupOrder"] == "table"
        exported(client, f"{base}/charts/{chart['id']}")
    boards = client.get(base + "/figure-boards").json()["boards"]
    assert len(boards) == (1 if panels else 0)
    for board in boards:
        assert len(board["spec"]["panels"]) == panels
        drawn(client, f"{base}/figure-boards/{board['id']}")
        exported(client, f"{base}/figure-boards/{board['id']}")

    # Change the first number of the table, then draw again.
    revision = client.get(base).json()["revisionId"]
    table = client.get(base + "/table", params={"revision": revision}).json()["table"]
    cells = [list(row) for row in table["cells"]]
    # The first column of a survival table is a time; the second one says only whether it ended.
    column = 0 if table["tableType"] == "survival" else 1
    cells[1][column] = str(float(cells[1][column]) + 1).removesuffix(".0")
    request = {
        key: table[key]
        for key in ("tableType", "replicates", "unit", "xUnit")
        if table.get(key) is not None
    }
    edited = apply_table(client, base, {**request, "cells": cells}, revision)
    assert edited != revision
    if saved:
        # The chart of the applied table, drawn from its changed numbers.
        [chart] = [item for item in saved if item["revisionId"] == revision]
        again = client.post(base + "/charts", json={"revisionId": edited, "spec": chart["spec"]})
        assert again.status_code == 200, again.text
        assert again.json()["resultSha256"] != chart["resultSha256"]
        names = [[group["label"] for group in item["groups"]] for item in (chart, again.json())]
        assert names[0] == names[1]
    for board in boards:
        renamed = {**board["spec"], "title": "Edited"}
        assert client.post(base + "/figure-boards", json=renamed).status_code == 200


def drawn(client: TestClient, url: str) -> None:
    """Wait for the figure queue."""
    for _ in range(600):
        state = client.get(url).json()["artifactState"]
        if state not in {"queued", "running"}:
            break
        time.sleep(0.05)
    assert state == "ready"


def exported(client: TestClient, url: str) -> None:
    for form, magic in (("svg", b"<?xml"), ("png", b"\x89PNG"), ("pdf", b"%PDF"), ("tiff", b"II")):
        answer = client.get(f"{url}/artifact/{form}")
        assert answer.status_code == 200 and answer.content.startswith(magic), form


def test_an_example_chart_is_the_chart_a_person_gets(client: TestClient) -> None:
    """Built by the same functions, so it follows today's defaults and keeps none of its own."""
    created = client.post(f"{API}/examples/groups/projects", json={}).json()
    base = f"{API}/projects/{created['projectId']}/research"
    named = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))["charts"]["cytokine"]["spec"]
    named = {
        **named,
        "title": named["title"]["en"],
        "test": {**named["test"], "control": named["test"]["control"]["en"]},
    }
    assert not {"summary", "palette", "groupOrder", "summaryUnit"} & named.keys()
    revision = client.get(base).json()["revisionId"]
    asked = client.post(base + "/charts", json={"revisionId": revision, "spec": named}).json()
    listed = client.get(base + "/charts").json()["charts"]
    [example] = [item["id"] for item in listed if item["id"] != asked["id"]]
    assert client.get(f"{base}/charts/{example}").json()["resultSha256"] == asked["resultSha256"]


def test_a_copy_keeps_the_order_of_the_drawings(client: TestClient) -> None:
    identifier = table_project(client)
    base = f"{API}/projects/{identifier}/research"
    revision = client.get(base).json()["revisionId"]
    names = ["first", "second", "third"]
    for name in names:
        spec = {"revisionId": revision, "spec": {"title": name}}
        chart = client.post(base + "/charts", json=spec).json()["id"]
    boards = [
        client.post(base + "/figure-boards", json={"panelChartIds": [chart], "title": name})
        for name in names
    ]
    for board in boards:
        drawn(client, f"{base}/figure-boards/{board.json()['id']}")

    def order(project_id: str) -> list[Any]:
        root = f"{API}/projects/{project_id}/research"
        charts = client.get(root + "/charts").json()["charts"]
        figures = client.get(root + "/figure-boards").json()["boards"]
        [listed] = [
            item
            for item in client.get(f"{API}/projects").json()["projects"]
            if item["id"] == project_id
        ]
        # The picture on the home screen is the last drawing, and the project opens there.
        picture = listed["thumbnailUrl"].split("/artifact/")[0].rsplit("/", 1)[1]
        assert picture == figures[0]["id"]
        return [
            [item["spec"]["title"] for item in charts],
            [item["spec"]["title"] for item in figures],
            listed["view"],
        ]

    # A copy gets new ids, by which equal times would be ordered: by luck once, not in five copies.
    copies = [
        client.post(f"{API}/projects/{identifier}/duplicate").json()["projectId"] for _ in range(5)
    ]
    assert order(identifier) == [names[::-1], names[::-1], "figures"]
    assert [order(copy) for copy in copies] == [order(identifier)] * 5


@pytest.mark.parametrize("start", ["example", "import"])
def test_a_project_is_listed_only_once_it_is_ready(client: TestClient, start: str) -> None:
    """A stop between "saved" and "ready" left a project in the list that could not be opened."""
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        connection.execute(
            "CREATE TRIGGER stop BEFORE UPDATE ON jobs WHEN NEW.stage = 'ready' "
            "BEGIN SELECT RAISE(ABORT, 'stopped here'); END"
        )
    if start == "import":
        identifier = project(client)
    else:
        created = client.post(f"{API}/examples/groups/projects", json={})
        identifier = created.json()["projectId"]
    assert client.get(f"{API}/projects").json()["projects"] == []
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        row = connection.execute(
            "SELECT storage_mode, expires_at FROM projects WHERE id = ?", (identifier,)
        ).fetchone()
    # It stays temporary, and so goes by itself.
    assert row[0] == "temporary-cloud" and row[1]


def test_a_paste_waits_for_one_chart_of_an_example_not_for_all(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawing = threading.Lock()
    save = research_new_chart.save_new_chart
    pasted: list[Any] = []
    paste = threading.Thread(target=lambda: pasted.append(table_project(client)))
    finished_early: list[bool] = []

    def watched(*args: Any) -> Any:
        assert drawing.acquire(blocking=False), "two drawings at a time"
        try:
            if paste.ident is None:
                paste.start()
            return save(*args)
        finally:
            drawing.release()

    update = SqliteProjectStore.update_job

    def between(self: SqliteProjectStore, job_id: str, **state: Any) -> None:
        # Called before each chart: by then the paste of the first one's time can be done.
        if state.get("stage") == "profiling" and paste.ident is not None and not finished_early:
            paste.join(20)
            finished_early.append(not paste.is_alive())
        update(self, job_id, **state)

    monkeypatch.setattr(table_projects, "save_new_chart", watched)
    monkeypatch.setattr(SqliteProjectStore, "update_job", between)
    client.post(f"{API}/examples/six-panels/projects", json={})
    paste.join()
    assert finished_early == [True] and pasted


def test_what_stopped_an_example_does_not_speak_of_a_file(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> None:
        raise RuntimeError("disk")

    monkeypatch.setattr(table_project_routes, "build_example", fail)
    failed = client.post(f"{API}/examples/groups/projects", json={}).json()["job"]["id"]
    assert client.get(f"{API}/jobs/{failed}").json()["errorCode"] == "project-failed"

    # Both were being filled when the program stopped, long ago.
    example = client.post(f"{API}/examples/groups/projects", json={}).json()["job"]["id"]
    upload = client.get(f"{API}/projects/{project(client)}").json()["job"]["id"]
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        connection.execute(
            "UPDATE jobs SET stage = 'profiling', updated_at = '2020-01-01T00:00:00.000000Z' "
            "WHERE id IN (?, ?)",
            (example, upload),
        )
    store = client.app.state.project_store  # type: ignore[attr-defined]
    assert store.recover_stale_jobs() == 2
    states = [client.get(f"{API}/jobs/{identifier}").json() for identifier in (example, upload)]
    assert [state["errorCode"] for state in states] == [
        "project-interrupted",
        "processing-interrupted",
    ]
    assert "file" not in states[0]["message"] and "Upload the file again." in states[1]["message"]
    for language in ("en", "zh"):
        path = Path(__file__).parents[2] / "web" / "src" / "messages" / f"{language}.json"
        texts = json.loads(path.read_text(encoding="utf-8"))["serviceErrors"]
        assert {"project-failed", "project-interrupted"} <= texts.keys()
