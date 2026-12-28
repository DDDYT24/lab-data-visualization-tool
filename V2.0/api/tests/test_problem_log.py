"""What a problem report may hold of the service: codes and places, and nothing of the user."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from fastapi.testclient import TestClient
from test_research_api import settings, unlock

from labviz_api import classic_import, project_routes, system_routes, table_project_routes
from labviz_api.main import create_app
from labviz_api.problem_log import LIMIT, ProblemLog

API = "/api/v1"
# In every place that a user names something. In lower case and as one word, so that a name which
# got through as "a code" or "a place" would be found as well.
MARK = "zebrafish7f3"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    folder = tmp_path / f"{MARK}-folder"
    folder.mkdir()
    app = create_app(settings(folder))
    with TestClient(app, raise_server_exceptions=False) as client:
        unlock(client)
        yield client


def problems(client: TestClient) -> list[dict[str, Any]]:
    answer = client.get(f"{API}/diagnostics")
    assert answer.status_code == 200
    assert MARK not in answer.text.lower()
    assert set(answer.json()) == {"system", "problems"}
    listed: list[dict[str, Any]] = answer.json()["problems"]
    return listed


def workbook() -> bytes:
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = f"{MARK}-sheet"
    sheet.append([f"{MARK}-dose", f"{MARK}-group", f"{MARK}-value"])
    for row in range(1, 7):
        sheet.append([row, f"{MARK}-{'ab'[row % 2]}", row * 1.5])
    target = io.BytesIO()
    book.save(target)
    return target.getvalue()


def test_no_name_or_value_of_a_marked_project_gets_into_the_list(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    created = client.post(
        f"{API}/projects",
        files={"file": (f"{MARK}.xlsx", workbook(), kind)},
        data={"experimentTitle": f"{MARK} title", "runLabel": f"{MARK} run"},
    )
    assert created.status_code == 202, created.text
    url = f"{API}/projects/{created.json()['projectId']}"
    assert MARK in client.get(url + "/workspace").text
    refused = {
        # A sheet that is not there, a file that is none, an address, a table and a chart of names.
        "sheet": client.post(
            f"{API}/projects",
            files={"file": (f"{MARK}.xlsx", workbook(), kind)},
            data={"sheetName": f"{MARK}-other"},
        ),
        "file": client.post(
            f"{API}/projects", files={"file": (f"{MARK}.exe", MARK.encode(), "text/csv")}
        ),
        "project": client.get(f"{API}/projects/{MARK}/workspace"),
        "address": client.get(f"{API}/{MARK}?name={MARK}"),
        "table": client.post(
            f"{API}/projects/table",
            json={
                "name": f"{MARK} note",
                "table": {
                    "tableType": "column",
                    "unit": MARK,
                    "cells": [[f"{MARK}-a", f"{MARK}-b"], [f"{MARK}-cell", "2"]],
                },
            },
        ),
        "plan": client.post(
            url + "/research/preview",
            data={"plan": json.dumps({MARK: MARK, "mapping": {"value": MARK}}), "batchLabel": MARK},
            files={"files": (f"{MARK}.csv", f"{MARK}\n{MARK}\n".encode(), "text/csv")},
        ),
        "chart": client.post(url + "/research/charts", json={"spec": {"title": MARK}}),
        "body": client.put(url + "/chart", json={"title": MARK, MARK: MARK}),
    }
    assert refused["project"].status_code == refused["address"].status_code == 404

    # The defect whose text repeats a value of the table, in a request and behind one.
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise KeyError(f"{MARK} C:\\Users\\{MARK}\\{MARK}.xlsx {MARK}@example.com")

    monkeypatch.setattr(classic_import, "build_preview", broken)
    monkeypatch.setattr(table_project_routes, "build_example", broken)
    failed = client.post(
        f"{API}/projects", files={"file": (f"{MARK}.csv", f"{MARK}\n1\n".encode(), "text/csv")}
    )
    assert failed.status_code == 202
    client.post(f"{API}/projects/{MARK}/research/{MARK}/{MARK}")

    listed = problems(client)
    assert len(listed) >= 6, listed
    assert {"project-not-found", "unexpected-error"} <= {entry["code"] for entry in listed}
    # The defect is found by its place, without its text.
    places = [entry["place"] for entry in listed if entry["code"] == "unexpected-error"]
    assert any(place.startswith("KeyError in classic_import.py:") for place in places), places
    routes = [entry["place"] for entry in listed if entry["code"] == "project-not-found"]
    assert f"GET {API}/projects/{{project_id}}/workspace" in routes


def test_an_unhandled_error_of_a_request_is_listed_by_kind_and_line(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ZeroDivisionError(MARK)

    monkeypatch.setattr(project_routes, "ProjectList", broken)
    monkeypatch.setattr(system_routes, "system", lambda: "Windows 11 (26300)")
    assert client.get(f"{API}/projects").status_code == 500
    entry = problems(client)[-1]
    assert (entry["code"], entry["status"]) == ("unexpected-error", 500)
    assert entry["place"].startswith(f"GET {API}/projects ZeroDivisionError in project_routes.py:")


def test_only_what_has_the_form_of_a_code_or_a_place_is_kept(tmp_path: Path) -> None:
    log = ProblemLog(None)
    for code in (None, 7, {MARK: 1}, "", f"The column {MARK}", "Zebrafish", "a_b", "a" + "-b" * 20):
        log.note(code, f"C:\\{MARK}", 400)
    assert [entry["code"] for entry in log.listed()] == ["unnamed"]
    assert log.listed()[0]["place"] == "" and log.listed()[0]["count"] == 8
    # An error from outside this package has no place in it and brings no text along.
    try:
        json.loads(MARK)
    except ValueError as error:
        record = logging.LogRecord(
            "labviz_api", 40, MARK, 1, f"{MARK} %s", (MARK,), (type(error), error, None)
        )
        log.emit(record)
    assert MARK not in json.dumps(log.listed())


def test_the_list_is_short_and_outlives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "problems.json"
    log = ProblemLog(path)
    for number in range(LIMIT + 5):
        log.note(f"code-{number}", "GET /api/v1/projects", 409)
    again = ProblemLog(path)
    assert again.listed() == log.listed()
    assert len(again.listed()) == LIMIT and again.listed()[-1]["code"] == f"code-{LIMIT + 4}"
    # A file that something else wrote brings nothing in.
    good = again.listed()[0]
    path.write_text(
        json.dumps(
            [good, MARK, {**good, "place": MARK}, {**good, "note": MARK}, {**good, "time": MARK}]
        ),
        encoding="utf-8",
    )
    assert ProblemLog(path).listed() == [good]
    for broken in ("", "{", "7", "null"):
        path.write_text(broken, encoding="utf-8")
        assert ProblemLog(path).listed() == []


def test_a_log_that_cannot_be_written_causes_no_problem(tmp_path: Path) -> None:
    log = ProblemLog(tmp_path / "missing" / "problems.json")
    log.note("project-not-found", "", 404)
    assert log.listed()[0]["code"] == "project-not-found"


def test_the_handler_leaves_with_its_service(tmp_path: Path) -> None:
    package = logging.getLogger("labviz_api")
    before = list(package.handlers)
    with TestClient(create_app(settings(tmp_path))):
        assert len(package.handlers) == len(before) + 1
    assert package.handlers == before


def test_a_refused_upload_is_listed_by_its_code(client: TestClient) -> None:
    client.post(f"{API}/projects", files={"file": (f"{MARK}.csv", b"a,a\n", "text/csv")})
    entry = problems(client)[-1]
    assert entry["code"] not in ("unnamed", "unexpected-error")
