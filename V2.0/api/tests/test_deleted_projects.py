"""A deleted project can be restored for thirty days; then it is gone with its files."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_table_projects import API, COLUMN, table_project

from labviz_api import repository
from labviz_api.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        yield client


def deleted(client: TestClient) -> list[dict[str, Any]]:
    answer = client.get(f"{API}/recovery/projects")
    assert answer.status_code == 200, answer.text
    return list(answer.json()["projects"])


def listed(client: TestClient) -> list[str]:
    return [item["id"] for item in client.get(f"{API}/projects").json()["projects"]]


def files(tmp_path: Path) -> int:
    return sum(path.is_file() for path in (tmp_path / "objects").rglob("*"))


def with_chart(client: TestClient, title: str) -> tuple[str, str]:
    identifier = table_project(client, title=title)
    base = f"{API}/projects/{identifier}/research"
    revision = client.get(base).json()["revisionId"]
    made = client.post(base + "/charts", json={"revisionId": revision, "spec": {}})
    return identifier, f"{base}/charts/{made.json()['id']}"


def test_a_project_of_today_comes_back_with_its_charts(client: TestClient) -> None:
    first, chart = with_chart(client, "Today")
    second = table_project(client, title="Other")
    before = client.get(chart).json()
    assert client.delete(f"{API}/projects/{first}").status_code == 204
    assert listed(client) == [second]
    for path in ("", "/workspace", "/research"):
        assert client.get(f"{API}/projects/{first}{path}").status_code == 404
    assert client.get(chart).status_code == 404
    (item,) = deleted(client)
    assert (item["id"], item["title"], item["sourceKind"]) == (first, "Today", "table")
    assert item["storageMode"] == "saved-local" and item["purgeAfter"] > item["updatedAt"]
    # Deleted twice is not found, and not lost.
    assert client.delete(f"{API}/projects/{first}").status_code == 404

    assert client.post(f"{API}/projects/{first}/restore").json()["title"] == "Today"
    assert listed(client) == [first, second] and deleted(client) == []
    assert client.get(chart).json() == before
    assert client.post(f"{API}/projects/{first}/restore").status_code == 404


def test_an_imported_file_comes_back_in_its_mode(client: TestClient) -> None:
    identifier = project(client)
    before = client.get(f"{API}/projects/{identifier}/workspace").json()
    client.delete(f"{API}/projects/{identifier}")
    assert [item["chartType"] for item in deleted(client)] == [before["chart"]["type"]]
    client.post(f"{API}/projects/{identifier}/restore")
    after = client.get(f"{API}/projects/{identifier}/workspace").json()
    assert after["session"]["storageMode"] == before["session"]["storageMode"]
    assert after["chart"] == before["chart"]


def test_it_goes_for_good_when_asked_or_after_its_time(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, _ = with_chart(client, "Kept")
    few = files(tmp_path)
    tables = [{**COLUMN, "cells": [["A"], [str(value)], ["7"]]} for value in (1, 2)]
    first, second = (table_project(client, table) for table in tables)
    more = files(tmp_path)
    assert more >= few + 2
    # A project that was not deleted cannot be removed on this way.
    assert client.delete(f"{API}/recovery/projects/{kept}").status_code == 404
    for identifier in (first, second):
        client.delete(f"{API}/projects/{identifier}")
    assert files(tmp_path) == more
    assert client.delete(f"{API}/recovery/projects/{first}").status_code == 204
    assert few < files(tmp_path) < more
    assert [item["id"] for item in deleted(client)] == [second]
    now = repository.utc_now()
    monkeypatch.setattr(repository, "utc_now", lambda: now + timedelta(days=29))
    assert [item["id"] for item in deleted(client)] == [second]
    monkeypatch.setattr(repository, "utc_now", lambda: now + timedelta(days=31))
    unlock(client)
    assert deleted(client) == [] and listed(client) == [kept]
    assert client.post(f"{API}/projects/{second}/restore").status_code == 404
    assert files(tmp_path) == few


def test_a_project_that_never_opened_goes_at_once(client: TestClient) -> None:
    identifier = table_project(client)
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        connection.execute("UPDATE jobs SET stage='failed' WHERE project_id=?", (identifier,))
    assert client.delete(f"{API}/projects/{identifier}").status_code == 204
    assert deleted(client) == []
