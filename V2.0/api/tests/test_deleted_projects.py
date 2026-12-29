"""A deleted project can be restored for thirty days; then it is gone with its files."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_table_projects import API, COLUMN, table_project

from labviz_api.local_projects import rows
from labviz_api.main import create_app
from labviz_api.persistence.exceptions import PersistenceNotFound
from labviz_api.persistence.sqlite import SqliteProjectStore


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
    clock = Mock(now=Mock(return_value=datetime.now(UTC) + timedelta(days=29)))
    monkeypatch.setattr(rows, "datetime", clock)
    assert [item["id"] for item in deleted(client)] == [second]
    clock.now.return_value += timedelta(days=2)
    unlock(client)
    assert deleted(client) == [] and listed(client) == [kept]
    assert client.post(f"{API}/projects/{second}/restore").status_code == 404
    assert files(tmp_path) == few


def test_two_deletions_at_once_do_not_remove_a_project_for_good(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    identifier, chart = with_chart(client, "Twice")
    before = client.get(chart).json()
    both, real = threading.Barrier(2, timeout=30), SqliteProjectStore.delete_project

    def together(*args: Any, **named: Any) -> bool:
        both.wait()  # Each has found the project before either deletes it.
        return real(*args, **named)

    monkeypatch.setattr(SqliteProjectStore, "delete_project", together)
    codes: list[int] = []

    def erase() -> None:
        codes.append(client.delete(f"{API}/projects/{identifier}").status_code)

    threads = [threading.Thread(target=erase) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert codes == [204, 204]
    assert client.post(f"{API}/projects/{identifier}/restore").status_code == 200
    assert client.get(chart).json() == before


def test_a_project_restored_meanwhile_is_not_removed(client: TestClient) -> None:
    identifier, _ = with_chart(client, "Back")
    client.delete(f"{API}/projects/{identifier}")
    store = client.app.state.repository  # type: ignore[attr-defined]
    with sqlite3.connect(store.database_path) as connection:
        ((owner,),) = connection.execute("SELECT owner_user_id FROM projects")
    client.post(f"{API}/projects/{identifier}/restore")
    assert store.purge(identifier, owner) is False
    assert store.discard(identifier) is False
    assert listed(client) == [identifier]


def test_what_is_saved_after_the_deletion_does_not_undo_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    identifier, _ = with_chart(client, "Saved late")
    real = SqliteProjectStore.save_project

    def late(*args: Any, **named: Any) -> Any:
        assert client.delete(f"{API}/projects/{identifier}").status_code == 204
        return real(*args, **named)

    monkeypatch.setattr(SqliteProjectStore, "save_project", late)
    client.post(f"{API}/projects/{identifier}/save")
    assert listed(client) == [] and [item["id"] for item in deleted(client)] == [identifier]
    # Nor is a link made that would come alive with the project.
    store = client.app.state.project_store  # type: ignore[attr-defined]
    with pytest.raises(PersistenceNotFound):
        store.create_share(project_id=identifier, owner_user_id="owner", downloads_enabled=True)


def test_levels_stored_sorted_are_listed_as_the_table_has_them(client: TestClient) -> None:
    rows = [["Dose", "A", "A"], ["Vehicle", "1", "2"], ["Low", "2", "3"], ["High", "3", "5"]]
    identifier = table_project(client, {"tableType": "grouped", "cells": rows})
    base = f"{API}/projects/{identifier}/research"
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        connection.execute(
            "UPDATE research_public_views SET data_json=json_set(json_remove(data_json,"
            "'$.levelsOfTable'),'$.levels',json(?))",
            (json.dumps(["High", "Low", "Vehicle"]),),
        )
    assert client.get(base).json()["data"]["levels"] == ["Vehicle", "Low", "High"]


def test_a_project_that_never_opened_goes_at_once(client: TestClient) -> None:
    identifier = table_project(client)
    with sqlite3.connect(client.app.state.settings.database_path) as connection:  # type: ignore[attr-defined]
        connection.execute("UPDATE jobs SET stage='failed' WHERE project_id=?", (identifier,))
    assert client.delete(f"{API}/projects/{identifier}").status_code == 204
    assert deleted(client) == []
