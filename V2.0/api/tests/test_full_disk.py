"""A disk without room: a clear answer, nothing half written, nothing lost, and on again after.

No disk is filled. The writes fail where they are made: a changed row of SQLite with the error
SQLite gives, and a flushed file with the one Windows gives.
"""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import settings, unlock
from test_table_projects import COLUMN, NOTES, table_project

import labviz_api.research_figure_jobs as jobs
from labviz_api.artifacts import local_artifact_store
from labviz_api.main import create_app
from labviz_api.persistence_types import storage_full
from labviz_api.research_figure_render import render_board

WEB = Path(__file__).resolve().parents[2] / "web/src/messages"
CSV = {"file": ("original.csv", b"x,y\n1,2\n2,3\n", "text/csv")}


class Disk:
    """What has no room: `rows` of the database, `files`, or neither."""

    rows = False
    files = False


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> Disk:
    state = Disk()

    class Connection(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            before = self.total_changes
            cursor = super().execute(sql, parameters)
            if state.rows and self.total_changes != before:
                self.rollback()  # As SQLite does by itself for SQLITE_FULL.
                error = sqlite3.OperationalError("database or disk is full")
                error.sqlite_errorcode = sqlite3.SQLITE_FULL
                raise error
            return cursor

    connect, flush = sqlite3.connect, os.fsync

    def opened(*args: Any, **kwargs: Any) -> Any:
        return connect(*args, **{"factory": Connection, **kwargs})

    def flushed(descriptor: int) -> None:
        if state.files:
            raise OSError(errno.ENOSPC, "No space left on device")
        flush(descriptor)

    monkeypatch.setattr(sqlite3, "connect", opened)
    monkeypatch.setattr(os, "fsync", flushed)
    return state


@pytest.fixture
def client(tmp_path: Path, disk: Disk) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path)), raise_server_exceptions=False) as client:
        unlock(client)
        yield client


def stored(root: Path) -> tuple[dict[str, list[Any]], dict[str, bytes]]:
    with closing(sqlite3.connect(root / "test.db")) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        rows = {
            table: connection.execute(f'SELECT * FROM "{table}"').fetchall() for table in tables
        }
    objects = root / "objects"
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in objects.rglob("*")
        if path.is_file()
    }
    return rows, files


def wait_figure(client: TestClient, url: str) -> dict[str, Any]:
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        view = client.get(url).json()
        if view["artifactState"] in ("ready", "failed"):
            return dict(view)
        time.sleep(0.05)
    raise AssertionError(view)


def test_every_write_is_refused_and_goes_on_when_there_is_room(
    client: TestClient, disk: Disk, tmp_path: Path
) -> None:
    api = "/api/v1/projects"
    identifier = table_project(client)
    base = f"{api}/{identifier}/research"
    revision = client.get(base).json()["revisionId"]
    chart = client.post(base + "/charts", json={"revisionId": revision, "spec": {}}).json()["id"]
    board = {"panelChartIds": [chart]}
    figure = client.post(base + "/figure-boards", json=board).json()["id"]
    figure_url = f"{base}/figure-boards/{figure}"
    assert wait_figure(client, figure_url)["artifactState"] == "ready"
    source = client.post(base + "/table", json=COLUMN).json()["table"]
    files = {"files": (source["name"], source["text"], "text/tab-separated-values")}
    form = {"plan": json.dumps(source["plan"]), "expectedRevision": revision}
    staged = client.post(base + "/preview", data=form, files=files).json()["token"]
    checked = client.post(base + "/outputs/preview", json={"boardId": figure}).json()["token"]
    imported = client.post(api, files=CSV).json()["projectId"]
    quick = client.get(f"{api}/{imported}/workspace").json()["chart"]
    writes: dict[str, tuple[str, str, dict[str, Any]]] = {
        "a new table": ("POST", api + "/table", {"json": {"table": COLUMN}}),
        "an import": ("POST", api, {"files": CSV}),
        "a title": ("PATCH", f"{api}/{identifier}/title", {"json": {"title": "Renamed"}}),
        "a changed table": ("POST", base + "/preview", {"data": form, "files": files}),
        "a chart": ("POST", base + "/charts", {"json": {"revisionId": revision, "spec": {}}}),
        "a figure": ("POST", base + "/figure-boards", {"json": board}),
        "a template": ("POST", base + "/templates", {"json": {"boardId": figure, "name": "T"}}),
        "an output": (
            "POST",
            base + "/outputs",
            {"json": {"token": checked, "notes": NOTES, "reviewedIncludedData": True}},
        ),
        "a quick plot": ("PUT", f"{api}/{imported}/chart", {"json": {"chart": quick}}),
        "an export": ("POST", f"{api}/{imported}/exports", {"json": {"chart": quick}}),
        "an applied table": (
            "POST",
            base + "/apply",
            {"json": {"token": staged, "expectedRevision": revision}},
        ),
    }
    writes["an export"][2]["json"]["format"] = "png"
    before = stored(tmp_path)

    # The others write rows only.
    for kind, names in (("rows", set(writes)), ("files", {"an output", "an export"})):
        setattr(disk, kind, True)
        for name in sorted(names):
            method, url, body = writes[name]
            answer = client.request(method, url, **body)
            assert (answer.status_code, answer.json().get("code")) == (507, "storage-full"), name
        # Everything saved is still there to look at.
        table = f"{base}/table?revision={revision}"
        for url in (api, base, table, base + "/charts", figure_url):
            assert client.get(url).status_code == 200, url
        for format in ("png", "svg", "pdf"):
            assert client.get(f"{figure_url}/artifact/{format}").status_code == 200
        setattr(disk, kind, False)
        now = stored(tmp_path)[0]
        # An export keeps the chart it was asked for first, which moves the time of the project.
        late = {"projects"} if kind == "files" else set()
        assert {table for table in now if now[table] != before[0][table]} <= late
    after = stored(tmp_path)
    assert before[1].items() <= after[1].items()
    assert not [name for name in after[1] if ".labviz-" in name]

    for name, (method, url, body) in writes.items():
        answer = client.request(method, url, **body)
        assert answer.status_code < 300, (name, answer.text)
        if name == "a changed table":
            # It takes the place of the one that was waiting to be applied.
            writes["an applied table"][2]["json"]["token"] = answer.json()["token"]


def test_the_error_of_sqlite_itself_is_recognised(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "small.db")) as connection:
        connection.execute("CREATE TABLE t (v BLOB)")
        connection.execute("PRAGMA max_page_count = 4")
        with pytest.raises(sqlite3.OperationalError) as caught:
            connection.execute("INSERT INTO t VALUES (zeroblob(100000))")
    assert storage_full(caught.value)
    assert not storage_full(sqlite3.OperationalError("database is locked"))
    windows = OSError(errno.ENOSPC, "There is not enough space on the disk")
    assert storage_full(windows) and not storage_full(PermissionError(errno.EACCES, "denied"))
    wrapped = ValueError("The body could not be read.")
    wrapped.__cause__ = windows
    assert storage_full(wrapped)


def test_a_chain_of_errors_that_leads_back_to_itself_ends() -> None:
    # A handler that raises again while handling can leave one; the API then never answered.
    first, second = ValueError("first"), ValueError("second")
    first.__context__, second.__context__ = second, first
    assert not storage_full(first)
    second.__context__ = OSError(errno.ENOSPC, "full")
    second.__context__.__context__ = first
    assert storage_full(first)


def test_an_object_without_its_details_does_not_stay(
    client: TestClient, disk: Disk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = local_artifact_store(tmp_path / "test.db")
    flush, flushed = os.fsync, []

    def second_fails(descriptor: int) -> None:
        flushed.append(descriptor)
        if len(flushed) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        flush(descriptor)

    before = set((tmp_path / "objects").rglob("*"))
    monkeypatch.setattr(os, "fsync", second_fails)
    with pytest.raises(OSError):
        store.put(b"picture", media_type="image/png")
    left = [path for path in set((tmp_path / "objects").rglob("*")) - before if path.is_file()]
    assert left == []
    digest = store.put(b"picture", media_type="image/png").sha256
    assert store.read(digest) == b"picture"


@pytest.mark.parametrize("kind", ["rows", "files"])
def test_a_figure_that_found_no_room_says_so_and_is_drawn_later(
    client: TestClient, disk: Disk, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    identifier = table_project(client)
    base = f"/api/v1/projects/{identifier}/research"
    revision = client.get(base).json()["revisionId"]
    chart = client.post(base + "/charts", json={"revisionId": revision, "spec": {}}).json()["id"]
    render = render_board

    def filled(*args: Any, **kwargs: Any) -> Any:
        drawn = render(*args, **kwargs)
        setattr(disk, kind, True)
        return drawn

    monkeypatch.setattr(jobs, "render_board", filled)
    saved = client.post(
        base + "/figure-boards?deferArtifacts=true", json={"panelChartIds": [chart]}
    )
    url = f"{base}/figure-boards/{saved.json()['id']}"
    if kind == "rows":
        deadline = time.monotonic() + 40
        worker = client.app.state.research.figures.jobs  # type: ignore[attr-defined]
        while not worker.unrecorded and time.monotonic() < deadline:
            time.sleep(0.05)
        assert client.get(url).json()["artifactState"] == "running"
        disk.rows = False
    view = wait_figure(client, url)
    assert (view["artifactState"], view["artifactRefusal"]) == ("failed", "storage-full")
    setattr(disk, kind, False)
    monkeypatch.setattr(jobs, "render_board", render)
    assert client.post(url + "/retry").status_code == 202
    assert wait_figure(client, url)["artifactState"] == "ready"


def test_an_import_that_found_no_room_ends(client: TestClient, disk: Disk) -> None:
    uploaded = client.post("/api/v1/projects", files=CSV).json()
    repository = client.app.state.repository  # type: ignore[attr-defined]
    disk.rows = True
    failure = {"stage": "failed", "progress": 100, "message": "", "error_code": "storage-full"}
    repository.update_job(uploaded["job"]["id"], **failure)
    status = f"/api/v1/jobs/{uploaded['job']['id']}"
    assert client.get(status).json()["stage"] == "failed"
    disk.rows = False
    assert client.get(status).json()["stage"] == "failed"
    assert repository.unrecorded == {}


def test_a_project_opens_on_a_full_disk_without_its_cache(
    client: TestClient, disk: Disk, tmp_path: Path
) -> None:
    base = f"/api/v1/projects/{table_project(client)}/research"
    first = client.get(base).json()
    with closing(sqlite3.connect(tmp_path / "test.db")) as connection, connection:
        connection.execute("DELETE FROM research_prepared")
    disk.rows = True
    assert client.get(base).json() == first
    disk.rows = False
    assert client.get(base).json() == first


def test_the_service_starts_on_a_full_disk(tmp_path: Path, disk: Disk) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{table_project(client)}/research"
        first = client.get(base).json()
        cut_off = client.post("/api/v1/projects", files=CSV).json()["job"]["id"]
    with closing(sqlite3.connect(tmp_path / "test.db")) as connection, connection:
        connection.execute(
            "UPDATE jobs SET stage='profiling', updated_at='2020-01-01T00:00:00Z' WHERE id=?",
            (cut_off,),
        )
    disk.rows = disk.files = True
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        assert client.get(base).json() == first
        assert client.get("/api/v1/projects").status_code == 200
        disk.rows = disk.files = False
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        assert client.get(f"/api/v1/jobs/{cut_off}").json()["stage"] == "failed"


def test_the_browser_has_the_words() -> None:
    texts = [
        json.loads((WEB / f"{language}.json").read_text(encoding="utf-8"))["serviceErrors"]
        for language in ("en", "zh")
    ]
    assert "storage-full" in texts[0] and "磁盘" in texts[1]["storage-full"]
