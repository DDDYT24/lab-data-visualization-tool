from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from matplotlib import rc_context
from test_api import _chart
from test_research_api import project, settings, unlock
from test_research_figure_board import charts

import labviz_api.classic_chart_render as classic_render
import labviz_api.research_figure_store as figure_store
import labviz_api.research_tiff as research_tiff
from labviz_api import cancellation
from labviz_api.main import create_app
from labviz_api.persistence.sqlite import SqliteProjectStore
from labviz_api.research_figure_board import SceneIndex
from labviz_api.research_figure_store import insert_artifacts
from labviz_api.research_store import ResearchStore


def _objects(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if path.is_file()}


def _queue(client: TestClient, base: str, spec: dict[str, Any]) -> str:
    saved = client.post(base, params={"deferArtifacts": "true"}, json=spec)
    assert saved.status_code == 202, saved.text
    assert saved.json()["artifactState"] == "queued"
    return str(saved.json()["id"])


def _classic_project(client: TestClient) -> str:
    saved = client.post("/api/v1/samples/thermal-response/projects")
    assert saved.status_code == 202, saved.text
    assert client.get(f"/api/v1/jobs/{saved.json()['job']['id']}").json()["stage"] == "ready"
    return str(saved.json()["projectId"])


def test_export_tombstones_are_project_scoped_and_expire(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    monkeypatch.setattr(cancellation, "monotonic", lambda: now)
    operations = cancellation.ExportOperations()
    assert operations.cancel("a", "id") == "cancelled"
    with pytest.raises(cancellation.Cancelled), operations.track("a", "id"):
        pytest.fail("A cancelled operation started")
    with operations.track("b", "id") as token:
        assert token is not None
        with pytest.raises(cancellation.OperationInUse), operations.track("b", "id"):
            pytest.fail("A duplicate operation started")
    now = 59.0
    assert operations.cancel("a", "id") == "cancelled"
    assert operations.cancel("b", "id") == "not-cancellable"
    now = 61.0
    with operations.track("a", "id"):
        pass


def test_cancel_running_and_queued_figures_then_retry_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1796601600")
    config = settings(tmp_path)
    app = create_app(config)
    worker = app.state.research.figures.jobs
    entered, release, ready = threading.Event(), threading.Event(), threading.Event()
    with rc_context({"svg.hashsalt": "cancel-test"}), TestClient(app) as client:
        unlock(client)
        identifier = project(client)
        spec = {"panelChartIds": [charts(client, identifier)[0]["id"]]}
        base = f"/api/v1/projects/{identifier}/research/figure-boards"
        objects = _objects(config.object_storage_root)

        def hold_start() -> None:
            entered.set()
            assert release.wait(20)

        monkeypatch.setattr(worker, "on_start", hold_start)
        monkeypatch.setattr(worker, "on_preview", lambda *_: ready.set())
        running = _queue(client, base, spec)
        try:
            assert entered.wait(20)
            queued = _queue(client, base, spec)
            denied = TestClient(app)
            try:
                # No local session. Access failure must not mark the queued job.
                assert denied.post(f"{base}/{queued}/cancel").status_code == 403
            finally:
                denied.close()
            assert client.get(f"{base}/{queued}").json()["artifactState"] == "queued"
            assert client.post(f"{base}/{queued}/cancel").json() == {"status": "cancelled"}
            assert client.post(f"{base}/{queued}/cancel").json() == {"status": "not-cancellable"}
            for _ in range(2):
                assert client.post(f"{base}/{running}/cancel").json() == {"status": "cancelling"}
            with ResearchStore(config.database_path).connect() as connection:
                row = connection.execute(
                    "SELECT state,error FROM research_figure_jobs WHERE board_id=?", (running,)
                ).fetchone()
                assert tuple(row) == ("running", figure_store.CANCELLED_ERROR)
                assert (
                    connection.execute("SELECT count(*) FROM research_figure_artifacts").fetchone()[
                        0
                    ]
                    == 0
                )
            assert _objects(config.object_storage_root) == objects
            # The running job still owns its slot. This layout uses the freed queue slot.
            next_id = _queue(client, base, spec)
        finally:
            release.set()
        assert ready.wait(20)
        for board_id in (queued, running):
            cancelled = client.get(f"{base}/{board_id}").json()
            assert cancelled["artifactState"] == "failed"
            assert cancelled["artifactRefusal"] == "job-cancelled"
            assert client.post(f"{base}/{board_id}/cancel").json() == {"status": "not-cancellable"}
        with ResearchStore(config.database_path).connect() as connection:
            assert [
                row[0]
                for row in connection.execute("SELECT board_id FROM research_figure_artifacts")
            ] == [next_id]
            assert [
                row[0]
                for row in connection.execute("SELECT board_id FROM research_figure_panel_plans")
            ] == [next_id]

    reopened = create_app(config)
    retry_ready = threading.Event()
    reopened.state.research.figures.jobs.on_preview = lambda *_: retry_ready.set()
    with rc_context({"svg.hashsalt": "cancel-test"}), TestClient(reopened) as client:
        unlock(client)
        for board_id in (queued, running):
            assert client.get(f"{base}/{board_id}").json()["artifactRefusal"] == "job-cancelled"
        assert client.post(f"{base}/{running}/retry").status_code == 202
        assert retry_ready.wait(20)
        for kind in ("png", "svg", "pdf"):
            expected = client.get(f"{base}/{next_id}/artifact/{kind}")
            retried = client.get(f"{base}/{running}/artifact/{kind}")
            assert expected.status_code == retried.status_code == 200
            assert expected.content == retried.content
        assert client.post(f"{base}/{running}/cancel").json() == {"status": "not-cancellable"}
    # The worker releases running and queued slots exactly once.
    for current in (worker, reopened.state.research.figures.jobs):
        assert current.slots.acquire(blocking=False)
        assert current.slots.acquire(blocking=False)
        assert not current.slots.acquire(blocking=False)
        current.slots.release()
        current.slots.release()


@pytest.mark.parametrize("cancel_first", [True, False])
def test_figure_cancel_and_publication_choose_one_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_first: bool
) -> None:
    config = settings(tmp_path)
    app = create_app(config)
    worker = app.state.research.figures.jobs
    entered, release, cancelling = threading.Event(), threading.Event(), threading.Event()
    original_index = SceneIndex.build

    def pause_after_index(scene: dict[str, Any]) -> SceneIndex:
        index = original_index(scene)
        entered.set()
        assert release.wait(20)
        return index

    def pause_before_insert(*args: Any) -> None:
        entered.set()
        assert release.wait(20)
        insert_artifacts(*args)

    def cancel(*args: Any) -> str:
        cancelling.set()
        return str(worker.cancel(*args))

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        unlock(client)
        identifier = project(client)
        spec = {"panelChartIds": [charts(client, identifier)[0]["id"]]}
        base = f"/api/v1/projects/{identifier}/research/figure-boards"
        objects = _objects(config.object_storage_root)
        if cancel_first:
            monkeypatch.setattr(SceneIndex, "build", staticmethod(pause_after_index))
        else:
            monkeypatch.setattr(figure_store, "insert_artifacts", pause_before_insert)
        board_id = _queue(client, base, spec)
        url = f"{base}/{board_id}"
        try:
            assert entered.wait(20)
            pending = pool.submit(cancel, identifier, board_id)
            assert cancelling.wait(20)
            if cancel_first:
                assert pending.result(timeout=20) == "cancelling"
        finally:
            release.set()
        if not cancel_first:
            assert pending.result(timeout=20) == "not-cancellable"
        worker.close()
        assert client.get(url).json()["artifactState"] == ("failed" if cancel_first else "ready")
        with ResearchStore(config.database_path).connect() as connection:
            assert connection.execute("SELECT count(*) FROM research_figure_artifacts").fetchone()[
                0
            ] == (0 if cancel_first else 1)
        if cancel_first:
            assert _objects(config.object_storage_root) == objects


@pytest.mark.parametrize("tiff", [False, True])
def test_classic_cancel_before_or_during_render_preserves_storage_and_export_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiff: bool
) -> None:
    config = settings(tmp_path)
    app = create_app(config)
    entered, release = threading.Event(), threading.Event()
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        unlock(client)
        identifier = _classic_project(client)
        base = f"/api/v1/projects/{identifier}/exports"
        url = base + ("/tiff?dpi=300" if tiff else "")
        cancel_url = base + "/operations"
        body = {"chart": _chart()}
        objects = _objects(config.object_storage_root)

        def cancel(operation_id: str) -> Any:
            response = client.post(f"{cancel_url}/{operation_id}/cancel")
            assert response.status_code == 200, response.text
            return response.json()

        assert cancel("early") == cancel("early") == {"status": "cancelled"}
        early = client.post(url, headers={"X-Export-Operation": "early"}, json=body)
        assert early.status_code == 409 and early.json()["code"] == "export-cancelled"

        target, name = (research_tiff, "encode_tiff") if tiff else (classic_render, "draw_panel")
        original = getattr(target, name)

        def pause(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(20)
            return result

        monkeypatch.setattr(target, name, pause)
        pending = pool.submit(
            client.post, url, headers={"X-Export-Operation": "running"}, json=body
        )
        try:
            assert entered.wait(20)
            denied = TestClient(app)
            try:
                assert denied.post(f"{cancel_url}/running/cancel").status_code == 403
            finally:
                denied.close()
            assert cancel("running") == cancel("running") == {"status": "cancelling"}
        finally:
            release.set()
        stopped = pending.result(timeout=20)
        assert stopped.status_code == 409 and stopped.json()["code"] == "export-cancelled"
        assert cancel("running") == {"status": "cancelled"}
        with ResearchStore(config.database_path).connect() as connection:
            assert connection.execute("SELECT count(*) FROM exports").fetchone()[0] == 0
        assert _objects(config.object_storage_root) == objects

        first = client.post(url, json=body)
        second = client.post(url, headers={"X-Export-Operation": "retry"}, json=body)
        assert first.status_code == second.status_code == 200
        assert cancel("retry") == {"status": "not-cancellable"}
        if not tiff:
            assert first.json()["status"] == second.json()["status"] == "ready"
            first = client.get(first.json()["downloadUrl"])
            second = client.get(second.json()["downloadUrl"])
            assert first.status_code == second.status_code == 200
        assert first.headers["content-type"] == second.headers["content-type"]
        assert first.content == second.content


def test_classic_publication_claim_wins_before_storage_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(settings(tmp_path))
    entered, release = threading.Event(), threading.Event()
    original = SqliteProjectStore.create_publication_export

    def publish(store: SqliteProjectStore, **kwargs: Any) -> dict[str, Any]:
        entered.set()
        assert release.wait(20)
        return original(store, **kwargs)

    monkeypatch.setattr(SqliteProjectStore, "create_publication_export", publish)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        unlock(client)
        identifier = _classic_project(client)
        url = f"/api/v1/projects/{identifier}/exports"
        pending = pool.submit(
            client.post, url, headers={"X-Export-Operation": "publish"}, json={"chart": _chart()}
        )
        try:
            assert entered.wait(20)
            response = client.post(url + "/operations/publish/cancel")
            assert response.status_code == 200
            assert response.json() == {"status": "not-cancellable"}
        finally:
            release.set()
        assert pending.result(timeout=20).json()["status"] == "ready"
