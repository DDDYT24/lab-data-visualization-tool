"""Exports are drawn in a process of their own: the same files, cancelled, ended and closed."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_chart_draft import Workbench, column
from test_research_api import settings, unlock
from test_research_figure_jobs import wait_state

import labviz_api.export_process as exports
from labviz_api.cancellation import Cancelled, CancelToken
from labviz_api.error_origin import origin
from labviz_api.export_process import ExportProcess
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_figure_board import board_sources
from labviz_api.research_figure_jobs import draw_files
from labviz_api.research_figure_render import render_board

pytestmark = pytest.mark.export_process

NAMES = re.compile(rb"(?<=[#\"])[mp][0-9a-f]{10}(?=[\")])")


def double(value: int) -> tuple[int, int]:
    return os.getpid(), value * 2


def refuse() -> None:
    raise PreparationError("chart-cjk-font", "No font.", name="Noto")


def not_sendable() -> None:
    raise type("Local", (Exception,), {})("why")


def sleep(seconds: float) -> None:
    time.sleep(seconds)


def connected(port: int) -> None:
    """Held open as long as the process lives."""
    globals()["connection"] = socket.create_connection(("127.0.0.1", port))


def end() -> None:
    os._exit(3)


def end_once(mark: str) -> str:
    if not Path(mark).exists():
        Path(mark).touch()
        os._exit(3)
    return "drawn"


@pytest.fixture(scope="module")
def shared() -> Iterator[ExportProcess]:
    process = ExportProcess()
    yield process
    process.close()


def running(process: ExportProcess) -> Any:
    assert process._running is not None
    return process._running[0]


def test_one_other_process_does_one_after_another(shared: ExportProcess) -> None:
    (first, a), (second, b) = shared.run(None, double, 2), shared.run(None, double, 3)
    assert (a, b) == (4, 6)
    assert first == second != os.getpid()


def test_a_refusal_comes_back_whole_and_the_process_stays(shared: ExportProcess) -> None:
    before = shared.run(None, double, 1)[0]
    with pytest.raises(PreparationError) as refused:
        shared.run(None, refuse)
    assert (refused.value.code, str(refused.value), refused.value.params) == (
        "chart-cjk-font",
        "No font.",
        {"name": "Noto"},
    )
    assert "refuse" in refused.value.__notes__[0]
    with pytest.raises(RuntimeError, match="why"):
        shared.run(None, not_sendable)
    assert shared.run(None, double, 1)[0] == before


def test_a_cancelled_export_ends_at_once_and_the_next_one_is_drawn(shared: ExportProcess) -> None:
    shared.run(None, double, 1)
    process, token = running(shared), CancelToken()
    threading.Timer(0.3, token.cancel).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        shared.run(token, sleep, 60)
    assert time.monotonic() - started < 5
    assert shared._running is None
    with pytest.raises(ValueError, match="closed"):
        process.is_alive()
    assert shared.run(None, double, 4)[1] == 8


def test_an_export_is_drawn_again_once_when_its_process_was_ended(
    shared: ExportProcess, tmp_path: Path
) -> None:
    assert shared.run(None, end_once, str(tmp_path / "mark")) == "drawn"
    running(shared).kill()
    running(shared).join()
    assert shared.run(None, double, 5)[1] == 10
    with pytest.raises(PreparationError) as refused:
        shared.run(None, end)
    assert refused.value.code == "export-stopped"
    assert shared.run(None, double, 6)[1] == 12


@pytest.mark.parametrize("size", [1, 5_000_000])
@pytest.mark.parametrize("after", [0.0, 0.5])
def test_one_that_ends_while_it_starts_is_noticed(size: int, after: float) -> None:
    """On Windows its end of the pipe stays open then; a large work would never be read."""
    process = ExportProcess()
    process.warm()
    child = running(process)
    threading.Timer(after, child.kill).start()
    # Fails after a while instead of waiting for good.
    token = CancelToken()
    limit = threading.Timer(60, token.cancel)
    limit.start()
    assert process.run(token, len, b"x" * size) == size
    limit.cancel()
    assert running(process) is not child
    process.close()


def test_a_cancel_does_not_wait_for_the_start() -> None:
    process, token = ExportProcess(), CancelToken()
    threading.Timer(0.2, token.cancel).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        process.run(token, len, b"x" * 5_000_000)
    assert time.monotonic() - started < 1.5
    assert process._running is None


def test_an_error_there_tells_where_it_arose(shared: ExportProcess) -> None:
    with pytest.raises(KeyError) as failed:
        shared.run(None, draw_plan, {"kind": "none"})
    assert re.fullmatch(r"[A-Za-z]+ in [a-z_/]+\.py:\d+", origin(failed.value))
    assert "export_process" not in origin(failed.value)


def test_a_chart_is_saved_though_the_process_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(_: Any) -> None:
        raise OSError(1455, "The paging file is too small")

    monkeypatch.setattr(ExportProcess, "_start", refused)
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        bench = Workbench(client, config)
        view, _, _ = bench.chart(bench.save(column("R01", "group")), {})
        answer = client.get(f"{bench.url}/charts/{view['id']}/artifact/tiff")
        assert (answer.status_code, answer.json()["code"]) == (503, "export-stopped")


def started(process: ExportProcess) -> Any:
    deadline = time.monotonic() + 30
    while process._running is None:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return process._running[0]


def test_a_figure_is_cancelled_while_its_process_starts_and_drawn_again(tmp_path: Path) -> None:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        bench = Workbench(client, config)
        view, _, _ = bench.chart(bench.save(column("R01", "group")), {})
        exports = client.app.state.research.exports  # type: ignore[attr-defined]
        exports.close()
        body = {"panelChartIds": [view["id"]]}
        board = bench.send("POST", "/figure-boards?deferArtifacts=true", json=body)["id"]
        started(exports)
        bench.send("POST", f"/figure-boards/{board}/cancel")
        cancelled = wait_state(client, f"{bench.url}/figure-boards/{board}", "failed")
        assert cancelled["artifactRefusal"] == "job-cancelled"
        bench.send("POST", f"/figure-boards/{board}/retry")
        started(exports).kill()
        wait_state(client, f"{bench.url}/figure-boards/{board}")


def test_the_process_is_given_back_when_nothing_was_exported_for_a_while(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(exports, "IDLE", 0.5)
    process = ExportProcess()
    process.warm()
    child = running(process)
    assert child.is_alive()
    deadline = time.monotonic() + 20
    while process._running is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert process._running is None
    process.close()


def test_it_ends_with_a_service_that_was_killed(tmp_path: Path) -> None:
    script = tmp_path / "service.py"
    script.write_text(
        "import sys, time\n"
        "from test_export_process import ExportProcess, connected\n"
        "if __name__ == '__main__':\n"
        "    ExportProcess().run(None, connected, int(sys.argv[1]))\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    here = Path(__file__).resolve().parent
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(here.parent), str(here)])}
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(60)
        command = [sys.executable, str(script), str(server.getsockname()[1])]
        with subprocess.Popen(command, env=environment) as service:
            child, _ = server.accept()
            service.kill()
        with child:
            child.settimeout(30)
            # Its end closes the connection, on some systems with an error.
            with suppress(ConnectionResetError):
                assert child.recv(1) == b""


def test_a_chart_and_a_figure_have_the_files_drawn_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app from outside: the process begins with a saved chart and ends with the service."""
    # SVG and PDF carry the time they were drawn at.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1796601600")
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        bench = Workbench(client, config)
        view, plan, _ = bench.chart(bench.save(column("R01", "group")), {})
        work = client.app.state.research  # type: ignore[attr-defined]
        assert running(work.exports).is_alive()
        tiff = client.get(f"{bench.url}/charts/{view['id']}/artifact/tiff?dpi=300").content
        assert tiff == draw_plan(plan, formats=("tiff",), tiff_dpi=300)["tiff"]

        board = bench.send(
            "POST", "/figure-boards?deferArtifacts=true", json={"panelChartIds": [view["id"]]}
        )
        at = f"/figure-boards/{board['id']}"
        deadline = time.monotonic() + 60
        while (board := bench.send("GET", at))["artifactState"] != "ready":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        sources = board_sources(work.store, bench.url.split("/")[4], board)
        here, _, _ = draw_files(*sources)
        for kind in ("png", "svg", "pdf"):
            there = client.get(f"{bench.url}{at}/artifact/{kind}").content
            # The names of clip paths and marks in an SVG are drawn by lot each time.
            assert NAMES.sub(b"", there) == NAMES.sub(b"", here[kind])
        panels, spec, layers = sources
        tiff = client.get(f"{bench.url}{at}/artifact/tiff?dpi=300").content
        assert tiff == render_board(panels, spec, layers=layers, tiff_dpi=300)[0]["tiff"]
    assert work.exports._running is None
