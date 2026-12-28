"""What deletions leave empty in the database goes back to the disk, in small steps."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import settings, unlock

from labviz_api.local_schema import KEPT_PAGES, STEP_PAGES, give_back_space, prepare_local_database
from labviz_api.main import create_app


def leave_empty_pages(database: Path, megabytes: int) -> None:
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE filling (content BLOB)")
        connection.executemany(
            "INSERT INTO filling VALUES (?)",
            [(os.urandom(100_000),)] * (megabytes * 10),
        )
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("DROP TABLE filling")


def test_the_file_shrinks_step_by_step_while_another_connection_reads(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    small = database.stat().st_size
    leave_empty_pages(database, 20)
    assert database.stat().st_size > 20_000_000

    with closing(sqlite3.connect(database)) as reader:
        reader.execute("SELECT count(*) FROM projects").fetchone()
        steps = 1
        while give_back_space(database):
            steps += 1
    assert steps >= 20_000_000 // (STEP_PAGES * 4096)
    assert database.stat().st_size <= small + KEPT_PAGES * 4096
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_a_file_that_cannot_give_back_yet_is_left_alone(tmp_path: Path) -> None:
    database = tmp_path / "old.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA auto_vacuum = NONE")
    leave_empty_pages(database, 3)
    size = database.stat().st_size
    assert give_back_space(database) is False
    assert database.stat().st_size == size


def test_the_running_program_gives_back_what_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "test.db"
    prepare_local_database(database)
    leave_empty_pages(database, 10)
    sleep = asyncio.sleep

    async def soon(seconds: float, *rest: Any) -> None:
        await sleep(min(seconds, 0.02), *rest)

    monkeypatch.setattr(asyncio, "sleep", soon)
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        until = time.monotonic() + 20
        while database.stat().st_size > 5_000_000 and time.monotonic() < until:
            assert client.get("/api/v1/projects").status_code == 200
            time.sleep(0.05)
    assert database.stat().st_size < 5_000_000
