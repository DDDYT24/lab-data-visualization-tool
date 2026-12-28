"""Local profiles for tests that need a store without an application around it."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config

from labviz_api.artifacts import MEDIA_TYPES, local_artifact_store, pack, remember
from labviz_api.local_schema import (
    BASELINE_REVISION,
    MIGRATIONS_PATH,
    connect,
    prepare_local_database,
    sqlite_url,
)
from labviz_api.repository import ProjectRepository
from labviz_api.research_store import ResearchStore


def upgrade_to(database: Path, revision: str = BASELINE_REVISION) -> None:
    """The profile as a version that ended at this revision left it."""
    database.parent.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_PATH))
    config.attributes["database_url"] = sqlite_url(database)
    command.upgrade(config, revision)


def new_repository(database: Path, ttl_seconds: int = 7_200) -> ProjectRepository:
    prepare_local_database(database)
    return ProjectRepository(database, ttl_seconds)


def new_research_store(database: Path) -> ResearchStore:
    prepare_local_database(database)
    return ResearchStore(database)


def packed_text(database: Path, table: str, identifier: str) -> str:
    """The packed text that a row names: a snapshot, the result of a chart or a panel."""
    key = "revision_id" if table == "research_prepared" else "id"
    with connect(database) as connection:
        (digest,) = connection.execute(
            f"SELECT packed_sha256 FROM {table} WHERE {key}=?", (identifier,)
        ).fetchone()
    return local_artifact_store(database).read_text(digest)


def keep_text(database: Path, text: str) -> str:
    """Store another text, as another version would, and return the digest for its row."""
    with connect(database) as connection:
        return remember(
            connection,
            local_artifact_store(database),
            pack(text),
            media_type=MEDIA_TYPES["packed"],
        )


def form(database: Path) -> dict[tuple[str, str], str]:
    """Every statement that made the profile, whatever its spacing."""
    with connect(database) as connection:
        return {
            (kind, name): " ".join((sql or "").split())
            for kind, name, sql in connection.execute("SELECT type, name, sql FROM sqlite_master")
        }


def states_of_a_killed_upgrade(database: Path) -> list[tuple[str, dict[str, bytes]]]:
    """Upgrade the profile; return its files as a kill before each statement leaves them.

    A state that repeats the one before it (nothing was committed in between) is left out.
    """
    states: list[tuple[str, dict[str, bytes]]] = []
    real = sqlite3.connect

    def note(statement: str) -> None:
        # The index of the write-ahead log is locked, and rebuilt by whoever opens the profile.
        files = {
            path.name: path.read_bytes()
            for path in database.parent.glob(f"{database.name}*")
            if not path.name.endswith("-shm")
        }
        if not states or states[-1][1] != files:
            states.append((" ".join(statement.split())[:90], files))

    def traced(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection: sqlite3.Connection = real(*args, **kwargs)
        connection.set_trace_callback(note)
        return connection

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", traced)
        patch.setattr(sqlite3.dbapi2, "connect", traced)
        prepare_local_database(database)
    return states
