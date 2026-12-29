"""What every part of the local project store shares: the database, its files and expiry."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from typing import Any

from labviz_api.artifacts import ArtifactStore, local_artifact_store, sweep
from labviz_api.local_schema import connect

from .rows import (
    DELETED,
    expires_in,
    iso_at,
    iso_now,
    utc_now,
)


class LocalStore:
    def __init__(self, database_path: Path, project_ttl_seconds: int) -> None:
        self.database_path = database_path
        self.project_ttl_seconds = project_ttl_seconds
        # Jobs whose failure a full disk kept out of the database, by the identifier of the job.
        self.unrecorded: dict[str, dict[str, Any]] = {}

    @cached_property
    def artifacts(self) -> ArtifactStore:
        return local_artifact_store(self.database_path)

    def ping(self) -> bool:
        try:
            with connect(self.database_path) as connection:
                return bool(connection.execute("SELECT 1").fetchone()[0] == 1)
        except sqlite3.Error:
            return False

    def cleanup_expired(self, *, collect_orphans: bool = True) -> None:
        now = iso_now()
        with connect(self.database_path) as connection:
            expired_exports = connection.execute(
                "DELETE FROM exports WHERE expires_at IS NOT NULL AND expires_at < ?", (now,)
            ).rowcount
            expired_projects = connection.execute(
                """
                DELETE FROM projects
                WHERE (storage_mode = 'temporary-cloud' OR storage_mode LIKE ?)
                  AND expires_at IS NOT NULL
                  AND expires_at < ?
                """,
                (f"{DELETED}%", now),
            ).rowcount
            connection.execute(
                """
                DELETE FROM experiment_runs
                WHERE NOT EXISTS (
                    SELECT 1 FROM projects WHERE projects.experiment_run_id = experiment_runs.id
                )
                """
            )
            connection.execute(
                """
                DELETE FROM experiments
                WHERE NOT EXISTS (
                    SELECT 1 FROM experiment_runs
                    WHERE experiment_runs.experiment_id = experiments.id
                )
                """
            )
            connection.execute("DELETE FROM auth_challenges WHERE expires_at < ?", (now,))
            connection.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
            connection.execute("DELETE FROM upload_idempotency WHERE expires_at <= ?", (now,))
            request_cutoff = iso_at(utc_now() - timedelta(hours=1))
            connection.execute(
                "DELETE FROM auth_requests WHERE requested_at < ?", (request_cutoff,)
            )
            connection.execute("DELETE FROM auth_rate_limit_buckets WHERE expires_at <= ?", (now,))
        # Access checks still enforce expiry. An ordinary lookup with no expired
        # artifacts does not need a global scan of every saved figure's references.
        if collect_orphans or expired_exports or expired_projects:
            sweep(self.database_path, self.artifacts)

    def _prolong(self, connection: sqlite3.Connection, project_id: str) -> None:
        """Keep a temporary project that is in use. Reading is no change, so its time stays."""
        connection.execute(
            "UPDATE projects SET expires_at = ? WHERE id = ? AND storage_mode = 'temporary-cloud'",
            (expires_in(self.project_ttl_seconds), project_id),
        )

    def mark_changed(self, project_id: str) -> None:
        """Move the project to the front of the list: something was saved in it."""
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)

    def _touch(self, connection: sqlite3.Connection, project_id: str) -> None:
        connection.execute(
            """
            UPDATE projects
            SET updated_at = ?,
                expires_at = CASE
                    WHEN storage_mode = 'temporary-cloud' THEN ?
                    ELSE expires_at
                END
            WHERE id = ?
            """,
            (iso_now(), expires_in(self.project_ttl_seconds), project_id),
        )

    def get_project(self, project_id: str, *, touch: bool = True) -> dict[str, Any] | None:
        """The project's row, unless it was deleted. With ``touch`` a temporary project lives on
        for its full time."""
        self.cleanup_expired(collect_orphans=False)
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if row and touch and row["storage_mode"] == "temporary-cloud":
                self._prolong(connection, project_id)
                row = connection.execute(
                    "SELECT * FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
        return dict(row) if row and not row["storage_mode"].startswith(DELETED) else None
