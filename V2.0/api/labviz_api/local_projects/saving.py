"""The list of saved projects: saving, names, deleting and bringing back."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from labviz_api.artifacts import sweep
from labviz_api.local_schema import connect

from .rows import (
    DELETED,
    LISTED,
    RESTORABLE,
    SET_ASIDE,
    iso_at,
    iso_now,
    saved_mode,
    utc_now,
)
from .store import LocalStore

LOGGER = logging.getLogger(__name__)


class LocalSaving(LocalStore):
    def rename_project(self, project_id: str, title: str) -> None:
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)
            connection.execute("UPDATE projects SET title = ? WHERE id = ?", (title, project_id))

    def list_projects(self, owner_user_id: str | None) -> list[dict[str, Any]]:
        self.cleanup_expired(collect_orphans=False)
        if owner_user_id is None:
            return []
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT projects.*,
                    (SELECT id FROM figure_snapshots
                     WHERE project_id = projects.id AND format = 'png'
                       AND thumbnail_sha256 IS NOT NULL
                     ORDER BY created_at DESC LIMIT 1) AS thumbnail_snapshot_id,
                    (SELECT MAX(created_at) FROM figure_snapshots
                     WHERE project_id = projects.id AND format = 'png'
                       AND thumbnail_sha256 IS NOT NULL) AS thumbnail_created_at,
                    (SELECT COUNT(*) FROM figure_snapshots
                     WHERE project_id = projects.id) AS figure_snapshot_count,
                    (SELECT COALESCE(SUM(byte_size), 0) FROM figure_snapshots
                     WHERE project_id = projects.id) AS figure_storage_bytes
                FROM projects
                WHERE owner_user_id = ?
                    AND storage_mode IN ('saved-cloud', 'local', 'saved-table')
                ORDER BY updated_at DESC
                """,
                (owner_user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_local_project(
        self,
        project_id: str,
        owner_user_id: str,
        *,
        ready: tuple[str, str, str | None] | None = None,
    ) -> str:
        """Durably retain a processed local import without preserving the original upload.

        ``ready`` is the job that filled the project, its last message, and a notice as `error_text`
        gives it. All is written in one transaction, so a project is never listed before it can be
        opened.
        """
        updated_at = iso_now()
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT description, current_revision_id, source_json FROM projects "
                f"WHERE id = ? AND NOT {SET_ASIDE}",
                (project_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Project does not exist.")
            revision_id = row["current_revision_id"]
            if revision_id is None:
                revision_id = uuid4().hex
                connection.execute(
                    """
                    INSERT INTO project_description_revisions (
                        id, project_id, revision_number, description, created_at
                    ) VALUES (?, ?, 1, ?, ?)
                    """,
                    (revision_id, project_id, row["description"], updated_at),
                )
            connection.execute(
                """
                UPDATE projects SET storage_mode = ?, owner_user_id = ?,
                    guest_token_digest = NULL, expires_at = NULL, updated_at = ?,
                    current_revision_id = ?
                WHERE id = ?
                """,
                (
                    saved_mode(row["source_json"], "local"),
                    owner_user_id,
                    updated_at,
                    revision_id,
                    project_id,
                ),
            )
            connection.execute(
                """
                UPDATE experiments SET owner_user_id = ?, guest_token_digest = NULL,
                    updated_at = ?
                WHERE id = (
                    SELECT r.experiment_id FROM projects p
                    JOIN experiment_runs r ON r.id = p.experiment_run_id WHERE p.id = ?
                )
                """,
                (owner_user_id, updated_at, project_id),
            )
            if ready is not None:
                connection.execute(
                    """
                    UPDATE jobs SET stage = 'ready', progress = 100, message = ?,
                        error_code = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (ready[1], ready[2], updated_at, ready[0]),
                )
        return updated_at

    def save_project(self, project_id: str, owner_user_id: str) -> str:
        updated_at = iso_now()
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            project = connection.execute(
                "SELECT description, current_revision_id, source_json FROM projects "
                "WHERE id = ? AND (owner_user_id IS NULL OR owner_user_id = ?) "
                f"AND NOT {SET_ASIDE}",
                (project_id, owner_user_id),
            ).fetchone()
            revision_id: str | None
            if project is not None and project["current_revision_id"] is None:
                revision_id = uuid4().hex
                connection.execute(
                    """
                    INSERT INTO project_description_revisions (
                        id, project_id, revision_number, description, created_at
                    ) VALUES (?, ?, 1, ?, ?)
                    """,
                    (revision_id, project_id, project["description"], updated_at),
                )
            else:
                revision_id = project["current_revision_id"] if project is not None else None
            connection.execute(
                "UPDATE projects SET storage_mode = ?, owner_user_id = ?, "
                "guest_token_digest = NULL, expires_at = NULL, updated_at = ?, "
                "current_revision_id = COALESCE(current_revision_id, ?) "
                "WHERE id = ? AND (owner_user_id IS NULL OR owner_user_id = ?) "
                f"AND NOT {SET_ASIDE}",
                (
                    # A project of somebody else, or deleted, is neither selected nor updated.
                    saved_mode(project["source_json"], "saved-cloud") if project else "",
                    owner_user_id,
                    updated_at,
                    revision_id,
                    project_id,
                    owner_user_id,
                ),
            )
            connection.execute(
                """
                UPDATE experiments
                SET owner_user_id = ?, guest_token_digest = NULL, updated_at = ?
                WHERE id = (
                    SELECT r.experiment_id
                    FROM projects p
                    JOIN experiment_runs r ON r.id = p.experiment_run_id
                    WHERE p.id = ?
                )
                  AND (owner_user_id IS NULL OR owner_user_id = ?)
                """,
                (owner_user_id, updated_at, project_id, owner_user_id),
            )
        return updated_at

    def set_aside(self, project_id: str) -> bool:
        """Delete a saved project so that it can be restored for a while; whether it was one."""
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                "UPDATE projects SET storage_mode = ? || storage_mode, expires_at = ? "
                f"WHERE id = ? AND {LISTED}",
                (DELETED, iso_at(utc_now() + RESTORABLE), project_id),
            )
        return cursor.rowcount == 1

    def deleted_projects(self, owner_user_id: str) -> list[dict[str, Any]]:
        """The projects that can be restored, the last one deleted first."""
        self.cleanup_expired(collect_orphans=False)
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT * FROM projects WHERE owner_user_id = ? AND storage_mode LIKE ? "
                "ORDER BY expires_at DESC, id",
                (owner_user_id, f"{DELETED}%"),
            ).fetchall()
        return [dict(row) | {"storage_mode": row["storage_mode"][len(DELETED) :]} for row in rows]

    def restore_project(self, project_id: str, owner_user_id: str) -> str | None:
        """Take a deleted project back as it was, to the front of the list."""
        self.cleanup_expired(collect_orphans=False)
        now = iso_now()
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                "UPDATE projects SET storage_mode = substr(storage_mode, ?), expires_at = NULL, "
                "updated_at = ? WHERE id = ? AND owner_user_id = ? AND storage_mode LIKE ?",
                (len(DELETED) + 1, now, project_id, owner_user_id, f"{DELETED}%"),
            )
        return now if cursor.rowcount == 1 else None

    def discard(self, project_id: str) -> bool:
        """Remove a project for good that was never listed; one that can be restored stays."""
        return self.delete_project(project_id, f"NOT ({LISTED} OR {SET_ASIDE})")

    def purge(self, project_id: str, owner_user_id: str) -> bool:
        """Remove a deleted project before its time, unless it was restored meanwhile."""
        return self.delete_project(project_id, f"{SET_ASIDE} AND owner_user_id = ?", owner_user_id)

    def delete_project(self, project_id: str, only: str = "1", *values: str) -> bool:
        """Remove a project for good, if it is one of ``only`` in the moment it goes."""
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            run = connection.execute(
                "SELECT experiment_run_id FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            cursor = connection.execute(
                f"DELETE FROM projects WHERE id = ? AND {only}", (project_id, *values)
            )
            if cursor.rowcount and run is not None and run["experiment_run_id"] is not None:
                run_id = run["experiment_run_id"]
                remaining = connection.execute(
                    "SELECT 1 FROM projects WHERE experiment_run_id = ? LIMIT 1", (run_id,)
                ).fetchone()
                if remaining is None:
                    experiment = connection.execute(
                        "SELECT experiment_id FROM experiment_runs WHERE id = ?", (run_id,)
                    ).fetchone()
                    connection.execute("DELETE FROM experiment_runs WHERE id = ?", (run_id,))
                    if experiment is not None:
                        connection.execute(
                            """
                            DELETE FROM experiments
                            WHERE id = ?
                              AND NOT EXISTS (
                                  SELECT 1 FROM experiment_runs WHERE experiment_id = ?
                              )
                            """,
                            (experiment["experiment_id"], experiment["experiment_id"]),
                        )
        deleted = cursor.rowcount == 1
        if deleted:
            try:
                sweep(self.database_path, self.artifacts)
            except Exception:
                LOGGER.exception("Project %s deleted; artifact cleanup deferred", project_id)
        return deleted
