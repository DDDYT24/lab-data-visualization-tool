"""Files made of the quick chart, and the figures kept from them."""

from __future__ import annotations

import json
from typing import Any

from labviz_api.artifacts import MEDIA_TYPES, remember
from labviz_api.local_schema import connect

from .rows import (
    iso_now,
)
from .store import LocalStore


class LocalExports(LocalStore):
    def save_export(
        self,
        *,
        export_id: str,
        project_id: str,
        format_name: str,
        payload: bytes,
        expires_at: str,
        message: str,
        experiment: dict[str, Any] | None = None,
        figure_snapshot: dict[str, Any] | None = None,
    ) -> None:
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)
            digest = remember(
                connection, self.artifacts, payload, media_type=MEDIA_TYPES[format_name]
            )
            connection.execute(
                """
                INSERT INTO exports (
                    id, project_id, format, status, payload_sha256, expires_at, message,
                    created_at, experiment_json
                ) VALUES (?, ?, ?, 'ready', ?, ?, ?, ?, ?)
                """,
                (
                    export_id,
                    project_id,
                    format_name,
                    digest,
                    expires_at,
                    message,
                    iso_now(),
                    json.dumps(experiment, ensure_ascii=False) if experiment else None,
                ),
            )
            if figure_snapshot is not None:
                thumbnail = figure_snapshot.get("thumbnail_png")
                connection.execute(
                    """
                    INSERT INTO figure_snapshots (
                        id, project_id, title, format, chart_json, thumbnail_sha256,
                        sha256, byte_size, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        figure_snapshot["id"],
                        project_id,
                        figure_snapshot["title"],
                        format_name,
                        figure_snapshot["chart_json"],
                        (
                            remember(connection, self.artifacts, thumbnail, media_type="image/png")
                            if thumbnail
                            else None
                        ),
                        # The snapshot shares the export's bytes; its digest is the reference.
                        digest,
                        len(payload),
                        iso_now(),
                    ),
                )

    def list_figure_snapshots(self, project_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT id, project_id, title, format, sha256, byte_size, created_at,
                    thumbnail_sha256 IS NOT NULL AS has_thumbnail
                FROM figure_snapshots
                WHERE project_id = ?
                ORDER BY created_at DESC, id DESC
                """,
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_figure_snapshot(self, project_id: str, snapshot_id: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM figure_snapshots WHERE project_id = ? AND id = ?",
                (project_id, snapshot_id),
            ).fetchone()
        if row is None:
            return None
        snapshot = dict(row)
        snapshot["payload"] = self.artifacts.read(snapshot["sha256"])
        thumbnail = snapshot.pop("thumbnail_sha256")
        snapshot["thumbnail_png"] = self.artifacts.read(thumbnail) if thumbnail else None
        return snapshot

    def delete_figure_snapshot(self, project_id: str, snapshot_id: str) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                "DELETE FROM figure_snapshots WHERE project_id = ? AND id = ?",
                (project_id, snapshot_id),
            )
            if cursor.rowcount:
                self._touch(connection, project_id)
        return cursor.rowcount == 1

    def get_export(self, export_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with connect(self.database_path) as connection:
            row = connection.execute("SELECT * FROM exports WHERE id = ?", (export_id,)).fetchone()
        if row is None:
            return None
        export = dict(row)
        digest = export.pop("payload_sha256")
        export["payload"] = self.artifacts.read(digest) if digest else None
        return export

    def latest_exports(self, project_id: str) -> dict[str, str]:
        self.cleanup_expired()
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT id, format FROM exports
                WHERE project_id = ? AND status = 'ready'
                ORDER BY created_at DESC
                """,
                (project_id,),
            ).fetchall()
        latest: dict[str, str] = {}
        for row in rows:
            latest.setdefault(row["format"], row["id"])
        return latest
