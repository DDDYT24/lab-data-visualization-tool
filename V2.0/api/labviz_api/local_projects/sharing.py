"""Read-only links to a project."""

from __future__ import annotations

from typing import Any

from labviz_api.local_schema import connect

from .rows import (
    DELETED,
    SET_ASIDE,
    iso_now,
)
from .store import LocalStore


class LocalSharing(LocalStore):
    def create_share(
        self,
        *,
        token: str,
        project_id: str,
        owner_user_id: str,
        downloads_enabled: bool,
    ) -> str | None:
        """When the link was made; None for a project that is gone or deleted."""
        created_at = iso_now()
        with connect(self.database_path) as connection:
            connection.execute(
                "UPDATE projects SET storage_mode = 'saved-cloud', owner_user_id = ?, "
                "guest_token_digest = NULL, expires_at = NULL, updated_at = ? "
                f"WHERE id = ? AND NOT {SET_ASIDE}",
                (owner_user_id, created_at, project_id),
            )
            made = connection.execute(
                "INSERT INTO shares "
                "(token, project_id, downloads_enabled, created_at, description_snapshot) "
                "SELECT ?, id, ?, ?, description FROM projects "
                f"WHERE id = ? AND NOT {SET_ASIDE}",
                (token, int(downloads_enabled), created_at, project_id),
            )
        return created_at if made.rowcount else None

    def get_share(self, token: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT s.* FROM shares s JOIN projects p ON p.id = s.project_id "
                "WHERE s.token = ? AND s.disabled = 0 AND p.storage_mode NOT LIKE ?",
                (token, f"{DELETED}%"),
            ).fetchone()
        return dict(row) if row else None

    def list_shares(self, project_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT * FROM shares
                WHERE project_id = ? AND disabled = 0
                ORDER BY created_at DESC
                """,
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_share(self, token: str, project_id: str, downloads_enabled: bool) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE shares SET downloads_enabled = ?
                WHERE token = ? AND project_id = ? AND disabled = 0
                """,
                (int(downloads_enabled), token, project_id),
            )
        return cursor.rowcount == 1

    def revoke_share(self, token: str, project_id: str) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE shares SET disabled = 1
                WHERE token = ? AND project_id = ? AND disabled = 0
                """,
                (token, project_id),
            )
        return cursor.rowcount == 1
