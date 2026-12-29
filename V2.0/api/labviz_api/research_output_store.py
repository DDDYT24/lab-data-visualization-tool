"""Frozen outputs and reproduction bundles, and the preview an output is frozen from."""

from __future__ import annotations

import sqlite3

from .artifacts import MEDIA_TYPES, remember
from .refusals import PreparationError
from .research_store import ResearchStore


def require_board(connection: sqlite3.Connection, project_id: str, board_id: str) -> None:
    """Its files are read long before the output is kept: the project can be deleted for good
    meanwhile."""
    if (
        connection.execute(
            "SELECT 1 FROM research_figure_boards WHERE project_id=? AND id=?",
            (project_id, board_id),
        ).fetchone()
        is None
    ):
        raise PreparationError("figure-not-found", "This generated revision is unavailable.")


def stage_output(
    store: ResearchStore, project_id: str, token: str, board_id: str, created_at: str
) -> None:
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        require_board(connection, project_id, board_id)
        connection.execute(
            "INSERT INTO research_output_drafts (project_id,token,board_id,created_at) "
            "VALUES (?,?,?,?) ON CONFLICT(project_id) DO UPDATE SET token=excluded.token,"
            "board_id=excluded.board_id,created_at=excluded.created_at",
            (project_id, token, board_id, created_at),
        )


def output_draft(store: ResearchStore, project_id: str, token: str) -> sqlite3.Row | None:
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM research_output_drafts WHERE project_id=? AND token=?",
            (project_id, token),
        ).fetchone()
    return row


def insert_output(
    store: ResearchStore,
    project_id: str,
    board_id: str,
    identifier: str,
    payload: bytes,
    created_at: str,
    *,
    manifest: str,
    notes: str = "{}",
    token: str | None = None,
) -> None:
    """Save an output; one frozen from a preview uses that preview up."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        require_board(connection, project_id, board_id)
        if (
            token is not None
            and connection.execute(
                "SELECT 1 FROM research_output_drafts WHERE project_id=? AND token=?",
                (project_id, token),
            ).fetchone()
            is None
        ):
            raise PreparationError(
                "preview-expired", "This output preview was already consumed or replaced."
            )
        connection.execute(
            "INSERT INTO research_outputs "
            "(id,project_id,board_id,manifest_json,notes_json,sha256,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                identifier,
                project_id,
                board_id,
                manifest,
                notes,
                remember(connection, store.artifacts, payload, media_type=MEDIA_TYPES["zip"]),
                created_at,
            ),
        )
        if token is not None:
            connection.execute(
                "DELETE FROM research_output_drafts WHERE project_id=?", (project_id,)
            )


def output_rows(store: ResearchStore, project_id: str) -> list[sqlite3.Row]:
    with store.connect() as connection:
        return connection.execute(
            "SELECT id,board_id,sha256,created_at,"
            "json_extract(manifest_json,'$.kind') AS kind FROM research_outputs "
            "WHERE project_id=? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()


def output_row(store: ResearchStore, project_id: str, output_id: str) -> sqlite3.Row:
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT id,sha256,json_extract(manifest_json,'$.kind') AS kind "
            "FROM research_outputs WHERE project_id=? AND id=?",
            (project_id, output_id),
        ).fetchone()
    if row is None:
        raise PreparationError("output-not-found", "This output is not available in the project.")
    return row
