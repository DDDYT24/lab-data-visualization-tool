"""Saved templates, the previews of applying one, and what applying it writes."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .refusals import PreparationError
from .research_chart_store import insert_chart
from .research_figure_store import insert_artifacts, insert_board, insert_source
from .research_store import ResearchStore

if TYPE_CHECKING:
    from .parquet import ParquetArtifact


@dataclass(frozen=True)
class NewRevision:
    """Data a template was filled with; ``dataset`` is ``encode_raw(raw)``."""

    id: str
    parent_id: str | None
    raw: dict[str, Any]
    dataset: ParquetArtifact
    plan: dict[str, Any]
    packed: bytes


@dataclass(frozen=True)
class NewChart:
    id: str
    revision_id: str
    result: dict[str, Any]
    packed: bytes
    artifacts: dict[str, bytes]
    plan: bytes


@dataclass(frozen=True)
class NewBoard:
    id: str
    spec_json: str
    artifacts: dict[str, bytes]
    scene_json: str


def insert_template(
    store: ResearchStore, project_id: str, identifier: str, spec: str, created_at: str
) -> None:
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO research_templates (id,project_id,spec_json,created_at) VALUES (?,?,?,?)",
            (identifier, project_id, spec, created_at),
        )


def template_rows(store: ResearchStore, project_id: str) -> list[sqlite3.Row]:
    with store.connect() as connection:
        return connection.execute(
            "SELECT * FROM research_templates WHERE project_id=? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()


def template_text(store: ResearchStore, project_id: str, template_id: str) -> str:
    with store.connect() as connection:
        row = connection.execute(
            "SELECT spec_json FROM research_templates WHERE project_id=? AND id=?",
            (project_id, template_id),
        ).fetchone()
    if row is None:
        raise PreparationError(
            "template-not-found", "This template is not available in the project."
        )
    return str(row["spec_json"])


def stage_workflow(
    store: ResearchStore,
    project_id: str,
    token: str,
    expected: str | None,
    payload: dict[str, Any],
) -> None:
    """Keep the preview of a filled template until it is applied or replaced by the next."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        store.check_head(connection, project_id, expected)
        connection.execute(
            "INSERT INTO research_workflow_drafts "
            "(project_id,token,expected_revision,payload_json,created_at) "
            "VALUES (?,?,?,?,?) ON CONFLICT(project_id) DO UPDATE SET token=excluded.token,"
            "expected_revision=excluded.expected_revision,payload_json=excluded.payload_json,"
            "created_at=excluded.created_at",
            (
                project_id,
                token,
                expected,
                json.dumps(payload, allow_nan=False),
                datetime.now(UTC).isoformat(),
            ),
        )


def workflow_draft(store: ResearchStore, project_id: str, token: str) -> sqlite3.Row | None:
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM research_workflow_drafts WHERE project_id=? AND token=?",
            (project_id, token),
        ).fetchone()
    return row


def apply_workflow(
    store: ResearchStore,
    project_id: str,
    token: str,
    expected: str | None,
    created_at: str,
    *,
    revisions: list[NewRevision],
    charts: list[NewChart],
    panels: list[tuple[str, dict[str, Any], bytes]],
    board: NewBoard | None,
) -> None:
    """Save everything a filled template gives, or nothing. The last revision is the new head.

    `panels` are the identifier of each classic panel and its result, also packed.
    """
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        store.check_head(connection, project_id, expected)
        if (
            connection.execute(
                "SELECT token FROM research_workflow_drafts WHERE project_id=? AND token=?",
                (project_id, token),
            ).fetchone()
            is None
        ):
            raise PreparationError(
                "preview-expired", "Preview has already been consumed or replaced."
            )
        for revision in revisions:
            store.insert_revision(
                connection,
                revision_id=revision.id,
                project_id=project_id,
                parent_id=revision.parent_id,
                raw=revision.raw,
                dataset=revision.dataset,
                plan=revision.plan,
                packed=revision.packed,
                created_at=created_at,
            )
        for chart in charts:
            insert_chart(
                connection,
                store,
                project_id,
                chart.revision_id,
                chart.id,
                result=chart.result,
                packed=chart.packed,
                artifacts=chart.artifacts,
                plan=chart.plan,
                created_at=created_at,
            )
        for identifier, result, packed in panels:
            insert_source(
                connection,
                store,
                project_id,
                identifier,
                result=result,
                packed=packed,
                created_at=created_at,
            )
        if revisions:
            connection.execute(
                "INSERT INTO research_heads (project_id,revision_id,future_json) "
                "VALUES (?,?,'[]') ON CONFLICT(project_id) DO "
                "UPDATE SET revision_id=excluded.revision_id,future_json='[]'",
                (project_id, revisions[-1].id),
            )
            connection.execute("DELETE FROM research_drafts WHERE project_id=?", (project_id,))
        if board is not None:
            insert_board(connection, project_id, board.id, board.spec_json, created_at)
            insert_artifacts(connection, store, board.id, board.artifacts, board.scene_json)
        connection.execute("DELETE FROM research_workflow_drafts WHERE project_id=?", (project_id,))
