"""Saved figures, their exports, the queue that draws them and the panels captured for them."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from . import __version__
from .artifacts import MEDIA_TYPES, remember
from .cancellation import Cancelled
from .refusals import PreparationError
from .research_chart_store import packed_result, read_stored_plan
from .research_panel_headers import remember_header, source_header
from .research_store import ResearchStore

ARTIFACT_KINDS = ("svg", "png", "pdf")


def job_error_text(code: str, message: str, params: dict[str, str | int] | None = None) -> str:
    """Encode a structured failure for the job's error column."""
    return json.dumps({"refusal": code, "message": message, "params": params or {}})


def refusal_text(error: PreparationError) -> str:
    return job_error_text(error.code, str(error), error.params)


def refusal(error: str | None) -> dict[str, Any] | None:
    """Decode a structured failure stored in the job's error column."""
    if not error or not error.startswith('{"refusal"'):
        return None
    # A refusal that 2.4 stored has no params.
    return {"params": {}, **json.loads(error)}


JOB_CANCELLED = "job-cancelled"
CANCELLED_ERROR = job_error_text(JOB_CANCELLED, "Figure generation cancelled.")
#: Failures told by a code that do not lie in the figure, so the same one can be drawn again.
REPEATABLE = frozenset({JOB_CANCELLED, "later-version", "storage-full"})


# Panels: a saved chart, or a chart captured from elsewhere


def panel_record(store: ResearchStore, project_id: str, identifier: str) -> tuple[str | None, str]:
    """The revision and the stored result of a chart; a captured panel has no revision here."""
    with store.connect() as connection:
        row = connection.execute(
            "SELECT revision_id,packed_sha256 FROM research_charts WHERE project_id=? AND id=? "
            "UNION ALL "
            "SELECT NULL,packed_sha256 FROM research_figure_sources WHERE project_id=? AND id=?",
            (project_id, identifier, project_id, identifier),
        ).fetchone()
    if row is None:
        raise panel_unavailable()
    return row["revision_id"], store.text(row["packed_sha256"], panel_unavailable())


def panel_unavailable() -> PreparationError:
    return PreparationError(
        "figure-chart-unavailable", "Choose saved panels belonging to this project."
    )


def require_panels(
    connection: sqlite3.Connection, project_id: str, identifiers: Iterable[str]
) -> None:
    """Refuse a figure whose project or charts were deleted while it was drawn or checked."""
    for identifier in identifiers:
        exists = connection.execute(
            "SELECT 1 FROM research_charts WHERE id=? AND project_id=? "
            "UNION ALL SELECT 1 FROM research_figure_sources "
            "WHERE id=? AND project_id=?",
            (identifier, project_id, identifier, project_id),
        ).fetchone()
        if exists is None:
            raise panel_unavailable()


def panel_headers(
    store: ResearchStore, project_id: str, identifiers: Iterable[str]
) -> dict[str, str]:
    """The stored header of every panel that has one; the first versions wrote none."""
    found = {}
    with store.connect() as connection:
        for identifier in identifiers:
            row = connection.execute(
                "SELECT header_json FROM research_panel_headers WHERE id=? AND project_id=?",
                (identifier, project_id),
            ).fetchone()
            if row:
                found[identifier] = row["header_json"]
    return found


def insert_source(
    connection: sqlite3.Connection,
    store: ResearchStore,
    project_id: str,
    identifier: str,
    *,
    result: dict[str, Any],
    packed: bytes,
    created_at: str,
) -> None:
    """Store a captured panel; ``packed`` is its result as ``packed_result`` gives it."""
    connection.execute(
        "INSERT INTO research_figure_sources (id,project_id,packed_sha256,result_sha256,"
        "revision_id,kind,title,created_at) VALUES (?,?,?,?,?,?,?,?)",
        (
            identifier,
            project_id,
            remember(connection, store.artifacts, packed, media_type=MEDIA_TYPES["packed"]),
            *(result[key] for key in ("resultSha256", "revisionId", "kind", "title")),
            created_at,
        ),
    )


def save_source(store: ResearchStore, project_id: str, result: dict[str, Any]) -> str:
    identifier = uuid4().hex
    # Each builder already checks finite JSON through its full digest.
    packed = packed_result(result)
    with store.connect() as connection:
        insert_source(
            connection,
            store,
            project_id,
            identifier,
            result=result,
            packed=packed,
            created_at=datetime.now(UTC).isoformat(),
        )
        remember_header(connection, project_id, identifier, source_header(result))
    return identifier


def source_with_result(store: ResearchStore, project_id: str, result_sha256: str) -> str | None:
    """The captured panel of the project that already holds this result."""
    with store.connect() as connection:
        same = connection.execute(
            "SELECT id FROM research_figure_sources WHERE project_id=? AND result_sha256=?",
            (project_id, result_sha256),
        ).fetchone()
    return same["id"] if same else None


def source_rows(store: ResearchStore, project_id: str) -> list[sqlite3.Row]:
    """What a list says of every captured panel, newest first."""
    with store.connect() as connection:
        return connection.execute(
            "SELECT id,created_at,revision_id,kind,title FROM research_figure_sources "
            "WHERE project_id=? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()


# Saved figures


def insert_board(
    connection: sqlite3.Connection, project_id: str, identifier: str, spec: str, created_at: str
) -> None:
    connection.execute(
        "INSERT INTO research_figure_boards (id,project_id,spec_json,created_at) VALUES (?,?,?,?)",
        (identifier, project_id, spec, created_at),
    )


def insert_artifacts(
    connection: sqlite3.Connection,
    store: ResearchStore,
    board_id: str,
    artifacts: dict[str, bytes],
    scene_json: str,
) -> None:
    """Store a board's exports and panel plans; ``plan:A`` keys carry the plans."""
    digests = [
        remember(connection, store.artifacts, artifacts[kind], media_type=MEDIA_TYPES[kind])
        for kind in ARTIFACT_KINDS
    ]
    connection.execute(
        "INSERT INTO research_figure_artifacts "
        "(board_id,svg_sha256,png_sha256,pdf_sha256,scene_json) VALUES (?,?,?,?,?)",
        (board_id, *digests, scene_json),
    )
    for key, payload in artifacts.items():
        if key.startswith("plan:"):
            connection.execute(
                "INSERT INTO research_figure_panel_plans (board_id,panel,plan_sha256) "
                "VALUES (?,?,?)",
                (
                    board_id,
                    key.removeprefix("plan:"),
                    remember(connection, store.artifacts, payload, media_type=MEDIA_TYPES["json"]),
                ),
            )


def save_drawn_board(
    store: ResearchStore,
    project_id: str,
    identifier: str,
    spec: str,
    created_at: str,
    *,
    panels: Iterable[str],
    artifacts: dict[str, bytes],
    scene_json: str,
) -> None:
    """Save a figure with its exports, unless a chart of it was deleted while it was drawn."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        require_panels(connection, project_id, panels)
        insert_board(connection, project_id, identifier, spec, created_at)
        insert_artifacts(connection, store, identifier, artifacts, scene_json)


def board_row(store: ResearchStore, project_id: str, identifier: str) -> sqlite3.Row | None:
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM research_figure_boards WHERE project_id=? AND id=?",
            (project_id, identifier),
        ).fetchone()
    return row


def board_rows(store: ResearchStore, project_id: str) -> list[sqlite3.Row]:
    with store.connect() as connection:
        return connection.execute(
            "SELECT id,spec_json,created_at FROM research_figure_boards "
            "WHERE project_id=? ORDER BY created_at DESC,id DESC",
            (project_id,),
        ).fetchall()


def drawn_panels(store: ResearchStore, board_id: str) -> sqlite3.Row | None:
    """The `panels` a drawn figure states, null before they were kept; None if it is not drawn."""
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT json_extract(scene_json, '$.panelMetadata') AS panels "
            "FROM research_figure_artifacts WHERE board_id=?",
            (board_id,),
        ).fetchone()
    return row


def is_drawn(store: ResearchStore, project_id: str, board_id: str) -> bool:
    with store.connect() as connection:
        exists = connection.execute(
            "SELECT 1 FROM research_figure_artifacts a JOIN research_figure_boards b "
            "ON b.id=a.board_id WHERE b.project_id=? AND b.id=?",
            (project_id, board_id),
        ).fetchone()
    return exists is not None


def tiff_is_redrawn(store: ResearchStore, board_id: str) -> bool:
    """Whether another version saved the figure: its TIFF is drawn by this one and can differ.

    Versions before 2.7 did not write theirs down.
    """
    with store.connect() as connection:
        row = connection.execute(
            "SELECT json_extract(scene_json, '$.labvizVersion') AS version "
            "FROM research_figure_artifacts WHERE board_id=?",
            (board_id,),
        ).fetchone()
    return row is not None and row["version"] != __version__


def newest_drawings(store: ResearchStore) -> dict[str, dict[str, str]]:
    """The last chart or drawn figure of every project: its `view`, `id` and `created_at`.

    A chart brought from another project is shown by the figure that holds it.
    """
    with store.connect() as connection:
        # With one max(), SQLite takes the other columns from the row that holds it.
        rows = connection.execute(
            "SELECT project_id, view, id, max(created_at) AS created_at FROM ("
            "SELECT c.project_id, 'analysis' AS view, c.id, c.created_at "
            "FROM projects p JOIN research_charts c ON c.id=("
            "SELECT o.id FROM research_charts o LEFT JOIN research_panel_headers h ON h.id=o.id "
            "WHERE o.project_id=p.id AND json_type(h.header_json,'$.origin') IS NULL "
            "ORDER BY o.created_at DESC, o.id DESC LIMIT 1) "
            "UNION ALL "
            "SELECT b.project_id, 'figures', b.id, b.created_at FROM research_figure_boards b "
            "JOIN research_figure_artifacts a ON a.board_id=b.id"
            ") GROUP BY project_id"
        ).fetchall()
    return {row["project_id"]: dict(row) for row in rows}


def drawings_by_kind(store: ResearchStore) -> dict[str, dict[str | None, int]]:
    """How many charts of each kind every project holds, and under "figure" its drawn figures.

    The kind is None for a chart whose header was never written. Charts brought from another
    project count there.
    """
    counts: dict[str, dict[str | None, int]] = defaultdict(lambda: defaultdict(int))
    with store.connect() as connection:
        # Both in one call: a header holds the first page of its chart and is read only once.
        for project, found in connection.execute(
            "SELECT c.project_id, json_extract(h.header_json,'$.kind','$.origin') "
            "FROM research_charts c LEFT JOIN research_panel_headers h ON h.id=c.id"
        ):
            kind, origin = json.loads(found) if found else (None, None)
            if origin is None:
                counts[project][kind] += 1
        for project, drawn in connection.execute(
            "SELECT b.project_id, count(*) FROM research_figure_boards b "
            "JOIN research_figure_artifacts a ON a.board_id=b.id GROUP BY b.project_id"
        ):
            counts[project]["figure"] = drawn
    return counts


def artifact_row(
    store: ResearchStore,
    project_id: str,
    identifier: str,
    field: Literal["svg", "png", "pdf", "scene_json"] | None = None,
) -> dict[str, Any]:
    # Inspecting one row must not load every multi-megabyte export into memory.
    if field is not None and field not in {"svg", "png", "pdf", "scene_json"}:
        raise ValueError("Unknown figure artifact field")
    columns = (
        "a.*"
        if field is None
        else ("a.scene_json" if field == "scene_json" else f"a.{field}_sha256 AS {field}")
    )
    if field == "scene_json":
        # Read frozen UTF-8 directly for the JSON parser. Persistence remains TEXT;
        # avoid decoding a large Unicode string only to re-encode it in from_json.
        columns = "CAST(a.scene_json AS BLOB) AS scene_json"
    with store.connect() as connection:
        row = connection.execute(
            f"SELECT {columns} FROM research_figure_artifacts a JOIN research_figure_boards b "
            "ON b.id=a.board_id WHERE b.project_id=? AND b.id=?",
            (project_id, identifier),
        ).fetchone()
    if row is None:
        with store.connect() as connection:
            pending = connection.execute(
                "SELECT j.state FROM research_figure_jobs j JOIN research_figure_boards b "
                "ON b.id=j.board_id WHERE b.project_id=? AND b.id=?",
                (project_id, identifier),
            ).fetchone()
        if pending:
            raise PreparationError("figure-not-ready", "The saved figure artifacts are not ready.")
        raise PreparationError(
            "figure-files-missing", "Save a new layout revision to create composed artifacts."
        )
    artifact = dict(row)
    if field is None:
        for kind in ARTIFACT_KINDS:
            artifact[kind] = store.artifacts.read(artifact.pop(f"{kind}_sha256"))
    elif field != "scene_json":
        artifact[field] = store.artifacts.read(artifact[field])
    return artifact


def read_panel_plan(store: ResearchStore, project_id: str, board_id: str, panel: str) -> bytes:
    with store.connect() as connection:
        row = connection.execute(
            "SELECT p.plan_sha256 FROM research_figure_panel_plans p "
            "JOIN research_figure_boards b ON b.id=p.board_id "
            "WHERE b.project_id=? AND b.id=? AND p.panel=?",
            (project_id, board_id, panel),
        ).fetchone()
    if row is None:
        raise PreparationError("figure-plan-missing", "This panel has no render plan.")
    return read_stored_plan(store, row["plan_sha256"])


# The queue


def job_row(store: ResearchStore, board_id: str) -> sqlite3.Row | None:
    with store.connect() as connection:
        row: sqlite3.Row | None = connection.execute(
            "SELECT state,panels_json,error,timings_json FROM research_figure_jobs "
            "WHERE board_id=?",
            (board_id,),
        ).fetchone()
    return row


def restart_jobs(store: ResearchStore) -> list[str]:
    """Settle what the last run left unfinished; return the figures that wait, oldest first."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "UPDATE research_figure_jobs SET state='failed' WHERE state='running' AND error=?",
            (CANCELLED_ERROR,),
        )
        # A crash cannot publish half of an artifact set. Interrupted immutable
        # revisions restart from their saved bindings; committed sets remain untouched.
        connection.execute(
            "UPDATE research_figure_jobs SET state='queued', attempt=NULL WHERE state='running'"
        )
        return [
            row["board_id"]
            for row in connection.execute(
                "SELECT board_id FROM research_figure_jobs WHERE state='queued' ORDER BY rowid"
            )
        ]


def queue_board(
    store: ResearchStore,
    project_id: str,
    identifier: str,
    spec: str,
    panels: list[dict[str, Any]],
    *,
    charts: Iterable[str],
    new_headers: dict[str, dict[str, Any]],
) -> None:
    """Save a figure and the job that draws it together, or neither."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        require_panels(connection, project_id, charts)
        for chart_id, header in new_headers.items():
            remember_header(connection, project_id, chart_id, header)
        (waiting,) = connection.execute(
            "SELECT count(*) FROM research_figure_jobs WHERE state IN ('queued','running')"
        ).fetchone()
        if waiting >= 2:
            raise PreparationError("research-busy", "The figure queue is full.")
        insert_board(connection, project_id, identifier, spec, datetime.now(UTC).isoformat())
        connection.execute(
            "INSERT INTO research_figure_jobs (board_id,state,panels_json) VALUES (?,'queued',?)",
            (identifier, json.dumps(panels, ensure_ascii=False, allow_nan=False)),
        )


def requeue_job(store: ResearchStore, project_id: str, identifier: str) -> None:
    """Queue a failed figure again, unless it would fail the same way."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT j.state,j.error FROM research_figure_jobs j "
            "JOIN research_figure_boards b ON b.id=j.board_id "
            "WHERE b.id=? AND b.project_id=?",
            (identifier, project_id),
        ).fetchone()
        if row is None:
            raise PreparationError("figure-not-found", "This generated revision is unavailable.")
        refused = refusal(row["error"])
        if refused is not None and refused["refusal"] not in REPEATABLE:
            raise PreparationError("figure-build-refused", refused["message"])
        if row["state"] != "failed":
            raise PreparationError("figure-build-state", "Only a failed generation can be retried.")
        connection.execute(
            "UPDATE research_figure_jobs SET state='queued',error=NULL,attempt=NULL "
            "WHERE board_id=? AND state='failed'",
            (identifier,),
        )


def cancel_job(store: ResearchStore, project_id: str, identifier: str) -> str | None:
    """Write down that a figure is not wanted; return the state it was in, None without a job."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT j.state,j.error FROM research_figure_boards b "
            "LEFT JOIN research_figure_jobs j ON j.board_id=b.id "
            "WHERE b.id=? AND b.project_id=?",
            (identifier, project_id),
        ).fetchone()
        if row is None:
            raise PreparationError("figure-not-found", "This generated revision is unavailable.")
        state: str | None = row["state"]
        if state == "queued":
            connection.execute(
                "UPDATE research_figure_jobs SET state='failed',error=? WHERE board_id=?",
                (CANCELLED_ERROR, identifier),
            )
        elif state == "running" and row["error"] != CANCELLED_ERROR:
            # Persist the request so a restart cannot requeue a cancelled attempt.
            connection.execute(
                "UPDATE research_figure_jobs SET error=? WHERE board_id=?",
                (CANCELLED_ERROR, identifier),
            )
    return state


def fail_job(store: ResearchStore, identifier: str, failure: str) -> None:
    """Write why a figure was not drawn. A cancelled one stays cancelled."""
    with store.connect() as connection:
        connection.execute(
            "UPDATE research_figure_jobs SET state='failed', "
            "error=CASE WHEN error=? THEN error ELSE ? END "
            "WHERE board_id=? AND state IN ('queued','running')",
            (CANCELLED_ERROR, failure, identifier),
        )


def claim_job(
    store: ResearchStore, identifier: str, attempt: str, *, check: Callable[[], None]
) -> sqlite3.Row | None:
    """Mark a waiting figure as being drawn and return it with its `panels_json`.

    `check` raises when this attempt was cancelled. It is asked under the write lock: while the
    lock was waited for, the figure can be cancelled and queued again for another attempt.
    """
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        check()
        row: sqlite3.Row | None = connection.execute(
            "SELECT b.*,j.panels_json FROM research_figure_boards b "
            "JOIN research_figure_jobs j ON j.board_id=b.id "
            "WHERE b.id=? AND j.state='queued'",
            (identifier,),
        ).fetchone()
        if row is not None:
            connection.execute(
                "UPDATE research_figure_jobs SET state='running',attempt=? "
                "WHERE board_id=? AND state='queued'",
                (attempt, identifier),
            )
    return row


def publish_job(
    store: ResearchStore,
    identifier: str,
    attempt: str,
    artifacts: dict[str, bytes],
    scene_json: str,
    *,
    timings: Callable[[], dict[str, float]],
    before_commit: Callable[[], None],
) -> bool:
    """Save what one attempt drew; False when the figure or the attempt is gone.

    `timings` is asked after the writing. `before_commit` runs last, while nobody can see that
    the figure is ready.
    """
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT attempt,state,error FROM research_figure_jobs WHERE board_id=?",
            (identifier,),
        ).fetchone()
        if current is None or current["attempt"] != attempt or current["state"] != "running":
            return False
        if current["error"] == CANCELLED_ERROR:
            raise Cancelled
        insert_artifacts(connection, store, identifier, artifacts, scene_json)
        connection.execute(
            "UPDATE research_figure_jobs SET state='ready',error=NULL,timings_json=? "
            "WHERE board_id=? AND attempt=?",
            (json.dumps(timings()), identifier, attempt),
        )
        before_commit()
    return True
