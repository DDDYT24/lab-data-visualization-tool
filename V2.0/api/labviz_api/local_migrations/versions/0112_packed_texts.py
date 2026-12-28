"""Keep each large text once, packed in the artifact store, and no rows beside it.

Revision ID: 0112_packed_texts
Revises: 0111_second_factor_and_x

One edit of 5,000 values with its chart took 14 MB: the snapshot of the data, the same numbers
as rows with their indexes, and again in the result of the chart. The snapshots, the results of
charts and the captured panels of figures move into the store as packed files; a row keeps the
digest, and what lists say of it in columns of its own. The rows of 0104 go: a page of the table
is read out of the snapshot.

One transaction, version row included: a run that is stopped leaves the profile as it was, and
the next run writes the same files. One text is held at a time. The backup taken
before an upgrade is the way back, so there is no downgrade.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from alembic import op

from labviz_api.artifacts import MEDIA_TYPES, ArtifactStore, local_artifact_store, pack, remember

revision: str = "0112_packed_texts"
down_revision: str | Sequence[str] | None = "0111_second_factor_and_x"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: (table, column of the text)
TEXTS = (
    ("research_prepared", "prepared_json"),
    ("research_charts", "result_json"),
    ("research_figure_sources", "result_json"),
)
#: (table, column, key in the text): what lists say without opening the text.
LISTED = (
    ("research_charts", "result_sha256", "resultSha256"),
    ("research_charts", "spec_json", "spec"),
    ("research_figure_sources", "result_sha256", "resultSha256"),
    ("research_figure_sources", "revision_id", "revisionId"),
    ("research_figure_sources", "kind", "kind"),
    ("research_figure_sources", "title", "title"),
)
ROWS = (
    "research_lineage",
    "research_observations",
    "research_samples",
    "research_steps",
    "research_analyses",
)


def said(connection: sqlite3.Connection, table: str, rowid: int, text: bytes) -> dict[str, Any]:
    """The listed values of one row, where its header, as before, comes before its text."""
    keys = {column: key for name, column, key in LISTED if name == table}
    if not keys:
        return {}
    header = connection.execute(
        f"SELECT h.header_json FROM research_panel_headers h JOIN {table} c "
        "ON h.id = c.id AND h.project_id = c.project_id WHERE c.rowid = ?",
        (rowid,),
    ).fetchone()
    found: dict[str, Any] = {}
    for source in (text, header[0] if header else None):
        try:
            content = json.loads(source) if source else None
        except ValueError:
            # A damaged text is kept as it is and refused when it is opened, as before.
            continue
        if isinstance(content, dict):
            found |= {
                column: content[key] for column, key in keys.items() if content.get(key) is not None
            }
    if "spec_json" in found:
        found["spec_json"] = json.dumps(found["spec_json"], ensure_ascii=False)
    return found


def move(connection: sqlite3.Connection, store: ArtifactStore, table: str, column: str) -> None:
    connection.execute(f"ALTER TABLE {table} ADD COLUMN packed_sha256 TEXT")
    for name, listed, _ in LISTED:
        if name == table:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {listed} TEXT")
    rowids = [row[0] for row in connection.execute(f"SELECT rowid FROM {table} ORDER BY rowid")]
    for rowid in rowids:
        (text,) = connection.execute(
            # As bytes: a text damaged on the disk may not be UTF-8 any more.
            f"SELECT CAST({column} AS BLOB) FROM {table} WHERE rowid = ?",
            (rowid,),
        ).fetchone()
        values = said(connection, table, rowid, text) | {
            "packed_sha256": remember(
                connection, store, pack(text), media_type=MEDIA_TYPES["packed"]
            )
        }
        connection.execute(
            f"UPDATE {table} SET {', '.join(f'{name} = ?' for name in values)} WHERE rowid = ?",
            (*values.values(), rowid),
        )
    connection.execute(f"ALTER TABLE {table} DROP COLUMN {column}")


def upgrade() -> None:
    bind = op.get_bind()
    connection = cast(sqlite3.Connection, bind.connection.driver_connection)
    store = local_artifact_store(Path(str(bind.engine.url.database)))
    if not connection.in_transaction:
        # Without it SQLite applies each ALTER on its own.
        connection.execute("BEGIN IMMEDIATE")
    for table, column in TEXTS:
        move(connection, store, table, column)
    for table in ROWS:
        connection.execute(f"DROP TABLE {table}")


def downgrade() -> None:
    raise RuntimeError("Restore the backup taken before upgrade to return to 0111.")
