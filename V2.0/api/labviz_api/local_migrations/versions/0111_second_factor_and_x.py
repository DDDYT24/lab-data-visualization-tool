"""Store the second design factor and a numeric x; reference images placed in figure panels.

Revision ID: 0111_second_factor_and_x
Revises: 0110_figure_panel_plans

Grouped tables put a second factor (factor B) in their rows, and XY tables a number per row
(time, dose, concentration). Observations and samples now keep factor B next to the group,
and observations keep the number; ``time_label`` stays the text it was. Rows written earlier
keep NULL: their revisions declared neither.

``research_figure_panel_images`` names the image a figure panel shows when it holds an
imported picture instead of a chart, so the artifact sweep keeps it. It is empty until that
panel exists. Every schema change of V2.5 is in this revision, which data epoch 4 marks.

The startup backup taken before an upgrade is the way back, so there is no downgrade.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import cast

from alembic import op

revision: str = "0111_second_factor_and_x"
down_revision: str | Sequence[str] | None = "0110_figure_panel_plans"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (
    ("research_observations", "factor_b_label", "TEXT"),
    ("research_observations", "x_value", "REAL"),
    ("research_samples", "factor_b_label", "TEXT"),
)


def upgrade() -> None:
    connection = cast(sqlite3.Connection, op.get_bind().connection.driver_connection)
    # SQLite applies each ALTER on its own, before Alembic writes the version row; a run stopped
    # in between must be able to start again.
    for table, column, kind in COLUMNS:
        present = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in present:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS research_figure_panel_images ("
        "board_id TEXT NOT NULL REFERENCES research_figure_boards(id) ON DELETE CASCADE, "
        "panel TEXT NOT NULL, image_sha256 TEXT NOT NULL, PRIMARY KEY (board_id, panel))"
    )


def downgrade() -> None:
    raise RuntimeError("Restore the backup taken before upgrade to return to 0110.")
