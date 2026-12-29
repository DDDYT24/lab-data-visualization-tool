"""Create the tables of a local profile, and bring a profile older than Alembic to the same form.

Revision ID: 0100_local_baseline
Revises: None

Every later change is a revision of its own, so the statements here stay as they are. A new
profile and one written by V2.2 or before, which carries no revision, both start here: what is
missing is created, the columns that V2.2 may lack are added, and the revisions after this one
do the rest. It is one transaction, so an upgrade that is cut off here starts again from the
profile as it was.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import cast
from uuid import uuid4

from alembic import op

from labviz_api.local_migrations import columns_of
from labviz_api.local_projects.rows import iso_now

revision: str = "0100_local_baseline"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    owner_user_id TEXT,
    guest_token_digest TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK ((owner_user_id IS NULL) <> (guest_token_digest IS NULL))
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    run_label TEXT NOT NULL,
    replicate_id TEXT,
    batch_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    current_revision_id TEXT,
    source_json TEXT NOT NULL,
    storage_mode TEXT NOT NULL,
    owner_user_id TEXT,
    guest_token_digest TEXT,
    expires_at TEXT,
    updated_at TEXT NOT NULL,
    chart_json TEXT,
    preview_json TEXT,
    quality_json TEXT,
    data_blob BLOB,
    experiment_run_id TEXT REFERENCES experiment_runs(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    progress REAL NOT NULL,
    message TEXT NOT NULL,
    error_code TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS decisions (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    finding_id TEXT NOT NULL,
    action TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (project_id, finding_id)
);

CREATE TABLE IF NOT EXISTS shares (
    token TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    downloads_enabled INTEGER NOT NULL,
    disabled INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    description_snapshot TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS project_description_revisions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
    description TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (project_id, revision_number)
);

CREATE TABLE IF NOT EXISTS exports (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    format TEXT NOT NULL,
    status TEXT NOT NULL,
    payload BLOB,
    expires_at TEXT,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    experiment_json TEXT
);

CREATE TABLE IF NOT EXISTS figure_snapshots (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    format TEXT NOT NULL CHECK (format IN ('png', 'svg', 'pdf')),
    chart_json TEXT NOT NULL,
    payload BLOB NOT NULL,
    thumbnail_png BLOB,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_challenges (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    salt TEXT NOT NULL,
    code_digest TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    resend_at TEXT NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token_digest TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    email TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_key TEXT NOT NULL,
    email TEXT NOT NULL,
    requested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_rate_limit_buckets (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL CHECK (scope IN ('client', 'email')),
    identity_key TEXT NOT NULL,
    window_started_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0 CHECK (request_count >= 0),
    updated_at TEXT NOT NULL,
    CHECK (expires_at > window_started_at),
    CHECK (
        scope <> 'client' OR (
            length(identity_key) = 64
            AND identity_key NOT GLOB '*[^0-9a-f]*'
        )
    ),
    CHECK (scope <> 'email' OR identity_key = lower(identity_key)),
    UNIQUE (scope, identity_key, window_started_at)
);

CREATE TABLE IF NOT EXISTS upload_idempotency (
    guest_token_digest TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    job_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (guest_token_digest, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_projects_owner
ON projects(owner_user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_experiments_owner
ON experiments(owner_user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_experiments_guest
ON experiments(guest_token_digest, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_experiment_runs_experiment
ON experiment_runs(experiment_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_project_description_revisions_project
ON project_description_revisions(project_id, revision_number);

CREATE INDEX IF NOT EXISTS idx_exports_project
ON exports(project_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_figure_snapshots_project
ON figure_snapshots(project_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_auth_challenges_email
ON auth_challenges(email, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_auth_requests_client
ON auth_requests(client_key, requested_at);

CREATE INDEX IF NOT EXISTS idx_auth_requests_email
ON auth_requests(email, requested_at);

CREATE INDEX IF NOT EXISTS idx_auth_rate_limit_buckets_expires
ON auth_rate_limit_buckets(expires_at);

CREATE INDEX IF NOT EXISTS idx_upload_idempotency_expires
ON upload_idempotency(expires_at);

CREATE TABLE IF NOT EXISTS research_revisions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_id TEXT,
    raw_json TEXT NOT NULL,
    prepared_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_revision_project
    ON research_revisions(project_id);

CREATE TABLE IF NOT EXISTS research_heads (
    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES research_revisions(id),
    future_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS research_drafts (
    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    token TEXT NOT NULL UNIQUE,
    expected_revision TEXT,
    raw_json TEXT NOT NULL,
    prepared_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_public_views (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    data_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_public_views_project
    ON research_public_views(project_id);

CREATE TABLE IF NOT EXISTS research_figure_boards (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    spec_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_figure_boards_project
    ON research_figure_boards(project_id);

CREATE TABLE IF NOT EXISTS research_figure_sources (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_figure_sources_catalog
    ON research_figure_sources(project_id, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS research_figure_artifacts (
    board_id TEXT PRIMARY KEY REFERENCES research_figure_boards(id) ON DELETE CASCADE,
    svg BLOB NOT NULL, png BLOB NOT NULL, pdf BLOB NOT NULL, scene_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_figure_jobs (
    board_id TEXT PRIMARY KEY REFERENCES research_figure_boards(id) ON DELETE CASCADE,
    state TEXT NOT NULL CHECK(state IN ('queued','running','ready','failed')),
    panels_json TEXT NOT NULL,
    error TEXT,
    attempt TEXT,
    timings_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS research_charts (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES research_revisions(id) ON DELETE CASCADE,
    result_json TEXT NOT NULL,
    svg BLOB NOT NULL,
    png BLOB NOT NULL,
    pdf BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_charts_project ON research_charts(project_id);

CREATE INDEX IF NOT EXISTS research_charts_catalog
    ON research_charts(project_id, created_at DESC, id DESC, revision_id);

CREATE TABLE IF NOT EXISTS research_panel_headers (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    header_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_templates (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  spec_json TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS research_workflow_drafts (
  project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
  token TEXT NOT NULL UNIQUE, expected_revision TEXT, payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS research_output_drafts (
  project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
  token TEXT NOT NULL UNIQUE,
  board_id TEXT NOT NULL REFERENCES research_figure_boards(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS research_outputs (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  board_id TEXT NOT NULL REFERENCES research_figure_boards(id) ON DELETE CASCADE,
  manifest_json TEXT NOT NULL, notes_json TEXT NOT NULL, zip_blob BLOB NOT NULL,
  sha256 TEXT NOT NULL, created_at TEXT NOT NULL);
"""

#: (table, column, type) that a profile written before the column may lack.
ADDED = (
    ("projects", "description", "TEXT NOT NULL DEFAULT ''"),
    ("projects", "current_revision_id", "TEXT"),
    ("projects", "experiment_run_id", "TEXT"),
    ("projects", "guest_token_digest", "TEXT"),
    ("shares", "description_snapshot", "TEXT NOT NULL DEFAULT ''"),
    ("jobs", "updated_at", "TEXT"),
    ("exports", "experiment_json", "TEXT"),
)


def upgrade() -> None:
    connection = cast(sqlite3.Connection, op.get_bind().connection.driver_connection)
    connection.executescript(f"BEGIN IMMEDIATE;{TABLES}")
    added = set()
    for table, column, kind in ADDED:
        if column not in columns_of(connection, table):
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            added.add((table, column))
    if ("shares", "description_snapshot") in added:
        connection.execute(
            "UPDATE shares SET description_snapshot = COALESCE("
            "(SELECT description FROM projects WHERE projects.id = shares.project_id), '')"
        )
    for project_id, description, updated_at in connection.execute(
        "SELECT id, description, updated_at FROM projects "
        "WHERE current_revision_id IS NULL AND storage_mode = 'saved-cloud'"
    ).fetchall():
        revision_id = uuid4().hex
        connection.execute(
            "INSERT INTO project_description_revisions "
            "(id, project_id, revision_number, description, created_at) VALUES (?, ?, 1, ?, ?)",
            (revision_id, project_id, description, updated_at),
        )
        connection.execute(
            "UPDATE projects SET current_revision_id = ? WHERE id = ?", (revision_id, project_id)
        )
    connection.execute("UPDATE jobs SET updated_at = ? WHERE updated_at IS NULL", (iso_now(),))


def downgrade() -> None:
    raise RuntimeError("Restore the backup taken before upgrade to return to V2.2.")
