"""SQLite persistence for processed LabViz projects and derived artifacts."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from labviz_api.artifacts import MEDIA_TYPES, ArtifactStore, local_artifact_store, remember, sweep
from labviz_api.persistence_types import ProjectCreation, storage_full
from labviz_api.rate_limits import AuthRateLimitUnavailable, auth_bucket_specs, fixed_window
from labviz_api.refusals import later_version
from labviz_api.research_rows import copy_rows

if TYPE_CHECKING:
    from labviz_api.cleaning_recipe import CleanedVersion, FrozenRows
    from labviz_api.parquet import ParquetArtifact

LOGGER = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_at(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def iso_now() -> str:
    return iso_at(utc_now())


def expires_in(seconds: int) -> str:
    return iso_at(utc_now() + timedelta(seconds=seconds))


#: The storage mode of a saved project that has no imported file. V2.5 and V2.6 do not know it:
#: their project list leaves such a project out, where one without a quick plot would fail it.
TABLE_MODE = "saved-table"


def saved_mode(source_json: str, mode: str) -> str:
    """The mode a project is saved in: `mode` for an imported file, else `TABLE_MODE`."""
    return mode if json.loads(source_json).get("kind", "file") == "file" else TABLE_MODE


def error_text(code: str | None, params: Mapping[str, str | int] | None) -> str | None:
    """The code of a failed job for its column, with the values its text needs when it has any.

    The message keeps a column of its own, so an earlier version, which shows a code it does not
    know by the message, still reads the job.
    """
    return json.dumps({"code": code, "params": params}, ensure_ascii=False) if params else code


def job_row(row: sqlite3.Row) -> dict[str, Any]:
    job = {**row, "error_params": None}
    if (job["error_code"] or "").startswith("{"):
        stored = json.loads(job["error_code"])
        job |= {"error_code": stored["code"], "error_params": stored["params"]}
    return job


class ProjectRepository:
    """Small SQLite repository suitable for the local V2 development service."""

    def __init__(self, database_path: Path, project_ttl_seconds: int) -> None:
        self.database_path = database_path
        self.project_ttl_seconds = project_ttl_seconds
        # Jobs whose failure a full disk kept out of the database, by the identifier of the job.
        self.unrecorded: dict[str, dict[str, Any]] = {}
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @cached_property
    def artifacts(self) -> ArtifactStore:
        return local_artifact_store(self.database_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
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
                """
            )
            project_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(projects)").fetchall()
            }
            if "description" not in project_columns:
                connection.execute(
                    "ALTER TABLE projects ADD COLUMN description TEXT NOT NULL DEFAULT ''"
                )
            if "current_revision_id" not in project_columns:
                connection.execute("ALTER TABLE projects ADD COLUMN current_revision_id TEXT")
            if "experiment_run_id" not in project_columns:
                connection.execute("ALTER TABLE projects ADD COLUMN experiment_run_id TEXT")
            share_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(shares)").fetchall()
            }
            description_snapshot_added = "description_snapshot" not in share_columns
            if description_snapshot_added:
                connection.execute(
                    "ALTER TABLE shares ADD COLUMN description_snapshot TEXT NOT NULL DEFAULT ''"
                )
            for project in connection.execute(
                """
                SELECT id, description, updated_at FROM projects
                WHERE current_revision_id IS NULL AND storage_mode = 'saved-cloud'
                """
            ).fetchall():
                revision_id = uuid4().hex
                connection.execute(
                    """
                    INSERT INTO project_description_revisions (
                        id, project_id, revision_number, description, created_at
                    ) VALUES (?, ?, 1, ?, ?)
                    """,
                    (revision_id, project["id"], project["description"], project["updated_at"]),
                )
                connection.execute(
                    "UPDATE projects SET current_revision_id = ? WHERE id = ?",
                    (revision_id, project["id"]),
                )
            if description_snapshot_added:
                connection.execute(
                    """
                    UPDATE shares
                    SET description_snapshot = COALESCE(
                        (SELECT description FROM projects WHERE projects.id = shares.project_id),
                        ''
                    )
                    """
                )
            job_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "updated_at" not in job_columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN updated_at TEXT")
            project_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(projects)").fetchall()
            }
            if "guest_token_digest" not in project_columns:
                connection.execute("ALTER TABLE projects ADD COLUMN guest_token_digest TEXT")
            export_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(exports)").fetchall()
            }
            if "experiment_json" not in export_columns:
                connection.execute("ALTER TABLE exports ADD COLUMN experiment_json TEXT")
            connection.execute(
                "UPDATE jobs SET updated_at = ? WHERE updated_at IS NULL", (iso_now(),)
            )

    def cleanup_expired(self, *, collect_orphans: bool = True) -> None:
        now = iso_now()
        with self._connect() as connection:
            expired_exports = connection.execute(
                "DELETE FROM exports WHERE expires_at IS NOT NULL AND expires_at < ?", (now,)
            ).rowcount
            expired_projects = connection.execute(
                """
                DELETE FROM projects
                WHERE storage_mode = 'temporary-cloud'
                  AND expires_at IS NOT NULL
                  AND expires_at < ?
                """,
                (now,),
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

    def create_project(
        self,
        *,
        project_id: str,
        job_id: str,
        title: str,
        source: dict[str, Any],
        guest_token_digest: str,
        owner_user_id: str | None = None,
        experiment: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
    ) -> ProjectCreation:
        now = iso_now()
        project_expires_at = expires_in(self.project_ttl_seconds)
        with self._connect() as connection:
            if idempotency_key is not None:
                if not 1 <= len(idempotency_key) <= 255:
                    raise ValueError("Idempotency-Key must contain 1 to 255 characters.")
                if request_sha256 is None:
                    raise ValueError("Idempotency-Key requires a request fingerprint.")
                existing = connection.execute(
                    """
                    SELECT request_sha256, project_id, job_id, expires_at
                    FROM upload_idempotency
                    WHERE guest_token_digest = ? AND idempotency_key = ?
                    """,
                    (guest_token_digest, idempotency_key),
                ).fetchone()
                if existing is not None:
                    if existing["expires_at"] <= now:
                        connection.execute(
                            """
                            DELETE FROM upload_idempotency
                            WHERE guest_token_digest = ? AND idempotency_key = ?
                            """,
                            (guest_token_digest, idempotency_key),
                        )
                    else:
                        project = connection.execute(
                            "SELECT id FROM projects WHERE id = ?",
                            (existing["project_id"],),
                        ).fetchone()
                        job = connection.execute(
                            "SELECT id FROM jobs WHERE id = ? AND project_id = ?",
                            (existing["job_id"], existing["project_id"]),
                        ).fetchone()
                        if project is None or job is None:
                            connection.execute(
                                """
                                DELETE FROM upload_idempotency
                                WHERE guest_token_digest = ? AND idempotency_key = ?
                                """,
                                (guest_token_digest, idempotency_key),
                            )
                        else:
                            if existing["request_sha256"] != request_sha256:
                                raise ValueError(
                                    "idempotency-key-reused: Idempotency-Key was already used "
                                    "with a different upload."
                                )
                            return ProjectCreation(
                                project_id=str(existing["project_id"]),
                                job_id=str(existing["job_id"]),
                                replayed=True,
                            )
            experiment_run_id: str | None = None
            if experiment is not None:
                title = str(experiment["title"])
                requested_run_id = experiment.get("experimentRunId")
                if requested_run_id:
                    authorized_run = connection.execute(
                        """
                        SELECT r.id
                        FROM experiment_runs r
                        JOIN experiments e ON e.id = r.experiment_id
                        WHERE r.id = ?
                          AND (e.guest_token_digest = ? OR e.owner_user_id = ?)
                        """,
                        (requested_run_id, guest_token_digest, owner_user_id),
                    ).fetchone()
                    if authorized_run is None:
                        raise ValueError("ExperimentRun does not exist or is not accessible.")
                    experiment_run_id = str(authorized_run["id"])
                else:
                    experiment_row = connection.execute(
                        """
                        SELECT id FROM experiments
                        WHERE (guest_token_digest = ? OR owner_user_id = ?)
                          AND title = ? COLLATE NOCASE
                        ORDER BY created_at LIMIT 1
                        """,
                        (guest_token_digest, owner_user_id, title),
                    ).fetchone()
                    experiment_id = str(experiment_row["id"]) if experiment_row else uuid4().hex
                    if experiment_row is None:
                        connection.execute(
                            """
                            INSERT INTO experiments (
                                id, title, owner_user_id, guest_token_digest, created_at, updated_at
                            ) VALUES (?, ?, NULL, ?, ?, ?)
                            """,
                            (experiment_id, title, guest_token_digest, now, now),
                        )
                    experiment_run_id = uuid4().hex
                    connection.execute(
                        """
                        INSERT INTO experiment_runs (
                            id, experiment_id, run_label, replicate_id, batch_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            experiment_run_id,
                            experiment_id,
                            experiment["runLabel"],
                            experiment.get("replicateId"),
                            experiment.get("batchId"),
                            now,
                        ),
                    )
            connection.execute(
                """
                INSERT INTO projects (
                    id, title, source_json, storage_mode, guest_token_digest,
                    expires_at, updated_at, experiment_run_id
                ) VALUES (?, ?, ?, 'temporary-cloud', ?, ?, ?, ?)
                """,
                (
                    project_id,
                    title,
                    json.dumps(source, ensure_ascii=False),
                    guest_token_digest,
                    project_expires_at,
                    now,
                    experiment_run_id,
                ),
            )
            connection.execute(
                """
                INSERT INTO jobs (
                    id, project_id, stage, progress, message, error_code, updated_at
                ) VALUES (?, ?, 'queued', 0, 'Waiting to process the uploaded file.', NULL, ?)
                """,
                (job_id, project_id, now),
            )
            if idempotency_key is not None:
                assert request_sha256 is not None
                connection.execute(
                    """
                    INSERT INTO upload_idempotency (
                        guest_token_digest, idempotency_key, request_sha256,
                        project_id, job_id, created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        guest_token_digest,
                        idempotency_key,
                        request_sha256,
                        project_id,
                        job_id,
                        now,
                        project_expires_at,
                    ),
                )
            return ProjectCreation(project_id=project_id, job_id=job_id, replayed=False)

    def update_job(
        self,
        job_id: str,
        *,
        stage: str,
        progress: float,
        message: str,
        error_code: str | None = None,
        error_params: dict[str, str | int] | None = None,
    ) -> None:
        try:
            self._write_job(job_id, stage, progress, message, error_code, error_params)
            self.unrecorded.pop(job_id, None)
        except sqlite3.Error as error:
            if stage != "failed" or not storage_full(error):
                raise
            self.unrecorded[job_id] = {
                "stage": stage,
                "progress": progress,
                "message": message,
                "error_code": error_code,
                "error_params": error_params,
            }

    def _with_failure(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        """A job as it stands: also with a failure that could not be written, which is tried again.

        Otherwise the page would wait for a job that nobody works on.
        """
        if row is None:
            return None
        failure = self.unrecorded.get(row["id"])
        if failure is not None:
            self.update_job(row["id"], **failure)
        return job_row(row) | (failure or {})

    def _write_job(
        self,
        job_id: str,
        stage: str,
        progress: float,
        message: str,
        error_code: str | None,
        error_params: dict[str, str | int] | None,
    ) -> None:
        updated_at = iso_now()
        with self._connect() as connection:
            if stage == "ready":
                project = connection.execute(
                    """
                    SELECT projects.id, projects.description, projects.current_revision_id
                    FROM projects JOIN jobs ON jobs.project_id = projects.id
                    WHERE jobs.id = ?
                    """,
                    (job_id,),
                ).fetchone()
                if project is not None and project["current_revision_id"] is None:
                    revision_id = uuid4().hex
                    connection.execute(
                        """
                        INSERT INTO project_description_revisions (
                            id, project_id, revision_number, description, created_at
                        ) VALUES (?, ?, 1, ?, ?)
                        """,
                        (revision_id, project["id"], project["description"], updated_at),
                    )
                    connection.execute(
                        "UPDATE projects SET current_revision_id = ? WHERE id = ?",
                        (revision_id, project["id"]),
                    )
            connection.execute(
                """
                UPDATE jobs
                SET stage = ?, progress = ?, message = ?, error_code = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    stage,
                    progress,
                    message,
                    error_text(error_code, error_params),
                    updated_at,
                    job_id,
                ),
            )

    def recover_stale_jobs(self, stale_after_seconds: int = 900) -> int:
        cutoff = iso_at(utc_now() - timedelta(seconds=stale_after_seconds))
        with self._connect() as connection:
            # A project without a file has none to upload again.
            without_file = connection.execute(
                """
                UPDATE jobs
                SET stage = 'failed', progress = 100,
                    message = 'LabViz stopped before this project was ready. Open it again.',
                    error_code = 'project-interrupted', updated_at = ?
                WHERE stage IN ('queued', 'uploading', 'parsing', 'profiling')
                  AND updated_at < ?
                  AND project_id IN (
                      SELECT id FROM projects
                      WHERE json_extract(source_json, '$.kind') IN ('table', 'example')
                  )
                """,
                (iso_now(), cutoff),
            )
            cursor = connection.execute(
                """
                UPDATE jobs
                SET stage = 'failed', progress = 100,
                    message = 'Processing was interrupted. Upload the file again.',
                    error_code = 'processing-interrupted', updated_at = ?
                WHERE stage IN ('queued', 'uploading', 'parsing', 'profiling')
                  AND updated_at < ?
                """,
                (iso_now(), cutoff),
            )
        return without_file.rowcount + cursor.rowcount

    def ping(self) -> bool:
        try:
            with self._connect() as connection:
                return bool(connection.execute("SELECT 1").fetchone()[0] == 1)
        except sqlite3.Error:
            return False

    def allow_auth_request(
        self,
        *,
        client_key: str,
        email: str,
        client_limit: int = 30,
        email_limit: int = 10,
        window_seconds: int = 3_600,
    ) -> bool:
        specs = auth_bucket_specs(
            client_key=client_key,
            email=email,
            client_limit=client_limit,
            email_limit=email_limit,
            window_seconds=window_seconds,
        )
        now_value = utc_now()
        window_started_at, expires_at = fixed_window(now_value, window_seconds)
        now = iso_at(now_value)
        window_start = iso_at(window_started_at)
        window_end = iso_at(expires_at)
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                for scope, identity_key, _limit in specs:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO auth_rate_limit_buckets (
                            id, scope, identity_key, window_started_at,
                            expires_at, request_count, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 0, ?)
                        """,
                        (uuid4().hex, scope, identity_key, window_start, window_end, now),
                    )
                buckets = [
                    connection.execute(
                        """
                        SELECT request_count FROM auth_rate_limit_buckets
                        WHERE scope = ? AND identity_key = ? AND window_started_at = ?
                        """,
                        (scope, identity_key, window_start),
                    ).fetchone()
                    for scope, identity_key, _limit in specs
                ]
                if any(
                    bucket is None or int(bucket["request_count"]) >= limit
                    for bucket, (_scope, _identity_key, limit) in zip(buckets, specs, strict=True)
                ):
                    connection.rollback()
                    return False
                for scope, identity_key, _limit in specs:
                    connection.execute(
                        """
                        UPDATE auth_rate_limit_buckets
                        SET request_count = request_count + 1, updated_at = ?
                        WHERE scope = ? AND identity_key = ? AND window_started_at = ?
                        """,
                        (now, scope, identity_key, window_start),
                    )
                connection.execute(
                    """
                    INSERT INTO auth_requests (client_key, email, requested_at)
                    VALUES (?, ?, ?)
                    """,
                    (client_key, email, now),
                )
            return True
        except sqlite3.Error as exc:
            raise AuthRateLimitUnavailable("Authentication rate limiting is unavailable.") from exc

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._with_failure(row)

    def get_job_for_project(self, project_id: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE project_id = ?", (project_id,)
            ).fetchone()
        return self._with_failure(row)

    def complete_project(
        self,
        *,
        project_id: str,
        source: dict[str, Any],
        dataset: ParquetArtifact,
        preview: dict[str, Any],
        quality: dict[str, Any],
        chart: dict[str, Any],
    ) -> None:
        version_id = uuid4().hex
        with self._connect() as connection:
            remember(connection, self.artifacts, dataset.payload, media_type=MEDIA_TYPES["parquet"])
            connection.execute(
                """
                INSERT INTO dataset_versions (
                    id, project_id, parent_version_id, version_number, kind, content_sha256,
                    schema_json, provenance_json, row_count, column_count, created_at
                )
                SELECT ?, ?, NULL, COALESCE(MAX(version_number), 0) + 1, 'parsed',
                       ?, ?, ?, ?, ?, ?
                FROM dataset_versions WHERE project_id = ?
                """,
                (
                    version_id,
                    project_id,
                    dataset.sha256,
                    json.dumps(dataset.schema_document, sort_keys=True),
                    json.dumps(dataset.provenance, sort_keys=True),
                    dataset.row_count,
                    dataset.column_count,
                    iso_now(),
                    project_id,
                ),
            )
            connection.execute(
                """
                UPDATE projects
                SET source_json = ?, dataset_version_id = ?, cleaned_version_id = NULL,
                    preview_json = ?, quality_json = ?, chart_json = ?, updated_at = ?,
                    expires_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(source, ensure_ascii=False),
                    version_id,
                    json.dumps(preview, ensure_ascii=False),
                    json.dumps(quality, ensure_ascii=False),
                    json.dumps(chart, ensure_ascii=False),
                    iso_now(),
                    expires_in(self.project_ttl_seconds),
                    project_id,
                ),
            )
            # Decisions name findings of the replaced report and froze rows of the replaced
            # version, so they go with both, as they do when the report is rebuilt.
            connection.execute("DELETE FROM decisions WHERE project_id = ?", (project_id,))

    def _prolong(self, connection: sqlite3.Connection, project_id: str) -> None:
        """Keep a temporary project that is in use. Reading is no change, so its time stays."""
        connection.execute(
            "UPDATE projects SET expires_at = ? WHERE id = ? AND storage_mode = 'temporary-cloud'",
            (expires_in(self.project_ttl_seconds), project_id),
        )

    def mark_changed(self, project_id: str) -> None:
        """Move the project to the front of the list: something was saved in it."""
        with self._connect() as connection:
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
        """The project's row. With ``touch`` a temporary project lives on for its full time."""
        self.cleanup_expired(collect_orphans=False)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if row and touch and row["storage_mode"] == "temporary-cloud":
                self._prolong(connection, project_id)
                row = connection.execute(
                    "SELECT * FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
        return dict(row) if row else None

    def get_experiment_context(self, project_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT e.id AS experiment_id, e.title, r.id AS experiment_run_id,
                       r.run_label, r.replicate_id, r.batch_id
                FROM projects p
                JOIN experiment_runs r ON r.id = p.experiment_run_id
                JOIN experiments e ON e.id = r.experiment_id
                WHERE p.id = ?
                """,
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "experimentId": row["experiment_id"],
            "experimentRunId": row["experiment_run_id"],
            "title": row["title"],
            "runLabel": row["run_label"],
            "replicateId": row["replicate_id"],
            "batchId": row["batch_id"],
        }

    def get_project_json(self, project_id: str, column: str) -> dict[str, Any] | None:
        if column not in {"preview_json", "quality_json", "chart_json"}:
            raise ValueError("Unsupported project JSON column.")
        project = self.get_project(project_id)
        if not project or not project[column]:
            return None
        return cast(dict[str, Any], json.loads(project[column]))

    def dataset_digest(self, project_id: str, *, touch: bool = True) -> str | None:
        """Return the artifact digest of the project's current dataset version."""
        project = self.get_project(project_id, touch=touch)
        if not project or project["dataset_version_id"] is None:
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT content_sha256 FROM dataset_versions WHERE id = ?",
                (project["dataset_version_id"],),
            ).fetchone()
        return str(row[0]) if row else None

    def replace_quality(self, project_id: str, quality: dict[str, Any]) -> str:
        updated_at = iso_now()
        with self._connect() as connection:
            self._touch(connection, project_id)
            connection.execute(
                "UPDATE projects SET quality_json = ?, cleaned_version_id = NULL, updated_at = ? "
                "WHERE id = ?",
                (json.dumps(quality, ensure_ascii=False), updated_at, project_id),
            )
            connection.execute("DELETE FROM decisions WHERE project_id = ?", (project_id,))
            connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return updated_at

    def save_decisions(
        self,
        project_id: str,
        decisions: Iterable[dict[str, str]],
        *,
        dataset_version_id: str | None = None,
        row_sets: Mapping[str, FrozenRows] | None = None,
        cleaned: CleanedVersion | None = None,
    ) -> str:
        """Replace the project's decisions.

        ``row_sets`` freezes the rows each named finding removes, as positions in
        ``dataset_version_id``. A frozen set stays while its decision keeps removing rows,
        and is dropped with the decision or when it is set to ``ignore``. The project then
        reads ``cleaned``, or its parsed version when no decision drops rows.
        """
        now = iso_now()
        decision_rows = [(project_id, item["findingId"], item["action"], now) for item in decisions]
        with self._connect() as connection:
            self._touch(connection, project_id)
            previous_rows = connection.execute(
                """
                SELECT finding_id, action FROM decisions
                WHERE project_id = ? ORDER BY finding_id
                """,
                (project_id,),
            ).fetchall()
            previous = [(row["finding_id"], row["action"]) for row in previous_rows]
            replacement = sorted((row[1], row[2]) for row in decision_rows)
            kept = {row[1] for row in decision_rows}
            # Deleting a decision cascades to its frozen rows, so only the dropped ones go.
            connection.executemany(
                "DELETE FROM decisions WHERE project_id = ? AND finding_id = ?",
                [(project_id, finding) for finding, _ in previous if finding not in kept],
            )
            connection.executemany(
                """
                INSERT INTO decisions (project_id, finding_id, action, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, finding_id)
                DO UPDATE SET action = excluded.action, updated_at = excluded.updated_at
                """,
                decision_rows,
            )
            connection.executemany(
                "DELETE FROM decision_row_sets WHERE project_id = ? AND finding_id = ?",
                [(project_id, row[1]) for row in decision_rows if row[2] == "ignore"],
            )
            for finding, rows in (row_sets or {}).items():
                if dataset_version_id is None or finding not in kept:
                    continue
                connection.execute(
                    "DELETE FROM decision_row_sets WHERE project_id = ? AND finding_id = ?",
                    (project_id, finding),
                )
                connection.execute(
                    """
                    INSERT INTO decision_row_sets (
                        project_id, finding_id, dataset_version_id, row_count, frozen_at,
                        rows_sha256, rows_packed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        finding,
                        dataset_version_id,
                        rows.row_count,
                        now,
                        rows.sha256,
                        rows.packed,
                    ),
                )
            cleaned_id = (
                None
                if cleaned is None or dataset_version_id is None
                else self._cleaned_version(connection, project_id, dataset_version_id, cleaned)
            )
            connection.execute(
                "UPDATE projects SET cleaned_version_id = ? WHERE id = ?", (cleaned_id, project_id)
            )
            if previous != replacement:
                connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return now

    def _cleaned_version(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        parent_id: str,
        cleaned: CleanedVersion,
    ) -> str:
        """Return the project's version for this recipe, writing it the first time.

        Undoing a decision returns to an earlier recipe, and so to the version it wrote.
        """
        existing = connection.execute(
            "SELECT id FROM dataset_versions WHERE project_id = ? AND recipe_sha256 = ?",
            (project_id, cleaned.sha256),
        ).fetchone()
        if existing:
            return str(existing[0])
        if cleaned.dataset is None:
            parent = connection.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (parent_id,)
            ).fetchone()
            digest = str(parent["content_sha256"])
            schema_json = str(parent["schema_json"])
            provenance = json.loads(parent["provenance_json"])
            row_count = int(parent["row_count"])
            column_count = int(parent["column_count"])
        else:
            dataset = cleaned.dataset
            remember(connection, self.artifacts, dataset.payload, media_type=MEDIA_TYPES["parquet"])
            digest = dataset.sha256
            schema_json = json.dumps(dataset.schema_document, sort_keys=True)
            provenance = dict(dataset.provenance)
            row_count = dataset.row_count
            column_count = dataset.column_count
        version_id = uuid4().hex
        connection.execute(
            """
            INSERT INTO dataset_versions (
                id, project_id, parent_version_id, version_number, kind, content_sha256,
                schema_json, provenance_json, row_count, column_count, created_at,
                recipe_sha256
            )
            SELECT ?, ?, ?, COALESCE(MAX(version_number), 0) + 1, 'cleaned',
                   ?, ?, ?, ?, ?, ?, ?
            FROM dataset_versions WHERE project_id = ?
            """,
            (
                version_id,
                project_id,
                parent_id,
                digest,
                schema_json,
                json.dumps({**provenance, "recipe": cleaned.recipe}, sort_keys=True),
                row_count,
                column_count,
                iso_now(),
                cleaned.sha256,
                project_id,
            ),
        )
        return version_id

    def has_recipe(self, project_id: str, recipe_sha256: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM dataset_versions WHERE project_id = ? AND recipe_sha256 = ?",
                (project_id, recipe_sha256),
            ).fetchone()
        return row is not None

    def dataset_version(self, version_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (version_id,)
            ).fetchone()
        return dict(row) if row else None

    def frozen_rows(self, project_id: str, dataset_version_id: str) -> dict[str, FrozenRows]:
        """Return the rows each finding froze in ``dataset_version_id``, still packed."""
        from labviz_api.cleaning_recipe import FrozenRows

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT finding_id, row_count, rows_sha256, rows_packed FROM decision_row_sets
                WHERE project_id = ? AND dataset_version_id = ?
                """,
                (project_id, dataset_version_id),
            ).fetchall()
        return {str(row[0]): FrozenRows(int(row[1]), str(row[2]), bytes(row[3])) for row in rows}

    def get_decisions(self, project_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT finding_id, action FROM decisions
                WHERE project_id = ? ORDER BY updated_at, finding_id
                """,
                (project_id,),
            ).fetchall()
        return [{"findingId": row["finding_id"], "action": row["action"]} for row in rows]

    def save_chart(self, project_id: str, chart: dict[str, Any]) -> str:
        now = iso_now()
        serialized = json.dumps(chart, ensure_ascii=False, sort_keys=True)
        with self._connect() as connection:
            self._touch(connection, project_id)
            row = connection.execute(
                "SELECT chart_json FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            previous = (
                json.dumps(json.loads(row["chart_json"]), ensure_ascii=False, sort_keys=True)
                if row and row["chart_json"]
                else None
            )
            connection.execute(
                "UPDATE projects SET chart_json = ?, title = ? WHERE id = ?",
                (
                    serialized,
                    chart["title"] or "Untitled figure",
                    project_id,
                ),
            )
            if previous != serialized:
                connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return now

    def rename_project(self, project_id: str, title: str) -> None:
        with self._connect() as connection:
            self._touch(connection, project_id)
            connection.execute("UPDATE projects SET title = ? WHERE id = ?", (title, project_id))

    def list_projects(self, owner_user_id: str | None) -> list[dict[str, Any]]:
        self.cleanup_expired(collect_orphans=False)
        if owner_user_id is None:
            return []
        with self._connect() as connection:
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
        self, project_id: str, owner_user_id: str, *, ready: tuple[str, str] | None = None
    ) -> str:
        """Durably retain a processed local import without preserving the original upload.

        ``ready`` is the job that filled the project, and its last message. Both are written in one
        transaction, so a project is never listed before it can be opened.
        """
        updated_at = iso_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT description, current_revision_id, source_json FROM projects WHERE id = ?",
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
                        error_code = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (ready[1], updated_at, ready[0]),
                )
        return updated_at

    def save_project(self, project_id: str, owner_user_id: str) -> str:
        updated_at = iso_now()
        with self._connect() as connection:
            project = connection.execute(
                """
                SELECT description, current_revision_id, source_json FROM projects
                WHERE id = ? AND (owner_user_id IS NULL OR owner_user_id = ?)
                """,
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
                """
                UPDATE projects
                SET storage_mode = ?, owner_user_id = ?,
                    guest_token_digest = NULL, expires_at = NULL, updated_at = ?,
                    current_revision_id = COALESCE(current_revision_id, ?)
                WHERE id = ? AND (owner_user_id IS NULL OR owner_user_id = ?)
                """,
                (
                    # Another owner's project is not selected, and not updated either.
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

    def duplicate_project(
        self,
        *,
        source_project_id: str,
        project_id: str,
        job_id: str,
        owner_user_id: str,
    ) -> None:
        now = iso_now()
        copy_revision_id = uuid4().hex
        with self._connect() as connection:
            source = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (source_project_id,)
            ).fetchone()
            if source is None:
                raise ValueError("Source project does not exist.")
            connection.execute(
                """
                INSERT INTO projects (
                    id, title, description, current_revision_id, source_json, storage_mode,
                    owner_user_id, expires_at, updated_at, chart_json, preview_json,
                    quality_json, experiment_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    f"{source['title']} copy",
                    source["description"],
                    copy_revision_id,
                    source["source_json"],
                    saved_mode(source["source_json"], "saved-cloud"),
                    owner_user_id,
                    now,
                    source["chart_json"],
                    source["preview_json"],
                    source["quality_json"],
                    source["experiment_run_id"],
                ),
            )
            # Versions are immutable, so the copy shares their bytes and only owns new rows.
            versions = connection.execute(
                "SELECT * FROM dataset_versions WHERE project_id = ? ORDER BY version_number",
                (source_project_id,),
            ).fetchall()
            version_ids = {row["id"]: uuid4().hex for row in versions}
            for row in versions:
                parent = row["parent_version_id"]
                connection.execute(
                    """
                    INSERT INTO dataset_versions (
                        id, project_id, parent_version_id, version_number, kind,
                        content_sha256, schema_json, provenance_json, row_count, column_count,
                        created_at, namespace, recipe_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_ids[row["id"]],
                        project_id,
                        version_ids[parent] if parent else None,
                        row["version_number"],
                        row["kind"],
                        row["content_sha256"],
                        row["schema_json"],
                        row["provenance_json"],
                        row["row_count"],
                        row["column_count"],
                        row["created_at"],
                        row["namespace"],
                        row["recipe_sha256"],
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO dataset_sources (
                        dataset_version_id, ordinal, source_id, name, sha256, byte_size
                    )
                    SELECT ?, ordinal, source_id, name, sha256, byte_size
                    FROM dataset_sources WHERE dataset_version_id = ?
                    """,
                    (version_ids[row["id"]], row["id"]),
                )
            if source["dataset_version_id"]:
                cleaned_id = source["cleaned_version_id"]
                connection.execute(
                    "UPDATE projects SET dataset_version_id = ?, cleaned_version_id = ? "
                    "WHERE id = ?",
                    (
                        version_ids[source["dataset_version_id"]],
                        version_ids[cleaned_id] if cleaned_id else None,
                        project_id,
                    ),
                )
            connection.execute(
                """
                INSERT INTO project_description_revisions (
                    id, project_id, revision_number, description, created_at
                ) VALUES (?, ?, 1, ?, ?)
                """,
                (copy_revision_id, project_id, source["description"], now),
            )
            connection.execute(
                """
                INSERT INTO jobs (
                    id, project_id, stage, progress, message, error_code, updated_at
                ) VALUES (?, ?, 'ready', 100, 'Copied project is ready.', NULL, ?)
                """,
                (job_id, project_id, now),
            )
            connection.execute(
                """
                INSERT INTO decisions (project_id, finding_id, action, updated_at)
                SELECT ?, finding_id, action, ? FROM decisions WHERE project_id = ?
                """,
                (project_id, now, source_project_id),
            )
            frozen_sets = connection.execute(
                "SELECT * FROM decision_row_sets WHERE project_id = ?", (source_project_id,)
            ).fetchall()
            for frozen_set in frozen_sets:
                connection.execute(
                    """
                    INSERT INTO decision_row_sets (
                        project_id, finding_id, dataset_version_id, row_count, frozen_at,
                        migrated_from, rows_sha256, rows_packed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        frozen_set["finding_id"],
                        version_ids[frozen_set["dataset_version_id"]],
                        frozen_set["row_count"],
                        frozen_set["frozen_at"],
                        frozen_set["migrated_from"],
                        frozen_set["rows_sha256"],
                        frozen_set["rows_packed"],
                    ),
                )

            # Copy applied research history atomically with the project. Observation/source
            # identities describe the same acquired data; only revision ownership changes.
            # Every row keeps its time: the lists and the project's last drawing go by it.
            research_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_revisions'"
            ).fetchone()
            if research_exists:
                research = connection.execute(
                    "SELECT * FROM research_revisions WHERE project_id=?", (source_project_id,)
                ).fetchall()
                revision_ids = {row["id"]: uuid4().hex for row in research}
                for row in research:
                    connection.execute(
                        "INSERT INTO research_revisions "
                        "(id,project_id,parent_id,dataset_version_id,plan_json,created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (
                            revision_ids[row["id"]],
                            project_id,
                            revision_ids[row["parent_id"]] if row["parent_id"] else None,
                            version_ids[row["dataset_version_id"]],
                            row["plan_json"],
                            row["created_at"],
                        ),
                    )
                    connection.execute(
                        "INSERT INTO research_prepared (revision_id,prepared_json) "
                        "SELECT ?,prepared_json FROM research_prepared WHERE revision_id=?",
                        (revision_ids[row["id"]], row["id"]),
                    )
                    copy_rows(connection, row["id"], revision_ids[row["id"]])
                head = connection.execute(
                    "SELECT * FROM research_heads WHERE project_id=?", (source_project_id,)
                ).fetchone()
                if head:
                    connection.execute(
                        "INSERT INTO research_heads (project_id,revision_id,future_json) "
                        "VALUES (?,?,?)",
                        (
                            project_id,
                            revision_ids[head["revision_id"]],
                            json.dumps(
                                [revision_ids[key] for key in json.loads(head["future_json"])]
                            ),
                        ),
                    )

                charts_exist = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_charts'"
                ).fetchone()
                if charts_exist:
                    chart_ids: dict[str, str] = {}
                    for chart in connection.execute(
                        "SELECT * FROM research_charts WHERE project_id=?", (source_project_id,)
                    ).fetchall():
                        chart_ids[chart["id"]] = uuid4().hex
                        connection.execute(
                            "INSERT INTO research_charts "
                            "(id,project_id,revision_id,result_json,"
                            "svg_sha256,png_sha256,pdf_sha256,plan_sha256,created_at) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                chart_ids[chart["id"]],
                                project_id,
                                revision_ids[chart["revision_id"]],
                                chart["result_json"],
                                chart["svg_sha256"],
                                chart["png_sha256"],
                                chart["pdf_sha256"],
                                chart["plan_sha256"],
                                chart["created_at"],
                            ),
                        )

                    boards_exist = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='research_figure_boards'"
                    ).fetchone()
                    if boards_exist:
                        sources_exist = connection.execute(
                            "SELECT 1 FROM sqlite_master WHERE name='research_figure_sources'"
                        ).fetchone()
                        if sources_exist:
                            for source_panel in connection.execute(
                                "SELECT * FROM research_figure_sources WHERE project_id=?",
                                (source_project_id,),
                            ).fetchall():
                                chart_ids[source_panel["id"]] = uuid4().hex
                                connection.execute(
                                    "INSERT INTO research_figure_sources "
                                    "(id,project_id,result_json,created_at) "
                                    "VALUES (?,?,?,?)",
                                    (
                                        chart_ids[source_panel["id"]],
                                        project_id,
                                        source_panel["result_json"],
                                        source_panel["created_at"],
                                    ),
                                )
                        headers_exist = connection.execute(
                            "SELECT 1 FROM sqlite_master WHERE name='research_panel_headers'"
                        ).fetchone()
                        if headers_exist:
                            for old_id, new_id in chart_ids.items():
                                header = connection.execute(
                                    "SELECT header_json FROM research_panel_headers WHERE id=?",
                                    (old_id,),
                                ).fetchone()
                                if header:
                                    data = json.loads(header["header_json"])
                                    data["revisionId"] = revision_ids.get(
                                        data["revisionId"], data["revisionId"]
                                    )
                                    connection.execute(
                                        "INSERT INTO research_panel_headers "
                                        "(id,project_id,header_json) VALUES (?,?,?)",
                                        (new_id, project_id, json.dumps(data)),
                                    )
                        board_ids: dict[str, str] = {}
                        for board in connection.execute(
                            "SELECT * FROM research_figure_boards WHERE project_id=?",
                            (source_project_id,),
                        ).fetchall():
                            board_spec = json.loads(board["spec_json"])
                            if board_spec.get("schemaVersion") == 2:
                                for panel in board_spec["panels"]:
                                    for layer in panel["layers"]:
                                        if layer.get("chartId"):
                                            layer["chartId"] = chart_ids[layer["chartId"]]
                                    for note in panel.get("annotations", []):
                                        if note["kind"] == "bound_bracket":
                                            old_id = note["chartId"]
                                            note["chartId"] = chart_ids.get(old_id, old_id)
                            elif "panelChartIds" not in board_spec:
                                raise later_version()
                            else:
                                board_spec["panelChartIds"] = [
                                    chart_ids[key] for key in board_spec["panelChartIds"]
                                ]
                            new_board_id = uuid4().hex
                            board_ids[board["id"]] = new_board_id
                            connection.execute(
                                "INSERT INTO research_figure_boards "
                                "(id,project_id,spec_json,created_at) VALUES (?,?,?,?)",
                                (
                                    new_board_id,
                                    project_id,
                                    json.dumps(board_spec),
                                    board["created_at"],
                                ),
                            )
                            if sources_exist:
                                connection.execute(
                                    "INSERT INTO research_figure_artifacts "
                                    "(board_id,svg_sha256,png_sha256,pdf_sha256,scene_json) "
                                    "SELECT ?,svg_sha256,png_sha256,pdf_sha256,scene_json "
                                    "FROM research_figure_artifacts WHERE board_id=?",
                                    (new_board_id, board["id"]),
                                )
                                connection.execute(
                                    "INSERT INTO research_figure_panel_plans "
                                    "(board_id,panel,plan_sha256) "
                                    "SELECT ?,panel,plan_sha256 "
                                    "FROM research_figure_panel_plans WHERE board_id=?",
                                    (new_board_id, board["id"]),
                                )

                            jobs_exist = connection.execute(
                                "SELECT 1 FROM sqlite_master WHERE name='research_figure_jobs'"
                            ).fetchone()
                            job = (
                                connection.execute(
                                    "SELECT * FROM research_figure_jobs WHERE board_id=?",
                                    (board["id"],),
                                ).fetchone()
                                if jobs_exist
                                else None
                            )
                            if job:
                                panels = json.loads(job["panels_json"])
                                for panel in panels:
                                    panel["chartId"] = chart_ids[panel["chartId"]]
                                    panel["revisionId"] = revision_ids.get(
                                        panel["revisionId"], panel["revisionId"]
                                    )
                                completed = job["state"] == "ready"
                                connection.execute(
                                    "INSERT INTO research_figure_jobs "
                                    "(board_id,state,panels_json,error) "
                                    "VALUES (?,?,?,?)",
                                    (
                                        new_board_id,
                                        "ready" if completed else "failed",
                                        json.dumps(panels),
                                        None
                                        if completed
                                        else "Copied layout saved; retry generation.",
                                    ),
                                )

                        reuse_exists = connection.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' "
                            "AND name='research_templates'"
                        ).fetchone()
                        if reuse_exists:
                            for template in connection.execute(
                                "SELECT * FROM research_templates WHERE project_id=?",
                                (source_project_id,),
                            ).fetchall():
                                connection.execute(
                                    "INSERT INTO research_templates "
                                    "(id,project_id,spec_json,created_at) "
                                    "VALUES (?,?,?,?)",
                                    (
                                        uuid4().hex,
                                        project_id,
                                        template["spec_json"],
                                        template["created_at"],
                                    ),
                                )
                            for output in connection.execute(
                                "SELECT * FROM research_outputs WHERE project_id=?",
                                (source_project_id,),
                            ).fetchall():
                                # Keep the frozen archive and its original provenance byte-for-byte.
                                connection.execute(
                                    "INSERT INTO research_outputs "
                                    "(id,project_id,board_id,manifest_json,notes_json,"
                                    "sha256,created_at) "
                                    "VALUES (?,?,?,?,?,?,?)",
                                    (
                                        uuid4().hex,
                                        project_id,
                                        board_ids[output["board_id"]],
                                        output["manifest_json"],
                                        output["notes_json"],
                                        output["sha256"],
                                        output["created_at"],
                                    ),
                                )

    def delete_project(self, project_id: str) -> bool:
        with self._connect() as connection:
            run = connection.execute(
                "SELECT experiment_run_id FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            cursor = connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            if run is not None and run["experiment_run_id"] is not None:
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

    def create_share(
        self,
        *,
        token: str,
        project_id: str,
        owner_user_id: str,
        downloads_enabled: bool,
    ) -> str:
        created_at = iso_now()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE projects
                SET storage_mode = 'saved-cloud', owner_user_id = ?,
                    guest_token_digest = NULL, expires_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (owner_user_id, created_at, project_id),
            )
            connection.execute(
                """
                INSERT INTO shares (
                    token, project_id, downloads_enabled, created_at, description_snapshot
                )
                SELECT ?, id, ?, ?, description FROM projects WHERE id = ?
                """,
                (token, int(downloads_enabled), created_at, project_id),
            )
        return created_at

    def get_share(self, token: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM shares WHERE token = ? AND disabled = 0", (token,)
            ).fetchone()
        return dict(row) if row else None

    def list_shares(self, project_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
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
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE shares SET downloads_enabled = ?
                WHERE token = ? AND project_id = ? AND disabled = 0
                """,
                (int(downloads_enabled), token, project_id),
            )
        return cursor.rowcount == 1

    def revoke_share(self, token: str, project_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE shares SET disabled = 1
                WHERE token = ? AND project_id = ? AND disabled = 0
                """,
                (token, project_id),
            )
        return cursor.rowcount == 1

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
        with self._connect() as connection:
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
        with self._connect() as connection:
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
        with self._connect() as connection:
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
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM figure_snapshots WHERE project_id = ? AND id = ?",
                (project_id, snapshot_id),
            )
            if cursor.rowcount:
                self._touch(connection, project_id)
        return cursor.rowcount == 1

    def get_export(self, export_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM exports WHERE id = ?", (export_id,)).fetchone()
        if row is None:
            return None
        export = dict(row)
        digest = export.pop("payload_sha256")
        export["payload"] = self.artifacts.read(digest) if digest else None
        return export

    def latest_exports(self, project_id: str) -> dict[str, str]:
        self.cleanup_expired()
        with self._connect() as connection:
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

    def latest_auth_challenge(self, email: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM auth_challenges
                WHERE email = ? ORDER BY created_at DESC LIMIT 1
                """,
                (email,),
            ).fetchone()
        return dict(row) if row else None

    def create_auth_challenge(
        self,
        *,
        challenge_id: str,
        email: str,
        salt: str,
        code_digest: str,
        expires_at: str,
        resend_at: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO auth_challenges (
                    id, email, salt, code_digest, expires_at, resend_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    challenge_id,
                    email,
                    salt,
                    code_digest,
                    expires_at,
                    resend_at,
                    iso_now(),
                ),
            )

    def get_auth_challenge(self, challenge_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM auth_challenges WHERE id = ?", (challenge_id,)
            ).fetchone()
        return dict(row) if row else None

    def increment_auth_challenge_attempts(self, challenge_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE auth_challenges
                SET failed_attempts = failed_attempts + 1
                WHERE id = ?
                """,
                (challenge_id,),
            )

    def delete_auth_challenge(self, challenge_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM auth_challenges WHERE id = ?", (challenge_id,))

    def create_auth_session(
        self,
        *,
        token_digest: str,
        user_id: str,
        email: str,
        expires_at: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO auth_sessions (
                    token_digest, user_id, email, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (token_digest, user_id, email, expires_at, iso_now()),
            )

    def get_auth_session(self, token_digest: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM auth_sessions WHERE token_digest = ?", (token_digest,)
            ).fetchone()
        return dict(row) if row else None

    def delete_auth_session(self, token_digest: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM auth_sessions WHERE token_digest = ?", (token_digest,))
