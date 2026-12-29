"""The import job of a project, from the upload to the finished data."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from labviz_api.artifacts import MEDIA_TYPES, remember
from labviz_api.local_schema import connect
from labviz_api.persistence_types import ProjectCreation, storage_full

from .rows import (
    DELETED,
    error_text,
    expires_in,
    iso_at,
    iso_now,
    job_row,
    utc_now,
)
from .store import LocalStore

if TYPE_CHECKING:
    from labviz_api.parquet import ParquetArtifact


class LocalJobs(LocalStore):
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
        with connect(self.database_path) as connection:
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
                            "SELECT id FROM projects WHERE id = ? AND storage_mode NOT LIKE ?",
                            (existing["project_id"], f"{DELETED}%"),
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
        with connect(self.database_path) as connection:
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
        with connect(self.database_path) as connection:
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

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with connect(self.database_path) as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._with_failure(row)

    def get_job_for_project(self, project_id: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with connect(self.database_path) as connection:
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
        with connect(self.database_path) as connection:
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
