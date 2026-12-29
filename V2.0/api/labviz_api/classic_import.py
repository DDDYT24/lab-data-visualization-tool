"""Reading an uploaded file into a project of quick plot, after the answer was given."""

from __future__ import annotations

import logging

from .config import Settings
from .http_access import LOCAL_USER_ID
from .http_answers import model_json
from .models import SourceFile
from .persistence.contracts import NewProjects
from .persistence.sqlite import SqliteProjectStore
from .persistence_types import STORAGE_FULL_MESSAGE, storage_full
from .processing import (
    ProcessingError,
    build_preview,
    build_quality_report,
    default_chart_spec,
    load_dataframe,
    validate_upload,
)
from .sample_catalog import sample_run_field
from .scientific_imports import prefetch

LOGGER = logging.getLogger(__name__)


def import_file(
    repository: NewProjects,
    settings: Settings,
    project_id: str,
    job_id: str,
    payload: bytes,
    filename: str,
    media_type: str,
    requested_sheet_name: str | None = None,
    header_row: int = 1,
    preferred_chart_type: str | None = None,
    save_local: bool = False,
    sample_slug: str | None = None,
) -> None:
    try:
        repository.update_job(
            job_id,
            stage="uploading",
            progress=15,
            message="The upload is complete. Preparing the file.",
        )
        validate_upload(payload, filename, settings.max_upload_bytes)
        repository.update_job(
            job_id,
            stage="parsing",
            progress=45,
            message="Reading the table and identifying columns.",
        )
        frame, sheet_name, available_sheets, resolved_header_row = load_dataframe(
            payload,
            filename,
            requested_sheet_name=requested_sheet_name,
            header_row=header_row,
        )
        repository.update_job(
            job_id,
            stage="profiling",
            progress=75,
            message="Checking data quality and preparing a safe preview.",
        )
        source = SourceFile(
            name=filename,
            size=len(payload),
            media_type=media_type,
            sheet_name=sheet_name,
            available_sheets=available_sheets,
            header_row=resolved_header_row,
        )
        run_field = sample_run_field(frame, sample_slug)
        preview = build_preview(project_id, frame)
        quality = build_quality_report(project_id, frame)
        chart = default_chart_spec(frame, preferred_chart_type)
        if run_field is not None:
            chart["groupField"] = run_field
        repository.complete_project(
            project_id=project_id,
            source=model_json(source),
            frame=frame,
            preview=preview,
            quality=quality,
            chart=chart,
        )
        prefetch()
        message = "Your data is ready to inspect."
        if save_local:
            if not isinstance(repository, SqliteProjectStore):
                raise RuntimeError("Local projects require SQLite persistence.")
            repository.save_local_project(project_id, LOCAL_USER_ID, ready=(job_id, message, None))
        else:
            repository.update_job(job_id, stage="ready", progress=100, message=message)
    except ProcessingError as exc:
        LOGGER.warning("An upload was refused: %s", exc.code, extra={"problem": exc.code})
        repository.update_job(
            job_id,
            stage="failed",
            progress=100,
            message=str(exc),
            error_code=exc.code,
            error_params=exc.params,
        )
    except Exception as exc:
        LOGGER.exception("Unexpected processing failure for project %s", project_id)
        full = storage_full(exc)
        repository.update_job(
            job_id,
            stage="failed",
            progress=100,
            message=STORAGE_FULL_MESSAGE if full else "LabViz could not process this file safely.",
            error_code="storage-full" if full else "processing-failed",
        )
