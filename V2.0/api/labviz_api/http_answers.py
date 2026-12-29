"""What several routes answer with: a project, its job, and a file to keep."""

from __future__ import annotations

from typing import Any, Final, Literal, cast
from urllib.parse import quote

from fastapi import Response

from .http_access import LOCAL_USER_ID
from .local_projects.rows import TABLE_MODE
from .models import ExperimentContext, ProcessingJob, ProjectSession, SourceFile
from .persistence.contracts import ProjectReader

LOCAL_STORAGE_CONTRACT_VERSION: Final[Literal["local-storage-v1"]] = "local-storage-v1"


def model_json(value: Any) -> dict[str, Any]:
    return cast(dict[str, Any], value.model_dump(mode="json", by_alias=True))


def job_of(row: dict[str, Any]) -> ProcessingJob:
    return ProcessingJob(
        id=row["id"],
        project_id=row["project_id"],
        stage=row["stage"],
        progress=row["progress"],
        message=row["message"],
        error_code=row["error_code"],
        error_params=row["error_params"],
    )


def project_session(repository: ProjectReader, project: dict[str, Any]) -> ProjectSession:
    job_row = repository.get_job_for_project(project["id"])
    local_profile = bool(getattr(repository, "local_profile", False))
    storage_mode = project["storage_mode"]
    if local_profile:
        if storage_mode == "temporary-cloud":
            storage_mode = "temporary-local"
        elif storage_mode == "local" or (
            storage_mode in {"saved-cloud", TABLE_MODE}
            and project.get("owner_user_id") == LOCAL_USER_ID
        ):
            storage_mode = "saved-local"
    if storage_mode == TABLE_MODE:
        storage_mode = "saved-cloud"
    return ProjectSession(
        project_id=project["id"],
        title=project["title"],
        storage_mode=storage_mode,
        storage_contract_version=(LOCAL_STORAGE_CONTRACT_VERSION if local_profile else None),
        description=project.get("description", ""),
        current_revision_id=project.get("current_revision_id"),
        source=SourceFile.model_validate_json(project["source_json"]),
        job=job_of(job_row) if job_row else None,
        expires_at=project["expires_at"],
        experiment=(
            ExperimentContext.model_validate(project["experiment"])
            if project.get("experiment")
            else None
        ),
    )


def export_response(export: dict[str, Any]) -> Response:
    formats = {
        "png": ("image/png", "png"),
        "svg": ("image/svg+xml", "svg"),
        "pdf": ("application/pdf", "pdf"),
    }
    media_type, extension = formats[export["format"]]
    headers = {"Content-Disposition": f'attachment; filename="labviz-{export["id"]}.{extension}"'}
    experiment = export.get("experiment")
    if experiment:
        headers["X-LabViz-Experiment-Id"] = str(experiment["experimentId"])
        headers["X-LabViz-Experiment-Run-Id"] = str(experiment["experimentRunId"])
    return Response(
        content=bytes(export["payload"]),
        media_type=media_type,
        headers=headers,
    )


def attachment(filename: str) -> str:
    ascii_name = "".join(
        character
        if character.isascii() and (character.isalnum() or character in {"-", "_", "."})
        else "-"
        for character in filename
    )
    ascii_name = "-".join(part for part in ascii_name.split("-") if part) or "labviz.csv"
    encoded_name = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded_name}"
