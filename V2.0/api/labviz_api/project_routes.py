"""A project: opened, named, copied, deleted, restored, and listed."""

from __future__ import annotations

from typing import Annotated
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, Depends, Response

from .http_access import (
    API_PREFIX,
    ApiProblem,
    CurrentSettings,
    GuestCookie,
    IdempotencyKey,
    OptionalUser,
    RequiredUser,
    guest_digest,
    project_store,
    require_project,
    require_project_access,
    without_file,
)
from .http_answers import LOCAL_STORAGE_CONTRACT_VERSION, job_of, project_session
from .local_projects.rows import TABLE_MODE
from .models import (
    ChartSpec,
    CleaningDecision,
    ExperimentContext,
    ProcessingJob,
    ProjectDescriptionResponse,
    ProjectList,
    ProjectSession,
    ProjectSummary,
    ProjectView,
    ProjectWorkspace,
    RenameProjectRequest,
    ShareSummary,
    SourceFile,
    UpdateProjectDescriptionRequest,
)
from .persistence.contracts import KeptProjects
from .persistence.sqlite import SqliteProjectStore
from .refusals import PreparationError
from .research_figure_store import drawings_by_kind, newest_drawings
from .research_work import Work
from .scientific_imports import prefetch

#: Wide enough for a card at twice the screen's density.
THUMBNAIL_WIDTH = 480
router = APIRouter()
Store = Annotated[KeptProjects, Depends(project_store)]


@router.get(f"{API_PREFIX}/projects/{{project_id}}", response_model=ProjectSession)
def get_project(
    project_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> ProjectSession:
    project = require_project_access(repository, project_id, user, guest_token)
    prefetch()
    return project_session(repository, project)


@router.get(f"{API_PREFIX}/jobs/{{job_id}}", response_model=ProcessingJob)
def get_job(
    job_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> ProcessingJob:
    row = repository.get_job(job_id)
    if row is None:
        raise ApiProblem(404, "job-not-found", "This processing job does not exist or expired.")
    require_project_access(repository, row["project_id"], user, guest_token)
    return job_of(row)


@router.post(f"{API_PREFIX}/projects/{{project_id}}/save", response_model=ProjectSession)
def save_project_to_cloud(
    project_id: str,
    user: RequiredUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> ProjectSession:
    project = require_project_access(repository, project_id, user, guest_token, ready=True)
    if project["owner_user_id"] and project["owner_user_id"] != user["id"]:
        raise ApiProblem(403, "project-access-denied", "This project belongs to another user.")
    repository.save_project(
        project_id,
        user["id"],
        guest_token_digest=guest_digest(guest_token) if guest_token else None,
    )
    saved = require_project_access(repository, project_id, user, guest_token, ready=True)
    return project_session(repository, saved)


@router.patch(
    f"{API_PREFIX}/projects/{{project_id}}/description",
    response_model=ProjectDescriptionResponse,
)
def update_project_description(
    project_id: str,
    body: UpdateProjectDescriptionRequest,
    user: RequiredUser,
    repository: Store,
) -> ProjectDescriptionResponse:
    project = require_project_access(repository, project_id, user, None, ready=True)
    if project["storage_mode"] not in {"saved-cloud", TABLE_MODE}:
        raise ApiProblem(
            409,
            "project-must-be-saved",
            "Save this project before editing its description.",
        )
    updated = repository.update_project_description(
        project_id=project_id,
        owner_user_id=user["id"],
        description=body.description,
        expected_revision_id=body.expected_revision_id.hex,
    )
    return ProjectDescriptionResponse.model_validate(updated)


@router.patch(f"{API_PREFIX}/projects/{{project_id}}/title", response_model=ProjectSession)
def rename_project(
    project_id: str,
    body: RenameProjectRequest,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> ProjectSession:
    """Name a project without a file. An imported one takes the title of its quick plot."""
    project = require_project_access(repository, project_id, user, guest_token, ready=True)
    if not without_file(project):
        raise PreparationError(
            "project-title-of-chart", "This project is named by the title of its quick plot."
        )
    # Only the local store holds projects without a file.
    assert isinstance(repository, SqliteProjectStore)
    repository.repository.rename_project(project_id, body.title)
    return project_session(repository, require_project(repository, project_id))


@router.post(
    f"{API_PREFIX}/projects/{{project_id}}/duplicate",
    response_model=ProjectSession,
)
def duplicate_project(
    project_id: str,
    user: RequiredUser,
    repository: Store,
    guest_token: GuestCookie = None,
    idempotency_key: IdempotencyKey = None,
) -> ProjectSession:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    copy_id = uuid4().hex
    copy_id = repository.duplicate_project(
        source_project_id=project_id,
        project_id=copy_id,
        job_id=uuid4().hex,
        owner_user_id=user["id"],
        guest_token_digest=guest_digest(guest_token) if guest_token else None,
        idempotency_key=idempotency_key,
    )
    return project_session(
        repository,
        require_project_access(repository, copy_id, user, guest_token, ready=True),
    )


@router.delete(f"{API_PREFIX}/projects/{{project_id}}", status_code=204)
def delete_project(
    project_id: str,
    user: RequiredUser,
    repository: Store,
    work: Work,
    guest_token: GuestCookie = None,
) -> Response:
    require_project_access(repository, project_id, user, guest_token)
    repository.delete_project(
        project_id,
        owner_user_id=user["id"],
        guest_token_digest=guest_digest(guest_token) if guest_token else None,
    )
    if work.figures is not None:
        work.figures.clear_project(project_id)
    return Response(status_code=204)


@router.post(
    f"{API_PREFIX}/projects/{{project_id}}/restore",
    response_model=ProjectSession,
)
def restore_deleted_project(
    project_id: str,
    user: RequiredUser,
    repository: Store,
) -> ProjectSession:
    repository.restore_deleted_project(project_id, user["id"])
    restored = require_project_access(repository, project_id, user, None, ready=True)
    return project_session(repository, restored)


@router.post(
    f"{API_PREFIX}/projects/{{project_id}}/revisions/{{revision_number}}/restore",
    response_model=ProjectSession,
)
def restore_project_revision(
    project_id: str,
    revision_number: int,
    user: RequiredUser,
    repository: Store,
) -> ProjectSession:
    repository.restore_project_revision(project_id, revision_number, user["id"])
    restored = require_project_access(repository, project_id, user, None, ready=True)
    return project_session(repository, restored)


@router.get(
    f"{API_PREFIX}/projects/{{project_id}}/workspace",
    response_model=ProjectWorkspace,
)
def get_project_workspace(
    project_id: str,
    user: OptionalUser,
    repository: Store,
    settings: CurrentSettings,
    guest_token: GuestCookie = None,
) -> ProjectWorkspace:
    project = require_project_access(repository, project_id, user, guest_token, ready=True)
    workspace = repository.get_workspace(project_id)
    shares = [
        ShareSummary(
            token=row["token"],
            url=f"{settings.public_web_url}/share/{row['token']}",
            downloads_enabled=bool(row["downloads_enabled"]),
            created_at=row["created_at"],
        )
        for row in workspace["shares"]
    ]
    return ProjectWorkspace(
        session=project_session(repository, project),
        preview=workspace["preview"],
        quality=workspace["quality"],
        decisions=[CleaningDecision.model_validate(item) for item in workspace["decisions"]],
        chart=workspace["chart"],
        shares=shares,
    )


@router.get(f"{API_PREFIX}/projects", response_model=ProjectList)
def list_projects(
    user: OptionalUser,
    repository: Store,
    work: Work,
    settings: CurrentSettings,
) -> ProjectList:
    projects = []
    rows = repository.list_projects(user["id"] if user else None)
    local = bool(getattr(repository, "local_profile", False))
    drawings = newest_drawings(work.available()) if local and rows else {}
    kinds = drawings_by_kind(work.available()) if local and rows else {}
    root = f"{settings.public_web_url.rstrip('/')}{API_PREFIX}/projects"
    for row in rows:
        source = SourceFile.model_validate_json(row["source_json"])
        home = f"{root}/{quote(row['id'], safe='')}"
        view: ProjectView | None = None if source.kind == "file" else "data"
        thumbnail = None
        drawing = drawings.get(row["id"])
        if drawing and drawing["created_at"] > (row.get("thumbnail_created_at") or ""):
            view = "analysis" if drawing["view"] == "analysis" else "figures"
            place = "charts" if view == "analysis" else "figure-boards"
            thumbnail = (
                f"{home}/research/{place}/{drawing['id']}/artifact/png"
                f"?preview=true&previewWidth={THUMBNAIL_WIDTH}"
            )
        elif local and row.get("thumbnail_snapshot_id"):
            snapshot = quote(row["thumbnail_snapshot_id"], safe="")
            thumbnail = f"{home}/figures/{snapshot}/preview?thumbnail=true"
        projects.append(
            ProjectSummary(
                id=row["id"],
                title=row["title"],
                source_name=source.name,
                source_kind=source.kind,
                chart_type=(
                    ChartSpec.model_validate_json(row["chart_json"]).type
                    if source.kind == "file"
                    else None
                ),
                view=view,
                updated_at=row["updated_at"],
                storage_mode=(
                    "saved-local"
                    if local and row["storage_mode"] in {"saved-cloud", "local", TABLE_MODE}
                    else "saved-cloud"
                    if row["storage_mode"] == TABLE_MODE
                    else row["storage_mode"]
                ),
                thumbnail_url=thumbnail,
                drawing_count=sum(kinds.get(row["id"], {}).values()),
                chart_kinds=sorted(filter(None, kinds.get(row["id"], {}))),
                figure_snapshot_count=int(row.get("figure_snapshot_count") or 0),
                figure_storage_bytes=int(row.get("figure_storage_bytes") or 0),
                experiment=(
                    ExperimentContext.model_validate(row["experiment"])
                    if row.get("experiment")
                    else None
                ),
            )
        )
    # The start screen is up; the libraries load before a project is picked.
    prefetch()
    return ProjectList(
        projects=projects,
        storage_contract_version=LOCAL_STORAGE_CONTRACT_VERSION if local else None,
    )


@router.delete(f"{API_PREFIX}/recovery/projects/{{project_id}}", status_code=204)
def purge_deleted_project(
    project_id: str, user: RequiredUser, repository: Store, work: Work
) -> Response:
    """Remove a deleted project for good before its time."""
    repository.purge_deleted_project(project_id, user["id"])
    if work.figures is not None:
        work.figures.clear_project(project_id)
    return Response(status_code=204)


@router.get(f"{API_PREFIX}/recovery/projects", response_model=ProjectList)
def list_deleted_projects(
    user: RequiredUser,
    repository: Store,
) -> ProjectList:
    projects = []
    for row in repository.list_deleted_projects(user["id"]):
        source = SourceFile.model_validate_json(row["source_json"])
        projects.append(
            ProjectSummary(
                id=row["id"],
                title=row["title"],
                source_name=source.name,
                source_kind=source.kind,
                chart_type=(
                    ChartSpec.model_validate_json(row["chart_json"]).type
                    if source.kind == "file"
                    else None
                ),
                updated_at=row["updated_at"],
                storage_mode=(
                    "saved-local" if getattr(repository, "local_profile", False) else "saved-cloud"
                ),
                purge_after=row["purge_after"],
                experiment=(
                    ExperimentContext.model_validate(row["experiment"])
                    if row.get("experiment")
                    else None
                ),
            )
        )
    return ProjectList(projects=projects)
