"""Files of a quick plot: made, cancelled, downloaded, and the ones kept with a project."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi import Path as ApiPath
from pydantic import ValidationError

from .cancellation import (
    OPERATION_ID_PATTERN,
    Cancelled,
    CancelResponse,
    CancelToken,
    ExportOperations,
    OperationInUse,
)
from .classic_chart_render import render_chart
from .http_access import (
    API_PREFIX,
    ApiProblem,
    CurrentSettings,
    GuestCookie,
    IdempotencyKey,
    OptionalUser,
    guest_digest,
    project_store,
    require_imported_project,
    require_project_access,
)
from .http_answers import attachment, export_response, model_json
from .models import (
    ChartRequest,
    ChartSpec,
    ExperimentContext,
    ExportJob,
    FigureSnapshotList,
    FigureSnapshotSummary,
)
from .persistence.contracts import Exports
from .persistence.sqlite import SqliteProjectStore
from .processing import ProcessingError, formula_free
from .repository import ProjectRepository
from .research_tiff import tiff_resolution

router = APIRouter()
Store = Annotated[Exports, Depends(project_store)]


@contextmanager
def export_rendering(
    operations: ExportOperations, project_id: str, operation_id: str | None
) -> Iterator[CancelToken | None]:
    try:
        with operations.track(project_id, operation_id) as token:
            yield token
    except Cancelled as exc:
        raise ApiProblem(409, "export-cancelled", "Export cancelled.") from exc
    except OperationInUse as exc:
        raise ApiProblem(409, "export-operation-in-use", "Use a new export operation ID.") from exc


def render_export(
    repository: Exports,
    project_id: str,
    chart: ChartSpec,
    provenance: dict[str, Any] | None,
    token: CancelToken | None,
    *,
    resolution: int | None = None,
) -> bytes:
    try:
        frame = repository.load_chart_dataframe(project_id)
        return render_chart(
            frame, chart, provenance=provenance, tiff_dpi=resolution, cancellation=token
        )
    except ProcessingError as exc:
        raise ApiProblem(422, exc.code, str(exc), exc.params) from exc
    except ValidationError as exc:
        raise ApiProblem(422, "invalid-chart", str(exc)) from exc


@router.post(f"{API_PREFIX}/projects/{{project_id}}/exports/operations/{{operation_id}}/cancel")
def cancel_export(
    project_id: str,
    user: OptionalUser,
    repository: Store,
    request: Request,
    operation_id: str = ApiPath(pattern=OPERATION_ID_PATTERN),
    guest_token: GuestCookie = None,
) -> CancelResponse:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return {"status": request.app.state.export_operations.cancel(project_id, operation_id)}


@router.post(f"{API_PREFIX}/projects/{{project_id}}/exports/tiff")
def download_tiff(
    project_id: str,
    body: ChartRequest,
    user: OptionalUser,
    repository: Store,
    request: Request,
    dpi: str = "600",
    guest_token: GuestCookie = None,
    operation_id: Annotated[
        str | None, Header(alias="X-Export-Operation", pattern=OPERATION_ID_PATTERN)
    ] = None,
) -> Response:
    project = require_imported_project(repository, project_id, user, guest_token)
    resolution = tiff_resolution(dpi)
    with export_rendering(request.app.state.export_operations, project_id, operation_id) as token:
        payload = render_export(
            repository,
            project_id,
            body.chart,
            project.get("experiment"),
            token,
            resolution=resolution,
        )
    return Response(
        payload,
        media_type="image/tiff",
        headers={
            "Content-Disposition": 'attachment; filename="chart.tiff"',
            "Cache-Control": "private, no-store",
        },
    )


@router.post(
    f"{API_PREFIX}/projects/{{project_id}}/exports",
    response_model=ExportJob,
)
def create_export(
    project_id: str,
    body: ChartRequest,
    user: OptionalUser,
    repository: Store,
    request: Request,
    guest_token: GuestCookie = None,
    idempotency_key: IdempotencyKey = None,
    operation_id: Annotated[
        str | None, Header(alias="X-Export-Operation", pattern=OPERATION_ID_PATTERN)
    ] = None,
) -> ExportJob:
    project = require_imported_project(repository, project_id, user, guest_token)
    with export_rendering(request.app.state.export_operations, project_id, operation_id) as token:
        payload = render_export(
            repository, project_id, body.chart, project.get("experiment"), token
        )
        if token is not None:
            token.finish()
        export = repository.create_publication_export(
            project_id=project_id,
            expected_revision_id=project.get("current_revision_id"),
            chart=model_json(body.chart),
            payload=payload,
            owner_user_id=user["id"] if user else None,
            guest_token_digest=guest_digest(guest_token) if guest_token else None,
            idempotency_key=idempotency_key,
        )
    return ExportJob(
        id=export["id"],
        project_id=project_id,
        status=export["status"],
        download_url=(
            f"{API_PREFIX}/exports/{export['id']}/download" if export["status"] == "ready" else None
        ),
        expires_at=export["expires_at"],
        message=export["message"],
        experiment=(
            ExperimentContext.model_validate(project["experiment"])
            if project.get("experiment")
            else None
        ),
    )


@router.get(f"{API_PREFIX}/exports/{{export_id}}/download")
def download_export(
    export_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> Response:
    metadata = repository.get_export_metadata(export_id)
    if metadata is None:
        raise ApiProblem(404, "export-not-found", "This export does not exist or has expired.")
    require_project_access(repository, metadata["project_id"], user, guest_token)
    export = repository.get_export(export_id)
    if export is None:
        raise ApiProblem(404, "export-not-found", "This export does not exist or has expired.")
    return export_response(export)


@router.get(f"{API_PREFIX}/projects/{{project_id}}/exports/cleaned-data.csv")
def download_cleaned_data(
    project_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> Response:
    project = require_imported_project(repository, project_id, user, guest_token)
    cleaned = repository.load_cleaned_dataframe(project_id)
    payload = formula_free(cleaned).to_csv(index=False).encode("utf-8-sig")
    title = str(project["title"])
    filename = f"{title}-cleaned.csv"
    return Response(
        content=payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": attachment(filename)},
    )


def require_local_gallery(
    repository: Exports,
) -> tuple[SqliteProjectStore, ProjectRepository]:
    if not isinstance(repository, SqliteProjectStore) or not repository.local_profile:
        raise ApiProblem(
            404,
            "local-gallery-unavailable",
            "Local figure history is unavailable.",
        )
    return repository, repository.repository


@router.get(
    f"{API_PREFIX}/projects/{{project_id}}/figures",
    response_model=FigureSnapshotList,
)
def list_local_figures(
    project_id: str,
    user: OptionalUser,
    repository: Store,
    settings: CurrentSettings,
    guest_token: GuestCookie = None,
) -> FigureSnapshotList:
    _, local_repository = require_local_gallery(repository)
    require_project_access(repository, project_id, user, guest_token, ready=True)
    rows = local_repository.list_figure_snapshots(project_id)
    root = (
        f"{settings.public_web_url.rstrip('/')}{API_PREFIX}"
        f"/projects/{quote(project_id, safe='')}/figures"
    )
    snapshots = [
        FigureSnapshotSummary(
            id=row["id"],
            project_id=project_id,
            title=row["title"],
            format=row["format"],
            sha256=row["sha256"],
            byte_size=row["byte_size"],
            created_at=row["created_at"],
            thumbnail_url=(
                f"{root}/{quote(row['id'], safe='')}/preview?thumbnail=true"
                if row["format"] == "png" and row["has_thumbnail"]
                else None
            ),
            preview_url=(
                f"{root}/{quote(row['id'], safe='')}/preview"
                if row["format"] in {"png", "svg"}
                else None
            ),
            download_url=f"{root}/{quote(row['id'], safe='')}/download",
        )
        for row in rows
    ]
    return FigureSnapshotList(
        project_id=project_id,
        snapshots=snapshots,
        total_bytes=sum(snapshot.byte_size for snapshot in snapshots),
    )


@router.get(f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}/preview")
def preview_local_figure(
    project_id: str,
    snapshot_id: str,
    user: OptionalUser,
    repository: Store,
    thumbnail: bool = False,
    guest_token: GuestCookie = None,
) -> Response:
    _, local_repository = require_local_gallery(repository)
    require_project_access(repository, project_id, user, guest_token, ready=True)
    snapshot = local_repository.get_figure_snapshot(project_id, snapshot_id)
    if snapshot is None:
        raise ApiProblem(404, "figure-not-found", "This saved figure does not exist.")
    if snapshot["format"] == "pdf":
        raise ApiProblem(
            415,
            "figure-preview-unavailable",
            "PDF figures are available to download.",
        )
    payload = snapshot["payload"]
    if thumbnail and snapshot["thumbnail_png"]:
        payload = snapshot["thumbnail_png"]
    media_type = "image/png" if thumbnail or snapshot["format"] == "png" else "image/svg+xml"
    return Response(
        content=bytes(payload),
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}/download")
def download_local_figure(
    project_id: str,
    snapshot_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> Response:
    _, local_repository = require_local_gallery(repository)
    require_project_access(repository, project_id, user, guest_token, ready=True)
    snapshot = local_repository.get_figure_snapshot(project_id, snapshot_id)
    if snapshot is None:
        raise ApiProblem(404, "figure-not-found", "This saved figure does not exist.")
    media_type = {
        "png": "image/png",
        "svg": "image/svg+xml",
        "pdf": "application/pdf",
    }[snapshot["format"]]
    return Response(
        content=bytes(snapshot["payload"]),
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": attachment(f"{snapshot['title']}.{snapshot['format']}"),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete(
    f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}",
    status_code=204,
)
def delete_local_figure(
    project_id: str,
    snapshot_id: str,
    user: OptionalUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> Response:
    _, local_repository = require_local_gallery(repository)
    require_project_access(repository, project_id, user, guest_token, ready=True)
    if not local_repository.delete_figure_snapshot(project_id, snapshot_id):
        raise ApiProblem(404, "figure-not-found", "This saved figure does not exist.")
    return Response(status_code=204)
