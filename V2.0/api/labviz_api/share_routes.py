"""A chart shown to others by a link."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response

from .http_access import (
    API_PREFIX,
    ApiProblem,
    CurrentSettings,
    GuestCookie,
    RequiredUser,
    guest_digest,
    project_store,
    require_imported_project,
    require_project_access,
)
from .http_answers import export_response
from .models import (
    ChartAnalysis,
    ChartSpec,
    CreateShareRequest,
    DataPreview,
    SharedChart,
    SharedDownloads,
    ShareLink,
    UpdateShareRequest,
)
from .persistence.contracts import Shares
from .processing import analyze_chart, build_preview, classic_plan

router = APIRouter()
Store = Annotated[Shares, Depends(project_store)]


def shared_preview(preview: DataPreview, chart: ChartSpec) -> DataPreview:
    fields = {chart.x_axis.field, chart.y_axis.field}
    fields.update(item.field for item in chart.series)
    if chart.uncertainty.error_field:
        fields.add(chart.uncertainty.error_field)
    if chart.secondary_y_axis.field:
        fields.add(chart.secondary_y_axis.field)
    columns = [column for column in preview.columns if column.field in fields]
    rows = [
        {key: value for key, value in row.items() if key == "rowId" or key in fields}
        for row in preview.rows
    ]
    return DataPreview(
        project_id=preview.project_id,
        columns=columns,
        rows=rows,
        total_rows=preview.total_rows,
        sampled=preview.sampled,
        sample_strategy=preview.sample_strategy,
    )


@router.post(f"{API_PREFIX}/projects/{{project_id}}/shares", response_model=ShareLink)
def create_share(
    project_id: str,
    body: CreateShareRequest,
    user: RequiredUser,
    repository: Store,
    settings: CurrentSettings,
    guest_token: GuestCookie = None,
) -> ShareLink:
    project = require_imported_project(repository, project_id, user, guest_token)
    if project["storage_mode"] != "saved-cloud":
        repository.save_project(
            project_id,
            user["id"],
            guest_token_digest=guest_digest(guest_token) if guest_token else None,
        )
    share = repository.create_share(
        project_id=project_id,
        owner_user_id=user["id"],
        downloads_enabled=body.downloads_enabled,
    )
    return ShareLink(
        token=share["token"],
        url=f"{settings.public_web_url}/share/{share['token']}",
        downloads_enabled=share["downloads_enabled"],
        created_at=share["created_at"],
    )


@router.patch(
    f"{API_PREFIX}/projects/{{project_id}}/shares/{{token}}",
    response_model=ShareLink,
)
def update_share(
    project_id: str,
    token: str,
    body: UpdateShareRequest,
    user: RequiredUser,
    repository: Store,
    settings: CurrentSettings,
    guest_token: GuestCookie = None,
) -> ShareLink:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    share = repository.update_share(
        token=token,
        project_id=project_id,
        owner_user_id=user["id"],
        downloads_enabled=body.downloads_enabled,
    )
    if share is None:
        raise ApiProblem(404, "share-not-found", "This shared chart is unavailable.")
    return ShareLink(
        token=share["token"],
        url=f"{settings.public_web_url}/share/{share['token']}",
        downloads_enabled=share["downloads_enabled"],
        created_at=share["created_at"],
    )


@router.delete(
    f"{API_PREFIX}/projects/{{project_id}}/shares/{{token}}",
    status_code=204,
)
def revoke_share(
    project_id: str,
    token: str,
    user: RequiredUser,
    repository: Store,
    guest_token: GuestCookie = None,
) -> Response:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    if not repository.revoke_share(
        token=token,
        project_id=project_id,
        owner_user_id=user["id"],
    ):
        raise ApiProblem(404, "share-not-found", "This shared chart is unavailable.")
    return Response(status_code=204)


@router.get(f"{API_PREFIX}/shares/{{token}}", response_model=SharedChart)
def get_shared_chart(
    token: str,
    response: Response,
    repository: Store,
) -> SharedChart:
    shared = repository.get_shared_project(token)
    if shared is None:
        raise ApiProblem(404, "share-not-found", "This shared chart is unavailable.")
    context, frame = shared
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    downloads = SharedDownloads()
    if bool(context["downloads_enabled"]):
        formats = set(context["download_formats"])
        downloads = SharedDownloads(
            png=(f"{API_PREFIX}/shares/{token}/downloads/png" if "png" in formats else None),
            svg=(f"{API_PREFIX}/shares/{token}/downloads/svg" if "svg" in formats else None),
            pdf=(f"{API_PREFIX}/shares/{token}/downloads/pdf" if "pdf" in formats else None),
        )
    chart = ChartSpec.model_validate(context["chart"])
    derived = analyze_chart(frame, chart)
    preview = DataPreview.model_validate(build_preview(context["project_id"], frame))
    return SharedChart(
        token=token,
        title=context["title"],
        description=context["description"],
        updated_at=context["updated_at"],
        chart=chart,
        preview=shared_preview(preview, chart),
        analysis=ChartAnalysis(
            project_id=context["project_id"],
            series=derived["series"],
            preview=derived["preview"],
            recommendations=derived["recommendations"],
            plan=classic_plan(frame, chart, derived, detail="preview"),
        ),
        downloads=downloads,
    )


@router.get(f"{API_PREFIX}/shares/{{token}}/downloads/{{format_name}}")
def download_shared_export(
    token: str,
    format_name: str,
    repository: Store,
) -> Response:
    if format_name not in {"png", "svg", "pdf"}:
        raise ApiProblem(404, "export-not-found", "This shared export is unavailable.")
    shared_export = repository.get_shared_export(token, format_name)
    if shared_export is None:
        raise ApiProblem(404, "share-not-found", "This shared chart is unavailable.")
    if not bool(shared_export["downloads_enabled"]):
        raise ApiProblem(
            403,
            "share-download-disabled",
            "Downloads are disabled by the creator.",
        )
    export = shared_export["export"]
    if export is None:
        raise ApiProblem(404, "export-not-found", "This shared export is unavailable.")
    result = export_response(export)
    result.headers["Referrer-Policy"] = "no-referrer"
    result.headers["Cache-Control"] = "no-store"
    return result
