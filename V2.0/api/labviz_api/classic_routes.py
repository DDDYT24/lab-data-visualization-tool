"""Quick plot: an imported file, its quality, its cleaning and its chart."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Request, Response, UploadFile
from pydantic import ValidationError

from .classic_import import import_file
from .http_access import (
    API_PREFIX,
    ApiProblem,
    CurrentSettings,
    GuestCookie,
    IdempotencyKey,
    OptionalUser,
    guest_digest,
    new_guest_token,
    project_store,
    require_imported_project,
    require_project,
    set_guest_cookie,
)
from .http_answers import model_json, project_session
from .models import (
    ChartAnalysis,
    ChartRequest,
    CleaningDecision,
    CleaningDecisionsRequest,
    CleaningDecisionsResponse,
    DataPreview,
    ExperimentInput,
    ProjectSession,
    QualityReport,
    QualityRulesRequest,
    SampleCatalogResponse,
    SavedChartResponse,
    SourceFile,
)
from .persistence.contracts import NewProjects, QuickPlots
from .processing import (
    ProcessingError,
    build_quality_report,
    classic_plan,
    sample_csv_bytes,
    validate_upload,
)
from .sample_catalog import SampleCatalogError, catalog_response, sample_payload
from .scientific_imports import prefetch

router = APIRouter()
Plots = Annotated[QuickPlots, Depends(project_store)]
Projects = Annotated[NewProjects, Depends(project_store)]


def upload_request_sha256(
    *,
    payload: bytes,
    filename: str,
    media_type: str,
    sheet_name: str | None,
    header_row: int,
    experiment: dict[str, Any] | None = None,
) -> str:
    document = {
        "apiContractVersion": "api-v1",
        "filename": filename,
        "mediaType": media_type,
        "sheetName": sheet_name,
        "headerRow": header_row,
        "experiment": experiment,
        "payloadSha256": hashlib.sha256(payload).hexdigest(),
    }
    canonical = json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def experiment_of(
    *,
    filename: str,
    title: str | None,
    run_label: str | None,
    replicate_id: str | None,
    batch_id: str | None,
) -> ExperimentInput | None:
    values = {
        "title": (title or "").strip(),
        "runLabel": (run_label or "").strip(),
        "replicateId": (replicate_id or "").strip() or None,
        "batchId": (batch_id or "").strip() or None,
    }
    if not values["title"]:
        if any(values[key] for key in ("runLabel", "replicateId", "batchId")):
            raise ApiProblem(
                422,
                "experiment-title-required",
                "An experiment name is required when run, replicate, or batch metadata is set.",
            )
        return None
    values["runLabel"] = values["runLabel"] or Path(filename).stem or "Acquisition"
    try:
        return ExperimentInput.model_validate(values)
    except ValidationError as exc:
        raise ApiProblem(422, "invalid-experiment-metadata", str(exc)) from exc


@router.post(
    f"{API_PREFIX}/projects",
    response_model=ProjectSession,
    status_code=202,
)
async def create_project(
    background_tasks: BackgroundTasks,
    response: Response,
    user: OptionalUser,
    repository: Projects,
    settings: CurrentSettings,
    file: Annotated[UploadFile, File()],
    sheet_name: Annotated[str | None, Form(alias="sheetName")] = None,
    header_row: Annotated[int, Form(alias="headerRow", ge=1, le=1_000)] = 1,
    experiment_title: Annotated[str | None, Form(alias="experimentTitle")] = None,
    run_label: Annotated[str | None, Form(alias="runLabel")] = None,
    replicate_id: Annotated[str | None, Form(alias="replicateId")] = None,
    batch_id: Annotated[str | None, Form(alias="batchId")] = None,
    experiment_run_id: Annotated[UUID | None, Form(alias="experimentRunId")] = None,
    idempotency_key: IdempotencyKey = None,
    guest_cookie: GuestCookie = None,
) -> ProjectSession:
    filename = Path(file.filename or "uploaded-data").name
    payload = await file.read(settings.max_upload_bytes + 1)
    await file.close()
    try:
        validate_upload(payload, filename, settings.max_upload_bytes)
    except ProcessingError as exc:
        raise ApiProblem(422, exc.code, str(exc), exc.params) from exc
    experiment_input = experiment_of(
        filename=filename,
        title=experiment_title,
        run_label=run_label,
        replicate_id=replicate_id,
        batch_id=batch_id,
    )
    if experiment_run_id is not None and experiment_input is None:
        raise ApiProblem(
            422,
            "experiment-title-required",
            "An experiment name is required when reusing an experiment run.",
        )
    experiment_document = model_json(experiment_input) if experiment_input else None
    if experiment_document is not None and experiment_run_id is not None:
        experiment_document["experimentRunId"] = experiment_run_id.hex

    project_id = uuid4().hex
    job_id = uuid4().hex
    media_type = file.content_type or "application/octet-stream"
    request_sha256 = (
        upload_request_sha256(
            payload=payload,
            filename=filename,
            media_type=media_type,
            sheet_name=sheet_name,
            header_row=header_row,
            experiment=experiment_document,
        )
        if idempotency_key is not None
        else None
    )
    guest_token = new_guest_token(guest_cookie)
    set_guest_cookie(response, guest_token, settings)
    source = SourceFile(name=filename, size=len(payload), media_type=media_type)
    creation = repository.create_project(
        project_id=project_id,
        job_id=job_id,
        title=Path(filename).stem or "Untitled project",
        source=model_json(source),
        source_sha256=hashlib.sha256(payload).hexdigest(),
        guest_token_digest=guest_digest(guest_token),
        owner_user_id=user["id"] if user else None,
        experiment=experiment_document,
        idempotency_key=idempotency_key,
        request_sha256=request_sha256,
    )
    if not creation.replayed:
        background_tasks.add_task(
            import_file,
            repository,
            settings,
            creation.project_id,
            creation.job_id,
            payload,
            filename,
            media_type,
            sheet_name,
            header_row,
            None,
            bool(settings.local_access_key),
        )
    project = require_project(repository, creation.project_id)
    return project_session(repository, project)


@router.post(
    f"{API_PREFIX}/samples/thermal-response/projects",
    response_model=ProjectSession,
    status_code=202,
)
def create_sample_project(
    background_tasks: BackgroundTasks,
    response: Response,
    repository: Projects,
    settings: CurrentSettings,
    guest_cookie: GuestCookie = None,
) -> ProjectSession:
    payload = sample_csv_bytes()
    filename = "thermal-response-sample.csv"
    project_id = uuid4().hex
    job_id = uuid4().hex
    media_type = "text/csv"
    guest_token = new_guest_token(guest_cookie)
    set_guest_cookie(response, guest_token, settings)
    source = SourceFile(name=filename, size=len(payload), media_type=media_type)
    repository.create_project(
        project_id=project_id,
        job_id=job_id,
        title="Thermal response sample",
        source=model_json(source),
        source_sha256=hashlib.sha256(payload).hexdigest(),
        guest_token_digest=guest_digest(guest_token),
    )
    background_tasks.add_task(
        import_file,
        repository,
        settings,
        project_id,
        job_id,
        payload,
        filename,
        media_type,
        None,
        1,
    )
    project = require_project(repository, project_id)
    return project_session(repository, project)


@router.get(f"{API_PREFIX}/samples", response_model=SampleCatalogResponse)
def list_sample_catalog() -> SampleCatalogResponse:
    try:
        return catalog_response()
    except SampleCatalogError as exc:
        raise ApiProblem(503, "sample-catalog-unavailable", str(exc)) from exc


@router.post(
    f"{API_PREFIX}/samples/{{sample_slug}}/projects",
    response_model=ProjectSession,
    status_code=202,
)
def create_catalog_sample_project(
    sample_slug: str,
    background_tasks: BackgroundTasks,
    response: Response,
    repository: Projects,
    settings: CurrentSettings,
    guest_cookie: GuestCookie = None,
) -> ProjectSession:
    try:
        sample, payload = sample_payload(sample_slug)
        validate_upload(payload, sample.filename, settings.max_upload_bytes)
    except SampleCatalogError as exc:
        raise ApiProblem(404, "sample-not-found", str(exc)) from exc
    except ProcessingError as exc:
        raise ApiProblem(503, "sample-invalid", str(exc)) from exc

    project_id = uuid4().hex
    job_id = uuid4().hex
    guest_token = new_guest_token(guest_cookie)
    set_guest_cookie(response, guest_token, settings)
    source = SourceFile(
        name=sample.filename,
        size=len(payload),
        media_type=sample.media_type,
        sheet_name=sample.sheet_name,
        available_sheets=sample.available_sheets,
        header_row=sample.header_row,
    )
    repository.create_project(
        project_id=project_id,
        job_id=job_id,
        title=sample.title.en,
        source=model_json(source),
        source_sha256=hashlib.sha256(payload).hexdigest(),
        guest_token_digest=guest_digest(guest_token),
    )
    background_tasks.add_task(
        import_file,
        repository,
        settings,
        project_id,
        job_id,
        payload,
        sample.filename,
        sample.media_type,
        sample.sheet_name,
        sample.header_row,
        sample.recommended_chart,
        sample_slug=sample_slug,
    )
    project = require_project(repository, project_id)
    return project_session(repository, project)


@router.get(f"{API_PREFIX}/projects/{{project_id}}/preview", response_model=DataPreview)
def get_preview(
    project_id: str,
    user: OptionalUser,
    repository: Plots,
    guest_token: GuestCookie = None,
) -> DataPreview:
    project = require_imported_project(repository, project_id, user, guest_token)
    return DataPreview.model_validate_json(project["preview_json"])


@router.get(f"{API_PREFIX}/projects/{{project_id}}/quality", response_model=QualityReport)
def get_quality(
    project_id: str,
    user: OptionalUser,
    repository: Plots,
    guest_token: GuestCookie = None,
) -> QualityReport:
    project = require_imported_project(repository, project_id, user, guest_token)
    return QualityReport.model_validate_json(project["quality_json"])


@router.put(
    f"{API_PREFIX}/projects/{{project_id}}/quality-rules",
    response_model=QualityReport,
)
def apply_quality_rules(
    project_id: str,
    body: QualityRulesRequest,
    user: OptionalUser,
    repository: Plots,
    guest_token: GuestCookie = None,
) -> QualityReport:
    require_imported_project(repository, project_id, user, guest_token)
    frame = repository.load_quality_dataframe(project_id)
    ranges = {rule.field: (rule.minimum, rule.maximum) for rule in body.ranges}
    if len(ranges) != len(body.ranges):
        raise ApiProblem(
            422,
            "duplicate-quality-rule",
            "Each column can have only one valid range.",
        )
    try:
        quality = build_quality_report(project_id, frame, ranges)
    except ProcessingError as exc:
        raise ApiProblem(422, exc.code, str(exc), exc.params) from exc
    repository.save_quality_report(
        project_id,
        quality,
        parameters={"validRanges": [model_json(rule) for rule in body.ranges]},
    )
    return QualityReport.model_validate(quality)


@router.patch(
    f"{API_PREFIX}/projects/{{project_id}}/cleaning-decisions",
    response_model=CleaningDecisionsResponse,
)
def save_cleaning_decisions(
    project_id: str,
    body: CleaningDecisionsRequest,
    user: OptionalUser,
    repository: Plots,
    guest_token: GuestCookie = None,
) -> CleaningDecisionsResponse:
    project = require_imported_project(repository, project_id, user, guest_token)
    quality = QualityReport.model_validate_json(project["quality_json"])
    finding_ids = {item.id for item in quality.findings}
    unknown = [item.finding_id for item in body.decisions if item.finding_id not in finding_ids]
    if unknown:
        raise ApiProblem(
            422,
            "unknown-quality-finding",
            "One or more cleaning decisions refer to findings that do not exist.",
        )
    decisions = [model_json(item) for item in body.decisions]
    updated_at = repository.save_decisions(project_id, decisions)
    return CleaningDecisionsResponse(
        project_id=project_id,
        decisions=[
            CleaningDecision.model_validate(item) for item in repository.get_decisions(project_id)
        ],
        updated_at=updated_at,
    )


@router.put(
    f"{API_PREFIX}/projects/{{project_id}}/chart",
    response_model=SavedChartResponse,
)
def save_chart(
    project_id: str,
    body: ChartRequest,
    user: OptionalUser,
    repository: Plots,
    guest_token: GuestCookie = None,
) -> SavedChartResponse:
    project = require_imported_project(repository, project_id, user, guest_token)
    preview = DataPreview.model_validate_json(project["preview_json"])
    available_fields = {item.field for item in preview.columns}
    selected_fields = {body.chart.x_axis.field, body.chart.y_axis.field}
    selected_fields.update(item.field for item in body.chart.series)
    if body.chart.uncertainty.error_field:
        selected_fields.add(body.chart.uncertainty.error_field)
    if body.chart.secondary_y_axis.field:
        selected_fields.add(body.chart.secondary_y_axis.field)
    if not selected_fields.issubset(available_fields):
        raise ApiProblem(
            422,
            "invalid-chart-fields",
            "The chart refers to one or more columns that are not in this project.",
        )
    column_kinds = {item.field: item.kind for item in preview.columns}
    numeric_fields = {item.field for item in body.chart.series}
    if (
        body.chart.type == "surface3d"
        or body.chart.fitting.model != "none"
        or body.chart.uncertainty.mode != "none"
    ):
        numeric_fields.add(body.chart.x_axis.field)
    if body.chart.uncertainty.error_field:
        numeric_fields.add(body.chart.uncertainty.error_field)
    if any(column_kinds.get(field) != "number" for field in numeric_fields):
        raise ApiProblem(
            422,
            "invalid-chart-fields",
            "The selected chart or analysis requires numeric columns.",
        )
    updated_at = repository.save_chart(project_id, model_json(body.chart))
    return SavedChartResponse(
        project_id=project_id,
        chart=body.chart,
        updated_at=updated_at,
    )


@router.post(
    f"{API_PREFIX}/projects/{{project_id}}/chart-analysis",
    response_model=ChartAnalysis,
)
def get_chart_analysis(
    project_id: str,
    body: ChartRequest,
    user: OptionalUser,
    repository: Plots,
    request: Request,
    guest_token: GuestCookie = None,
) -> ChartAnalysis:
    require_imported_project(repository, project_id, user, guest_token)
    prefetch()
    try:
        frame = repository.load_chart_dataframe(project_id)
        analysis = request.app.state.analyses.analysis(project_id, frame, body.chart)
        plan = classic_plan(frame, body.chart, analysis, detail="preview")
    except ProcessingError as exc:
        raise ApiProblem(422, exc.code, str(exc), exc.params) from exc
    except ValidationError as exc:
        raise ApiProblem(422, "invalid-chart", str(exc)) from exc
    return ChartAnalysis(
        project_id=project_id,
        series=analysis["series"],
        preview=analysis["preview"],
        recommendations=analysis["recommendations"],
        plan=plan,
    )
