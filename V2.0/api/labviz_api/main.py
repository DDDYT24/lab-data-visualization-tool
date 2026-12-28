"""FastAPI application implementing the LabViz V2 API contract."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast
from urllib.parse import quote
from uuid import UUID, uuid4

from fastapi import (
    BackgroundTasks,
    Cookie,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi import Path as ApiPath
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from . import __version__
from .analysis_memo import AnalysisMemo
from .artifacts import local_artifact_store
from .auth import AuthError, AuthRepository, AuthService, build_auth_service
from .cancellation import (
    OPERATION_ID_PATTERN,
    Cancelled,
    CancelResponse,
    CancelToken,
    ExportOperations,
    OperationInUse,
)
from .classic_chart_render import render_chart
from .client_identity import ClientIdentityError, ClientIdentityResolver
from .config import Settings
from .daily_backup import DailyBackup
from .installed_profile import DATA_EPOCH, cookie_suffix, environment_profile
from .local_schema import give_back_space, prepare_local_database
from .models import (
    AuthenticatedUser,
    AuthState,
    ChartAnalysis,
    ChartRequest,
    ChartSpec,
    CleaningDecision,
    CleaningDecisionsRequest,
    CleaningDecisionsResponse,
    CreateShareRequest,
    DataPreview,
    ExampleProjectList,
    ExperimentContext,
    ExperimentInput,
    ExportJob,
    FigureSnapshotList,
    FigureSnapshotSummary,
    HealthResponse,
    ProcessingJob,
    ProjectDescriptionResponse,
    ProjectList,
    ProjectSession,
    ProjectSummary,
    ProjectView,
    ProjectWorkspace,
    QualityReport,
    QualityRulesRequest,
    RenameProjectRequest,
    RequestEmailCode,
    RequestEmailCodeResponse,
    SampleCatalogResponse,
    SavedChartResponse,
    SharedChart,
    SharedDownloads,
    ShareLink,
    ShareSummary,
    SourceFile,
    UpdateProjectDescriptionRequest,
    UpdateShareRequest,
    VerifyEmailCode,
    VerifyEmailCodeResponse,
)
from .persistence import PersistenceError, ProjectStore, build_project_store
from .persistence.contracts import ProjectReader
from .persistence.exceptions import (
    PersistenceConflict,
    PersistenceNotFound,
    PersistenceUnavailable,
)
from .persistence.sqlite import SqliteProjectStore
from .persistence_types import STORAGE_FULL_MESSAGE, storage_full
from .problem_log import ProblemLog, ProblemRecorder, system
from .processing import (
    ProcessingError,
    analyze_chart,
    build_preview,
    build_quality_report,
    classic_plan,
    default_chart_spec,
    formula_free,
    load_dataframe,
    sample_csv_bytes,
    validate_upload,
)
from .rate_limits import AuthRateLimitUnavailable
from .refusals import PreparationError
from .repository import TABLE_MODE, ProjectRepository
from .research_figure_store import newest_drawings
from .research_routes import register_research_routes
from .research_tables import read_pasted
from .research_tiff import tiff_resolution, tiff_work
from .sample_catalog import SampleCatalogError, catalog_response, sample_payload, sample_run_field
from .scientific_imports import prefetch
from .source_data_routes import register_source_data_routes
from .table_projects import (
    EXAMPLE_SOURCE,
    TABLE_SOURCE,
    UNTITLED,
    NewExampleProject,
    NewTableProject,
    build_example,
    example_title,
    list_examples,
    save_table,
    table_source,
)

LOGGER = logging.getLogger(__name__)
# Cookies are shared across ports on the same host. Source development must
# not replace a running V2.2 session; ordinary deployments retain their names.
COOKIE_SUFFIX = cookie_suffix()
SESSION_COOKIE = f"labviz_session{COOKIE_SUFFIX}"
GUEST_COOKIE = f"labviz_guest{COOKIE_SUFFIX}"
LOCAL_COOKIE = f"labviz_local_session{COOKIE_SUFFIX}"
LOCAL_USER_ID = "local-profile"
LOCAL_STORAGE_CONTRACT_VERSION: Final[Literal["local-storage-v1"]] = "local-storage-v1"
API_PREFIX = "/api/v1"
#: Wide enough for a card at twice the screen's density.
THUMBNAIL_WIDTH = 480


class ApiProblem(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        params: dict[str, str | int] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.params = params


def _model_json(value: Any) -> dict[str, Any]:
    return cast(dict[str, Any], value.model_dump(mode="json", by_alias=True))


def _guest_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _guest_token(existing: str | None) -> str:
    if existing and len(existing) >= 40:
        return existing
    return secrets.token_urlsafe(32)


def _upload_request_sha256(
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


def _set_guest_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        key=GUEST_COOKIE,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def _job_from_row(row: dict[str, Any]) -> ProcessingJob:
    return ProcessingJob(
        id=row["id"],
        project_id=row["project_id"],
        stage=row["stage"],
        progress=row["progress"],
        message=row["message"],
        error_code=row["error_code"],
        error_params=row["error_params"],
    )


def _project_session(repository: ProjectReader, project: dict[str, Any]) -> ProjectSession:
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
        job=_job_from_row(job_row) if job_row else None,
        expires_at=project["expires_at"],
        experiment=(
            ExperimentContext.model_validate(project["experiment"])
            if project.get("experiment")
            else None
        ),
    )


def _experiment_input(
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


def _require_project(repository: ProjectReader, project_id: str) -> dict[str, Any]:
    project = repository.get_project(project_id)
    if project is None:
        raise ApiProblem(404, "project-not-found", "This project does not exist or has expired.")
    return project


def _without_file(project: dict[str, Any]) -> bool:
    return SourceFile.model_validate_json(project["source_json"]).kind != "file"


def _require_ready_project(repository: ProjectReader, project_id: str) -> dict[str, Any]:
    project = _require_project(repository, project_id)
    job = repository.get_job_for_project(project_id)
    if job and job["stage"] == "failed":
        raise ApiProblem(
            422,
            job["error_code"] or "processing-failed",
            job["message"],
            job["error_params"],
        )
    ready = project.get("ready")
    if _without_file(project):
        # Nothing is imported: the project is ready once the table it was created with is saved.
        ready = job is not None and job["stage"] == "ready"
    elif ready is None:
        ready = bool(
            project["preview_json"]
            and project["quality_json"]
            and project.get("dataset_version_id")
        )
    if not ready:
        raise ApiProblem(409, "processing-not-ready", "The uploaded file is still being processed.")
    return project


def _require_project_access(
    repository: ProjectReader,
    project_id: str,
    user: dict[str, str] | None,
    guest_token: str | None,
    *,
    ready: bool = False,
) -> dict[str, Any]:
    project = (
        _require_ready_project(repository, project_id)
        if ready
        else _require_project(repository, project_id)
    )
    if project["storage_mode"] == "local":
        if user is None or user["id"] != project["owner_user_id"]:
            raise ApiProblem(403, "project-access-denied", "This local project is unavailable.")
        return project
    if project["storage_mode"] not in {"saved-cloud", TABLE_MODE}:
        stored_digest = project.get("guest_token_digest")
        if (
            not guest_token
            or not stored_digest
            or not secrets.compare_digest(stored_digest, _guest_digest(guest_token))
        ):
            raise ApiProblem(
                403,
                "project-access-denied",
                "This temporary project belongs to another browser session.",
            )
        return project
    if user is None:
        raise ApiProblem(401, "authentication-required", "Sign in to open this saved project.")
    if project["owner_user_id"] != user["id"]:
        raise ApiProblem(403, "project-access-denied", "This project belongs to another user.")
    return project


def _require_imported_project(
    repository: ProjectReader,
    project_id: str,
    user: dict[str, str] | None,
    guest_token: str | None,
) -> dict[str, Any]:
    """The project, for what reads its imported file: the quick plot and all that belongs to it."""
    project = _require_project_access(repository, project_id, user, guest_token, ready=True)
    if _without_file(project):
        raise PreparationError("project-without-file", "This project has no imported file.")
    return project


def _export_response(export: dict[str, Any]) -> Response:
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


def _download_content_disposition(filename: str) -> str:
    ascii_name = "".join(
        character
        if character.isascii() and (character.isalnum() or character in {"-", "_", "."})
        else "-"
        for character in filename
    )
    ascii_name = "-".join(part for part in ascii_name.split("-") if part) or "labviz.csv"
    encoded_name = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded_name}"


def _shared_preview(preview: DataPreview, chart: ChartSpec) -> DataPreview:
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


def _process_project(
    repository: ProjectStore,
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
            source=_model_json(source),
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
            repository.save_local_project(project_id, LOCAL_USER_ID, ready=(job_id, message))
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


def create_app(
    settings: Settings | None = None,
    repository: ProjectRepository | None = None,
    auth_service: AuthService | None = None,
    project_store: ProjectStore | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    installed = environment_profile()
    installed_guard = None
    if installed:
        if (
            not resolved_settings.local_access_key
            or resolved_settings.persistence_backend != "sqlite"
            or resolved_settings.object_storage_backend != "local"
            or resolved_settings.database_path.resolve() != installed.data / "labviz.db"
            or resolved_settings.object_storage_root.resolve() != installed.data / "objects"
        ):
            raise ValueError("Installed settings must match the authenticated local profile.")
        installed_guard = installed.lock()
        if installed.epoch() > DATA_EPOCH:
            installed_guard.close()
            raise ValueError("Newer data requires a compatible runtime or a verified older backup.")
        if not resolved_settings.database_path.exists():
            # Before the database is there: a first start cut off after it would leave data
            # without an epoch, which no later start opens.
            installed.set_epoch(DATA_EPOCH)
    resolved_repository = repository or ProjectRepository(
        resolved_settings.database_path, resolved_settings.project_ttl_seconds
    )
    if resolved_settings.persistence_backend == "sqlite":
        prepare_local_database(resolved_repository.database_path)
        if installed and installed.epoch() != DATA_EPOCH:
            # Claim this runtime's epoch only once every migration has run: a profile left
            # half-migrated must stay readable by the release that wrote it.
            installed.set_epoch(DATA_EPOCH)
    resolved_project_store = project_store or build_project_store(
        resolved_settings, resolved_repository
    )
    resolved_auth_repository = cast(
        AuthRepository,
        (
            resolved_project_store
            if resolved_settings.persistence_backend == "postgresql"
            else resolved_repository
        ),
    )
    resolved_auth = auth_service or build_auth_service(resolved_settings, resolved_auth_repository)
    client_identity = ClientIdentityResolver(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        if resolved_settings.persistence_backend == "postgresql":
            # PostgreSQL maintenance is owned by the independently leased worker CLI.
            # FastAPI replicas must not race an unfenced lifespan cleanup loop.
            yield
            return
        package_log = logging.getLogger(__package__)
        package_log.addHandler(problems)
        # Nobody else works on an installed profile, whose lock is held here: what a kill left
        # as running is over, and would keep the desktop program from sleeping and closing.
        if installed is not None:
            local_artifact_store(installed.data / "labviz.db").remove_unfinished()
        try:
            resolved_project_store.recover_stale_jobs(*([0] if installed_guard is not None else []))
        except sqlite3.Error as exc:
            # The projects open on a full disk too.
            if not storage_full(exc):
                raise
        figure_jobs = getattr(_app.state, "figure_jobs", None)

        def start_figures() -> None:
            try:
                if figure_jobs is not None:
                    figure_jobs.start()
            except sqlite3.Error as exc:
                if not storage_full(exc):
                    raise

        await asyncio.to_thread(start_figures)

        def operation() -> Any:
            activity = getattr(_app.state, "desktop_activity", None)
            return activity.operation() if activity is not None else nullcontext(True)

        async def give_back() -> None:
            # One operation for each step, so that the program can close or sleep in between.
            more = True
            while more:
                with operation() as admitted:
                    more = admitted and await asyncio.to_thread(
                        give_back_space, resolved_repository.database_path
                    )
                await asyncio.sleep(0.1)

        async def maintain_temporary_data() -> None:
            while True:
                await asyncio.sleep(60)
                try:
                    with operation() as admitted:
                        if admitted:
                            await asyncio.to_thread(resolved_project_store.cleanup_expired)
                            await asyncio.to_thread(resolved_project_store.recover_stale_jobs)
                            await asyncio.to_thread(start_figures)
                    await give_back()
                except Exception:
                    LOGGER.exception("Local maintenance failed this cycle")
                if daily_backup is not None:
                    # Apart from the steps above: what stops them may be the damage it tells of.
                    # No operation: the program may close meanwhile, and the copy then stops.
                    await asyncio.to_thread(daily_backup.run)

        maintenance = asyncio.create_task(maintain_temporary_data())
        try:
            yield
        finally:
            if daily_backup is not None:
                await asyncio.to_thread(daily_backup.close)
            maintenance.cancel()
            with suppress(asyncio.CancelledError):
                await maintenance
            if figure_jobs is not None:
                await asyncio.to_thread(figure_jobs.close)
            package_log.removeHandler(problems)
            if installed_guard is not None:
                installed_guard.close()

    analyses = AnalysisMemo()
    daily_backup = DailyBackup(installed) if installed else None
    problems = ProblemLog(installed.root / "logs" / "problems.json" if installed else None)
    app = FastAPI(
        title="LabViz API",
        version=__version__,
        description="Processing, quality review, chart export, history, sharing, and auth.",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.repository = resolved_repository
    app.state.project_store = resolved_project_store
    app.state.auth_repository = resolved_auth_repository
    app.state.auth_service = resolved_auth
    if installed_guard is not None:
        weakref.finalize(app, installed_guard.close)
    app.add_middleware(ProblemRecorder, log=problems)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("X-Request-ID", uuid4().hex)
        started = time.perf_counter()
        if resolved_settings.local_access_key and request.url.path.startswith(API_PREFIX):
            public_paths = {
                f"{API_PREFIX}/health",
                f"{API_PREFIX}/ready",
                f"{API_PREFIX}/local/session",
            }
            if request.url.path not in public_paths:
                token = request.cookies.get(LOCAL_COOKIE, "")
                if not secrets.compare_digest(token, resolved_settings.local_access_key):
                    return JSONResponse(
                        status_code=403,
                        content={
                            "code": "local-session-required",
                            "message": "Open LabViz from the launcher for this Windows account.",
                        },
                        headers={"Cache-Control": "no-store"},
                    )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = (
            "no-referrer" if request.url.path.startswith(f"{API_PREFIX}/shares/") else "same-origin"
        )
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith(API_PREFIX):
            response.headers["Cache-Control"] = "no-store"
        route = request.scope.get("route")
        route_template = getattr(route, "path", "<unmatched>")
        LOGGER.info(
            "%s %s %s %.1fms request_id=%s",
            request.method,
            route_template,
            response.status_code,
            (time.perf_counter() - started) * 1000,
            request_id,
        )
        return cast(Response, response)

    @app.exception_handler(ApiProblem)
    async def api_problem_handler(_request: Request, exc: ApiProblem) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message}
            | ({"params": exc.params} if exc.params else {}),
        )

    @app.exception_handler(AuthError)
    async def auth_error_handler(_request: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": str(exc)},
        )

    @app.exception_handler(PersistenceError)
    async def persistence_error_handler(_request: Request, exc: PersistenceError) -> JSONResponse:
        if storage_full(exc):
            return await storage_full_handler(_request, exc)
        if isinstance(exc, PersistenceNotFound):
            status_code = 404
        elif isinstance(exc, PersistenceConflict):
            status_code = 409
        elif isinstance(exc, PersistenceUnavailable):
            status_code = 503
        else:
            status_code = 500
        return JSONResponse(
            status_code=status_code,
            content={"code": exc.code, "message": str(exc)},
        )

    # A full disk stops any write: of the database, of a file, or of an upload being received,
    # which FastAPI wraps. Nothing of the write is kept, and it can be asked for again.
    @app.exception_handler(OSError)
    @app.exception_handler(sqlite3.Error)
    async def storage_full_handler(_request: Request, exc: Exception) -> JSONResponse:
        if not storage_full(exc):
            raise exc
        return JSONResponse(
            status_code=507, content={"code": "storage-full", "message": STORAGE_FULL_MESSAGE}
        )

    @app.exception_handler(HTTPException)
    async def http_exception_or_full_storage(request: Request, exc: HTTPException) -> Response:
        if storage_full(exc):
            return await storage_full_handler(request, exc)
        return await http_exception_handler(request, exc)

    @app.exception_handler(UnicodeEncodeError)
    async def half_character_handler(_request: Request, exc: UnicodeEncodeError) -> JSONResponse:
        # JSON can carry half of a character outside the basic plane, as a cut emoji leaves in a
        # spreadsheet cell. No text that holds one can be stored or drawn.
        if exc.reason != "surrogates not allowed":
            raise exc
        return JSONResponse(
            status_code=422,
            content={"code": "invalid-text", "message": "The text holds half of a character."},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else None
        refused = first.get("ctx", {}).get("error") if first else None
        if isinstance(refused, PreparationError):
            return JSONResponse(status_code=refused.status, content=refused.body())
        message = (
            first.get("msg", "The request is invalid.") if first else "The request is invalid."
        )
        return JSONResponse(
            status_code=422,
            content={"code": "validation-error", "message": message},
        )

    def get_project_store() -> ProjectStore:
        return resolved_project_store

    def get_settings() -> Settings:
        return resolved_settings

    def get_auth() -> AuthService:
        return resolved_auth

    def get_auth_repository() -> AuthRepository:
        return resolved_auth_repository

    def optional_user(
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE),
        local_token: str | None = Cookie(default=None, alias=LOCAL_COOKIE),
        auth: AuthService = Depends(get_auth),
    ) -> dict[str, str] | None:
        if resolved_settings.local_access_key:
            if local_token and secrets.compare_digest(
                local_token, resolved_settings.local_access_key
            ):
                return {"id": LOCAL_USER_ID, "email": "labviz-local@example.com"}
            return None
        return auth.get_user(session_token)

    def required_user(
        user: dict[str, str] | None = Depends(optional_user),
    ) -> dict[str, str]:
        if user is None:
            raise ApiProblem(401, "authentication-required", "Sign in to save and share projects.")
        return user

    @app.get("/health", response_model=HealthResponse)
    @app.get(f"{API_PREFIX}/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get(f"{API_PREFIX}/ready", response_model=HealthResponse)
    def readiness(repository: ProjectStore = Depends(get_project_store)) -> HealthResponse:
        readiness_error = repository.readiness_error()
        if readiness_error == "database-unavailable":
            raise ApiProblem(503, "database-unavailable", "The database is not ready.")
        if readiness_error == "object-storage-unavailable":
            raise ApiProblem(
                503,
                "object-storage-unavailable",
                "The object storage provider is not ready.",
            )
        return HealthResponse()

    @app.post(f"{API_PREFIX}/local/session")
    def start_local_session(
        response: Response,
        local_key: str | None = Header(default=None, alias="X-LabViz-Local-Key"),
    ) -> dict[str, bool]:
        key = resolved_settings.local_access_key
        if not key or not local_key or not secrets.compare_digest(local_key, key):
            raise ApiProblem(403, "local-access-denied", "The local launch credential is invalid.")
        response.set_cookie(
            key=LOCAL_COOKIE,
            value=key,
            max_age=resolved_settings.session_ttl_seconds,
            httponly=True,
            secure=resolved_settings.cookie_secure,
            samesite="strict",
            path="/",
        )
        return {"ready": True}

    @app.get(f"{API_PREFIX}/local/instance")
    def installed_instance(
        local_key: str | None = Header(default=None, alias="X-LabViz-Local-Key"),
    ) -> dict[str, Any]:
        if (
            not installed
            or not local_key
            or not secrets.compare_digest(local_key, resolved_settings.local_access_key or "")
        ):
            raise ApiProblem(403, "local-access-denied", "The local launch credential is invalid.")
        from .installed_profile import APP_ID

        return {"appId": APP_ID, "profileId": installed.identifier, "pid": os.getpid()}

    @app.get(f"{API_PREFIX}/diagnostics")
    def diagnostics() -> dict[str, Any]:
        """What a problem report says of this computer and of the last failures."""
        if resolved_settings.persistence_backend != "sqlite":
            # A shared server would tell one user of the failures of others.
            raise ApiProblem(501, "research-local-only", "Only a local LabViz lists its failures.")
        return {"system": system(), "problems": problems.listed()}

    @app.post(
        f"{API_PREFIX}/projects",
        response_model=ProjectSession,
        status_code=202,
    )
    async def create_project(
        background_tasks: BackgroundTasks,
        response: Response,
        file: UploadFile = File(...),
        sheet_name: str | None = Form(default=None, alias="sheetName"),
        header_row: int = Form(default=1, alias="headerRow", ge=1, le=1_000),
        experiment_title: str | None = Form(default=None, alias="experimentTitle"),
        run_label: str | None = Form(default=None, alias="runLabel"),
        replicate_id: str | None = Form(default=None, alias="replicateId"),
        batch_id: str | None = Form(default=None, alias="batchId"),
        experiment_run_id: UUID | None = Form(default=None, alias="experimentRunId"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        guest_cookie: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        user: dict[str, str] | None = Depends(optional_user),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ProjectSession:
        filename = Path(file.filename or "uploaded-data").name
        payload = await file.read(current_settings.max_upload_bytes + 1)
        await file.close()
        try:
            validate_upload(payload, filename, current_settings.max_upload_bytes)
        except ProcessingError as exc:
            raise ApiProblem(422, exc.code, str(exc), exc.params) from exc
        experiment_input = _experiment_input(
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
        experiment_document = _model_json(experiment_input) if experiment_input else None
        if experiment_document is not None and experiment_run_id is not None:
            experiment_document["experimentRunId"] = experiment_run_id.hex

        project_id = uuid4().hex
        job_id = uuid4().hex
        media_type = file.content_type or "application/octet-stream"
        request_sha256 = (
            _upload_request_sha256(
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
        guest_token = _guest_token(guest_cookie)
        _set_guest_cookie(response, guest_token, current_settings)
        source = SourceFile(name=filename, size=len(payload), media_type=media_type)
        creation = repository.create_project(
            project_id=project_id,
            job_id=job_id,
            title=Path(filename).stem or "Untitled project",
            source=_model_json(source),
            source_sha256=hashlib.sha256(payload).hexdigest(),
            guest_token_digest=_guest_digest(guest_token),
            owner_user_id=user["id"] if user else None,
            experiment=experiment_document,
            idempotency_key=idempotency_key,
            request_sha256=request_sha256,
        )
        if not creation.replayed:
            background_tasks.add_task(
                _process_project,
                repository,
                current_settings,
                creation.project_id,
                creation.job_id,
                payload,
                filename,
                media_type,
                sheet_name,
                header_row,
                None,
                bool(current_settings.local_access_key),
            )
        project = _require_project(repository, creation.project_id)
        return _project_session(repository, project)

    @app.post(
        f"{API_PREFIX}/samples/thermal-response/projects",
        response_model=ProjectSession,
        status_code=202,
    )
    def create_sample_project(
        background_tasks: BackgroundTasks,
        response: Response,
        guest_cookie: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ProjectSession:
        payload = sample_csv_bytes()
        filename = "thermal-response-sample.csv"
        project_id = uuid4().hex
        job_id = uuid4().hex
        media_type = "text/csv"
        guest_token = _guest_token(guest_cookie)
        _set_guest_cookie(response, guest_token, current_settings)
        source = SourceFile(name=filename, size=len(payload), media_type=media_type)
        repository.create_project(
            project_id=project_id,
            job_id=job_id,
            title="Thermal response sample",
            source=_model_json(source),
            source_sha256=hashlib.sha256(payload).hexdigest(),
            guest_token_digest=_guest_digest(guest_token),
        )
        background_tasks.add_task(
            _process_project,
            repository,
            current_settings,
            project_id,
            job_id,
            payload,
            filename,
            media_type,
            None,
            1,
        )
        project = _require_project(repository, project_id)
        return _project_session(repository, project)

    @app.get(f"{API_PREFIX}/samples", response_model=SampleCatalogResponse)
    def list_sample_catalog() -> SampleCatalogResponse:
        try:
            return catalog_response()
        except SampleCatalogError as exc:
            raise ApiProblem(503, "sample-catalog-unavailable", str(exc)) from exc

    @app.post(
        f"{API_PREFIX}/samples/{{sample_slug}}/projects",
        response_model=ProjectSession,
        status_code=202,
    )
    def create_catalog_sample_project(
        sample_slug: str,
        background_tasks: BackgroundTasks,
        response: Response,
        guest_cookie: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ProjectSession:
        try:
            sample, payload = sample_payload(sample_slug)
            validate_upload(payload, sample.filename, current_settings.max_upload_bytes)
        except SampleCatalogError as exc:
            raise ApiProblem(404, "sample-not-found", str(exc)) from exc
        except ProcessingError as exc:
            raise ApiProblem(503, "sample-invalid", str(exc)) from exc

        project_id = uuid4().hex
        job_id = uuid4().hex
        guest_token = _guest_token(guest_cookie)
        _set_guest_cookie(response, guest_token, current_settings)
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
            source=_model_json(source),
            source_sha256=hashlib.sha256(payload).hexdigest(),
            guest_token_digest=_guest_digest(guest_token),
        )
        background_tasks.add_task(
            _process_project,
            repository,
            current_settings,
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
        project = _require_project(repository, project_id)
        return _project_session(repository, project)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}", response_model=ProjectSession)
    def get_project(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        project = _require_project_access(repository, project_id, user, guest_token)
        prefetch()
        return _project_session(repository, project)

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}", response_model=ProcessingJob)
    def get_job(
        job_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProcessingJob:
        row = repository.get_job(job_id)
        if row is None:
            raise ApiProblem(404, "job-not-found", "This processing job does not exist or expired.")
        _require_project_access(repository, row["project_id"], user, guest_token)
        return _job_from_row(row)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/save", response_model=ProjectSession)
    def save_project_to_cloud(
        project_id: str,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        project = _require_project_access(repository, project_id, user, guest_token, ready=True)
        if project["owner_user_id"] and project["owner_user_id"] != user["id"]:
            raise ApiProblem(403, "project-access-denied", "This project belongs to another user.")
        repository.save_project(
            project_id,
            user["id"],
            guest_token_digest=_guest_digest(guest_token) if guest_token else None,
        )
        saved = _require_project_access(repository, project_id, user, guest_token, ready=True)
        return _project_session(repository, saved)

    @app.patch(
        f"{API_PREFIX}/projects/{{project_id}}/description",
        response_model=ProjectDescriptionResponse,
    )
    def update_project_description(
        project_id: str,
        body: UpdateProjectDescriptionRequest,
        user: dict[str, str] = Depends(required_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectDescriptionResponse:
        project = _require_project_access(repository, project_id, user, None, ready=True)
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

    @app.patch(f"{API_PREFIX}/projects/{{project_id}}/title", response_model=ProjectSession)
    def rename_project(
        project_id: str,
        body: RenameProjectRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        """Name a project without a file. An imported one takes the title of its quick plot."""
        project = _require_project_access(repository, project_id, user, guest_token, ready=True)
        if not _without_file(project):
            raise PreparationError(
                "project-title-of-chart", "This project is named by the title of its quick plot."
            )
        # Only the local store holds projects without a file.
        assert isinstance(repository, SqliteProjectStore)
        repository.repository.rename_project(project_id, body.title)
        return _project_session(repository, _require_project(repository, project_id))

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/duplicate",
        response_model=ProjectSession,
    )
    def duplicate_project(
        project_id: str,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        _require_project_access(repository, project_id, user, guest_token, ready=True)
        copy_id = uuid4().hex
        copy_id = repository.duplicate_project(
            source_project_id=project_id,
            project_id=copy_id,
            job_id=uuid4().hex,
            owner_user_id=user["id"],
            guest_token_digest=_guest_digest(guest_token) if guest_token else None,
            idempotency_key=idempotency_key,
        )
        return _project_session(
            repository,
            _require_project_access(repository, copy_id, user, guest_token, ready=True),
        )

    @app.delete(f"{API_PREFIX}/projects/{{project_id}}", status_code=204)
    def delete_project(
        project_id: str,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        _require_project_access(repository, project_id, user, guest_token)
        repository.delete_project(
            project_id,
            owner_user_id=user["id"],
            guest_token_digest=_guest_digest(guest_token) if guest_token else None,
        )
        clear_research = getattr(app.state, "clear_research_caches", None)
        if clear_research is not None:
            clear_research(project_id)
        return Response(status_code=204)

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/restore",
        response_model=ProjectSession,
    )
    def restore_deleted_project(
        project_id: str,
        user: dict[str, str] = Depends(required_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        repository.restore_deleted_project(project_id, user["id"])
        restored = _require_project_access(repository, project_id, user, None, ready=True)
        return _project_session(repository, restored)

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/revisions/{{revision_number}}/restore",
        response_model=ProjectSession,
    )
    def restore_project_revision(
        project_id: str,
        revision_number: int,
        user: dict[str, str] = Depends(required_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        repository.restore_project_revision(project_id, revision_number, user["id"])
        restored = _require_project_access(repository, project_id, user, None, ready=True)
        return _project_session(repository, restored)

    @app.get(
        f"{API_PREFIX}/projects/{{project_id}}/workspace",
        response_model=ProjectWorkspace,
    )
    def get_project_workspace(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ProjectWorkspace:
        project = _require_project_access(repository, project_id, user, guest_token, ready=True)
        workspace = repository.get_workspace(project_id)
        shares = [
            ShareSummary(
                token=row["token"],
                url=f"{current_settings.public_web_url}/share/{row['token']}",
                downloads_enabled=bool(row["downloads_enabled"]),
                created_at=row["created_at"],
            )
            for row in workspace["shares"]
        ]
        return ProjectWorkspace(
            session=_project_session(repository, project),
            preview=workspace["preview"],
            quality=workspace["quality"],
            decisions=[CleaningDecision.model_validate(item) for item in workspace["decisions"]],
            chart=workspace["chart"],
            shares=shares,
        )

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/preview", response_model=DataPreview)
    def get_preview(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> DataPreview:
        project = _require_imported_project(repository, project_id, user, guest_token)
        return DataPreview.model_validate_json(project["preview_json"])

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/quality", response_model=QualityReport)
    def get_quality(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> QualityReport:
        project = _require_imported_project(repository, project_id, user, guest_token)
        return QualityReport.model_validate_json(project["quality_json"])

    @app.put(
        f"{API_PREFIX}/projects/{{project_id}}/quality-rules",
        response_model=QualityReport,
    )
    def apply_quality_rules(
        project_id: str,
        body: QualityRulesRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> QualityReport:
        _require_imported_project(repository, project_id, user, guest_token)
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
            parameters={"validRanges": [_model_json(rule) for rule in body.ranges]},
        )
        return QualityReport.model_validate(quality)

    @app.patch(
        f"{API_PREFIX}/projects/{{project_id}}/cleaning-decisions",
        response_model=CleaningDecisionsResponse,
    )
    def save_cleaning_decisions(
        project_id: str,
        body: CleaningDecisionsRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> CleaningDecisionsResponse:
        project = _require_imported_project(repository, project_id, user, guest_token)
        quality = QualityReport.model_validate_json(project["quality_json"])
        finding_ids = {item.id for item in quality.findings}
        unknown = [item.finding_id for item in body.decisions if item.finding_id not in finding_ids]
        if unknown:
            raise ApiProblem(
                422,
                "unknown-quality-finding",
                "One or more cleaning decisions refer to findings that do not exist.",
            )
        decisions = [_model_json(item) for item in body.decisions]
        updated_at = repository.save_decisions(project_id, decisions)
        return CleaningDecisionsResponse(
            project_id=project_id,
            decisions=[
                CleaningDecision.model_validate(item)
                for item in repository.get_decisions(project_id)
            ],
            updated_at=updated_at,
        )

    @app.put(
        f"{API_PREFIX}/projects/{{project_id}}/chart",
        response_model=SavedChartResponse,
    )
    def save_chart(
        project_id: str,
        body: ChartRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> SavedChartResponse:
        project = _require_imported_project(repository, project_id, user, guest_token)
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
        updated_at = repository.save_chart(project_id, _model_json(body.chart))
        return SavedChartResponse(
            project_id=project_id,
            chart=body.chart,
            updated_at=updated_at,
        )

    @app.get(f"{API_PREFIX}/projects", response_model=ProjectList)
    def list_projects(
        user: dict[str, str] | None = Depends(optional_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectList:
        projects = []
        rows = repository.list_projects(user["id"] if user else None)
        local = bool(getattr(repository, "local_profile", False))
        drawings = newest_drawings(research.available()) if local and rows else {}
        root = f"{resolved_settings.public_web_url.rstrip('/')}{API_PREFIX}/projects"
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

    def require_local_gallery(
        repository: ProjectStore,
    ) -> tuple[SqliteProjectStore, ProjectRepository]:
        if not isinstance(repository, SqliteProjectStore) or not repository.local_profile:
            raise ApiProblem(
                404,
                "local-gallery-unavailable",
                "Local figure history is unavailable.",
            )
        return repository, repository.repository

    @app.get(
        f"{API_PREFIX}/projects/{{project_id}}/figures",
        response_model=FigureSnapshotList,
    )
    def list_local_figures(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> FigureSnapshotList:
        _, local_repository = require_local_gallery(repository)
        _require_project_access(repository, project_id, user, guest_token, ready=True)
        rows = local_repository.list_figure_snapshots(project_id)
        root = (
            f"{resolved_settings.public_web_url.rstrip('/')}{API_PREFIX}"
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

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}/preview")
    def preview_local_figure(
        project_id: str,
        snapshot_id: str,
        thumbnail: bool = False,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        _, local_repository = require_local_gallery(repository)
        _require_project_access(repository, project_id, user, guest_token, ready=True)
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

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}/download")
    def download_local_figure(
        project_id: str,
        snapshot_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        _, local_repository = require_local_gallery(repository)
        _require_project_access(repository, project_id, user, guest_token, ready=True)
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
                "Content-Disposition": _download_content_disposition(
                    f"{snapshot['title']}.{snapshot['format']}"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.delete(
        f"{API_PREFIX}/projects/{{project_id}}/figures/{{snapshot_id}}",
        status_code=204,
    )
    def delete_local_figure(
        project_id: str,
        snapshot_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        _, local_repository = require_local_gallery(repository)
        _require_project_access(repository, project_id, user, guest_token, ready=True)
        if not local_repository.delete_figure_snapshot(project_id, snapshot_id):
            raise ApiProblem(404, "figure-not-found", "This saved figure does not exist.")
        return Response(status_code=204)

    @app.get(f"{API_PREFIX}/recovery/projects", response_model=ProjectList)
    def list_deleted_projects(
        user: dict[str, str] = Depends(required_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectList:
        projects = []
        for row in repository.list_deleted_projects(user["id"]):
            chart = ChartSpec.model_validate_json(row["chart_json"])
            source = SourceFile.model_validate_json(row["source_json"])
            projects.append(
                ProjectSummary(
                    id=row["id"],
                    title=row["title"],
                    source_name=source.name,
                    chart_type=chart.type,
                    updated_at=row["updated_at"],
                    storage_mode=row["storage_mode"],
                    thumbnail_url=None,
                    experiment=(
                        ExperimentContext.model_validate(row["experiment"])
                        if row.get("experiment")
                        else None
                    ),
                )
            )
        return ProjectList(projects=projects)

    @app.post(f"{API_PREFIX}/auth/email-code", response_model=RequestEmailCodeResponse)
    def request_email_code(
        body: RequestEmailCode,
        request: Request,
        auth: AuthService = Depends(get_auth),
        repository: AuthRepository = Depends(get_auth_repository),
    ) -> RequestEmailCodeResponse:
        email = str(body.email).strip().lower()
        try:
            client_key = client_identity.resolve_request(request)
        except ClientIdentityError as exc:
            raise ApiProblem(
                400,
                "invalid-client-identity",
                "The request network path could not be verified.",
            ) from exc
        try:
            allowed = repository.allow_auth_request(
                client_key=client_key,
                email=email,
                client_limit=resolved_settings.auth_client_request_limit,
                email_limit=resolved_settings.auth_email_request_limit,
                window_seconds=resolved_settings.auth_rate_limit_window_seconds,
            )
        except AuthRateLimitUnavailable as exc:
            raise ApiProblem(503, exc.code, str(exc)) from exc
        if not allowed:
            LOGGER.warning("authentication-request-rate-limited")
            raise ApiProblem(
                429,
                "email-rate-limited",
                "Too many verification requests. Try again later.",
            )
        try:
            challenge_id, expires_seconds, resend_seconds = auth.request_code(email)
        except AuthError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "authentication-code-delivery-failed error_type=%s",
                type(exc).__name__,
            )
            raise ApiProblem(
                503,
                "email-delivery-failed",
                "The verification email could not be sent. Try again later.",
            ) from exc
        return RequestEmailCodeResponse(
            challenge_id=challenge_id,
            expires_in_seconds=expires_seconds,
            resend_after_seconds=resend_seconds,
            delivery_mode=auth.delivery_mode,
        )

    @app.post(
        f"{API_PREFIX}/auth/email-code/verify",
        response_model=VerifyEmailCodeResponse,
    )
    def verify_email_code(
        body: VerifyEmailCode,
        response: Response,
        auth: AuthService = Depends(get_auth),
        current_settings: Settings = Depends(get_settings),
    ) -> VerifyEmailCodeResponse:
        user, token = auth.verify_code(body.challenge_id, body.code)
        response.set_cookie(
            key=SESSION_COOKIE,
            value=token,
            max_age=current_settings.session_ttl_seconds,
            httponly=True,
            secure=current_settings.cookie_secure,
            samesite="lax",
            path="/",
        )
        return VerifyEmailCodeResponse(
            authenticated=True, user=AuthenticatedUser.model_validate(user)
        )

    @app.get(f"{API_PREFIX}/auth/me", response_model=AuthState)
    def get_current_user(
        user: dict[str, str] | None = Depends(optional_user),
    ) -> AuthState:
        return AuthState(
            authenticated=user is not None,
            user=AuthenticatedUser.model_validate(user) if user else None,
        )

    @app.post(f"{API_PREFIX}/auth/logout", response_model=AuthState)
    def logout(
        response: Response,
        session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE),
        auth: AuthService = Depends(get_auth),
    ) -> AuthState:
        auth.logout(session_token)
        response.delete_cookie(
            key=SESSION_COOKIE,
            path="/",
            secure=resolved_settings.cookie_secure,
            httponly=True,
            samesite="lax",
        )
        return AuthState(authenticated=False, user=None)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/shares", response_model=ShareLink)
    def create_share(
        project_id: str,
        body: CreateShareRequest,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ShareLink:
        project = _require_imported_project(repository, project_id, user, guest_token)
        if project["storage_mode"] != "saved-cloud":
            repository.save_project(
                project_id,
                user["id"],
                guest_token_digest=_guest_digest(guest_token) if guest_token else None,
            )
        share = repository.create_share(
            project_id=project_id,
            owner_user_id=user["id"],
            downloads_enabled=body.downloads_enabled,
        )
        return ShareLink(
            token=share["token"],
            url=f"{current_settings.public_web_url}/share/{share['token']}",
            downloads_enabled=share["downloads_enabled"],
            created_at=share["created_at"],
        )

    @app.patch(
        f"{API_PREFIX}/projects/{{project_id}}/shares/{{token}}",
        response_model=ShareLink,
    )
    def update_share(
        project_id: str,
        token: str,
        body: UpdateShareRequest,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        current_settings: Settings = Depends(get_settings),
    ) -> ShareLink:
        _require_project_access(repository, project_id, user, guest_token, ready=True)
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
            url=f"{current_settings.public_web_url}/share/{share['token']}",
            downloads_enabled=share["downloads_enabled"],
            created_at=share["created_at"],
        )

    @app.delete(
        f"{API_PREFIX}/projects/{{project_id}}/shares/{{token}}",
        status_code=204,
    )
    def revoke_share(
        project_id: str,
        token: str,
        user: dict[str, str] = Depends(required_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        _require_project_access(repository, project_id, user, guest_token, ready=True)
        if not repository.revoke_share(
            token=token,
            project_id=project_id,
            owner_user_id=user["id"],
        ):
            raise ApiProblem(404, "share-not-found", "This shared chart is unavailable.")
        return Response(status_code=204)

    @app.get(f"{API_PREFIX}/shares/{{token}}", response_model=SharedChart)
    def get_shared_chart(
        token: str,
        response: Response,
        repository: ProjectStore = Depends(get_project_store),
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
            preview=_shared_preview(preview, chart),
            analysis=ChartAnalysis(
                project_id=context["project_id"],
                series=derived["series"],
                preview=derived["preview"],
                recommendations=derived["recommendations"],
                plan=classic_plan(frame, chart, derived, detail="preview"),
            ),
            downloads=downloads,
        )

    export_operations = ExportOperations()

    @contextmanager
    def export_rendering(project_id: str, operation_id: str | None) -> Iterator[CancelToken | None]:
        try:
            with export_operations.track(project_id, operation_id) as token:
                yield token
        except Cancelled as exc:
            raise ApiProblem(409, "export-cancelled", "Export cancelled.") from exc
        except OperationInUse as exc:
            raise ApiProblem(
                409, "export-operation-in-use", "Use a new export operation ID."
            ) from exc

    def render_export(
        repository: ProjectStore,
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

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/exports/operations/{{operation_id}}/cancel")
    def cancel_export(
        project_id: str,
        operation_id: str = ApiPath(pattern=OPERATION_ID_PATTERN),
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> CancelResponse:
        _require_project_access(repository, project_id, user, guest_token, ready=True)
        return {"status": export_operations.cancel(project_id, operation_id)}

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/exports/tiff")
    def download_tiff(
        project_id: str,
        body: ChartRequest,
        dpi: str = "600",
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
        operation_id: Annotated[
            str | None, Header(alias="X-Export-Operation", pattern=OPERATION_ID_PATTERN)
        ] = None,
    ) -> Response:
        project = _require_imported_project(repository, project_id, user, guest_token)
        resolution = tiff_resolution(dpi)
        with export_rendering(project_id, operation_id) as token:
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

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/exports",
        response_model=ExportJob,
    )
    def create_export(
        project_id: str,
        body: ChartRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        repository: ProjectStore = Depends(get_project_store),
        operation_id: Annotated[
            str | None, Header(alias="X-Export-Operation", pattern=OPERATION_ID_PATTERN)
        ] = None,
    ) -> ExportJob:
        project = _require_imported_project(repository, project_id, user, guest_token)
        with export_rendering(project_id, operation_id) as token:
            payload = render_export(
                repository, project_id, body.chart, project.get("experiment"), token
            )
            if token is not None:
                token.finish()
            export = repository.create_publication_export(
                project_id=project_id,
                expected_revision_id=project.get("current_revision_id"),
                chart=_model_json(body.chart),
                payload=payload,
                owner_user_id=user["id"] if user else None,
                guest_token_digest=_guest_digest(guest_token) if guest_token else None,
                idempotency_key=idempotency_key,
            )
        return ExportJob(
            id=export["id"],
            project_id=project_id,
            status=export["status"],
            download_url=(
                f"{API_PREFIX}/exports/{export['id']}/download"
                if export["status"] == "ready"
                else None
            ),
            expires_at=export["expires_at"],
            message=export["message"],
            experiment=(
                ExperimentContext.model_validate(project["experiment"])
                if project.get("experiment")
                else None
            ),
        )

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/chart-analysis",
        response_model=ChartAnalysis,
    )
    def get_chart_analysis(
        project_id: str,
        body: ChartRequest,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ChartAnalysis:
        _require_imported_project(repository, project_id, user, guest_token)
        prefetch()
        try:
            frame = repository.load_chart_dataframe(project_id)
            analysis = analyses.analysis(project_id, frame, body.chart)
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

    @app.get(f"{API_PREFIX}/exports/{{export_id}}/download")
    def download_export(
        export_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        metadata = repository.get_export_metadata(export_id)
        if metadata is None:
            raise ApiProblem(404, "export-not-found", "This export does not exist or has expired.")
        _require_project_access(repository, metadata["project_id"], user, guest_token)
        export = repository.get_export(export_id)
        if export is None:
            raise ApiProblem(404, "export-not-found", "This export does not exist or has expired.")
        return _export_response(export)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/exports/cleaned-data.csv")
    def download_cleaned_data(
        project_id: str,
        user: dict[str, str] | None = Depends(optional_user),
        guest_token: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        repository: ProjectStore = Depends(get_project_store),
    ) -> Response:
        project = _require_imported_project(repository, project_id, user, guest_token)
        cleaned = repository.load_cleaned_dataframe(project_id)
        payload = formula_free(cleaned).to_csv(index=False).encode("utf-8-sig")
        title = str(project["title"])
        filename = f"{title}-cleaned.csv"
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": _download_content_disposition(filename)},
        )

    @app.get(f"{API_PREFIX}/shares/{{token}}/downloads/{{format_name}}")
    def download_shared_export(
        token: str,
        format_name: str,
        repository: ProjectStore = Depends(get_project_store),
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
        result = _export_response(export)
        result.headers["Referrer-Policy"] = "no-referrer"
        result.headers["Cache-Control"] = "no-store"
        return result

    register_source_data_routes(app, resolved_settings, optional_user, LOCAL_USER_ID)

    research = register_research_routes(
        app,
        resolved_settings,
        get_project_store,
        optional_user,
        _require_project_access,
        GUEST_COOKIE,
    )

    def start_project(
        repository: ProjectStore,
        response: Response,
        user: dict[str, str] | None,
        guest_cookie: str | None,
        idempotency_key: str | None,
        *,
        project_id: str,
        title: str,
        source: SourceFile,
        request: BaseModel | str,
        build: Callable[[Callable[[float], None]], None],
        background_tasks: BackgroundTasks | None = None,
    ) -> ProjectSession:
        """Create a project without an imported file and fill it. A failure leaves no project.

        With `background_tasks` it is filled after the answer, and its job tells how far it is.
        """
        guest_token = _guest_token(guest_cookie)
        _set_guest_cookie(response, guest_token, resolved_settings)
        document = request if isinstance(request, str) else request.model_dump_json()
        digest = hashlib.sha256(document.encode()).hexdigest()
        creation = repository.create_project(
            project_id=project_id,
            job_id=uuid4().hex,
            title=title,
            source=_model_json(source),
            source_sha256=digest,
            guest_token_digest=_guest_digest(guest_token),
            owner_user_id=user["id"] if user else None,
            idempotency_key=idempotency_key,
            request_sha256=digest,
        )

        def progress(percent: float) -> None:
            repository.update_job(
                creation.job_id, stage="profiling", progress=percent, message="Drawing the charts."
            )

        def fill() -> None:
            build(progress)
            job_id, message = creation.job_id, "Your table is ready."
            if resolved_settings.local_access_key:
                assert isinstance(repository, SqliteProjectStore)
                repository.save_local_project(project_id, LOCAL_USER_ID, ready=(job_id, message))
            else:
                repository.update_job(job_id, stage="ready", progress=100, message=message)

        def fill_later() -> None:
            # What is not finished stays temporary: no list shows it, and it expires.
            try:
                fill()
            except PreparationError as error:
                LOGGER.warning(
                    "A project was refused: %s", error.code, extra={"problem": error.code}
                )
                failed(error.code, str(error))
            except Exception:
                LOGGER.exception("Project %s could not be filled", project_id)
                code = "project-failed"
                failed(code, "LabViz could not make this project.")

        def failed(code: str, message: str) -> None:
            repository.update_job(
                creation.job_id, stage="failed", progress=100, message=message, error_code=code
            )

        if creation.replayed:
            pass
        elif background_tasks is not None:
            background_tasks.add_task(fill_later)
        else:
            try:
                fill()
            except Exception:
                repository.delete_project(
                    project_id,
                    owner_user_id=user["id"] if user else "",
                    guest_token_digest=_guest_digest(guest_token),
                )
                raise
        return _project_session(repository, _require_project(repository, creation.project_id))

    @app.post(
        f"{API_PREFIX}/projects/table",
        response_model=ProjectSession,
        status_code=201,
        responses={422: {"description": "The table cannot be read; nothing is created."}},
    )
    def create_table_project(
        body: NewTableProject,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        guest_cookie: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        user: dict[str, str] | None = Depends(optional_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession | JSONResponse:
        """A project that holds the given table, or an empty one to type into."""
        store = research.available()
        project_id = uuid4().hex
        read = read_pasted(body.table, project_id) if body.table else None
        if read and read["refusal"]:
            return JSONResponse(status_code=422, content=read["refusal"])

        def build(_progress: Callable[[float], None]) -> None:
            if read:
                with tiff_work(research.slots, research.execution):
                    batch = (body.batch_label or "").strip() or None
                    save_table(store, project_id, table_source(read), batch)

        return start_project(
            repository,
            response,
            user,
            guest_cookie,
            idempotency_key,
            project_id=project_id,
            title=body.title.strip() or getattr(UNTITLED, body.locale),
            source=SourceFile(
                name=body.file_name or getattr(TABLE_SOURCE, body.locale),
                kind="table",
                size=0,
                media_type="text/tab-separated-values",
            ),
            request=body,
            build=build,
        )

    @app.get(f"{API_PREFIX}/examples", response_model=ExampleProjectList)
    def list_example_projects() -> ExampleProjectList:
        return ExampleProjectList(examples=list_examples())

    @app.post(
        f"{API_PREFIX}/examples/{{slug}}/projects",
        response_model=ProjectSession,
        status_code=201,
    )
    def create_example_project(
        slug: str,
        body: NewExampleProject,
        background_tasks: BackgroundTasks,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        guest_cookie: str | None = Cookie(default=None, alias=GUEST_COOKIE),
        user: dict[str, str] | None = Depends(optional_user),
        repository: ProjectStore = Depends(get_project_store),
    ) -> ProjectSession:
        """A project with an example's tables, charts and figure. Its job tells when it is ready."""
        store = research.available()
        title = example_title(slug, body.locale)
        project_id = uuid4().hex

        def build(progress: Callable[[float], None]) -> None:
            # One of the two places for the whole example, but the lock for one chart at a time:
            # a table pasted in another window is saved between two of them.
            with tiff_work(research.slots, nullcontext()):
                figure = build_example(
                    store,
                    project_id,
                    slug,
                    body.locale,
                    app.state.evict_research_scene,
                    progress,
                    research.execution,
                )
            if figure is not None:
                app.state.figure_jobs.save(project_id, figure)

        return start_project(
            repository,
            response,
            user,
            guest_cookie,
            idempotency_key,
            project_id=project_id,
            title=title,
            source=SourceFile(
                name=getattr(EXAMPLE_SOURCE, body.locale),
                kind="example",
                size=0,
                media_type="text/tab-separated-values",
            ),
            request=f"{slug}:{body.locale}",
            build=build,
            background_tasks=background_tasks,
        )

    return app


app = create_app()
