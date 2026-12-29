"""FastAPI application implementing the LabViz V2 API contract."""

from __future__ import annotations

import logging
import secrets
import time
import weakref
from typing import Any, cast
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import (
    __version__,
    auth_routes,
    classic_routes,
    export_routes,
    http_access,
    project_file_routes,
    project_routes,
    research_chart_routes,
    research_figure_routes,
    research_reuse_routes,
    research_routes,
    share_routes,
    system_routes,
    table_project_routes,
    workbook_routes,
)
from .analysis_memo import AnalysisMemo
from .auth import AuthRepository, AuthService, build_auth_service
from .cancellation import ExportOperations
from .client_identity import ClientIdentityResolver
from .config import Settings
from .http_access import API_PREFIX, LOCAL_COOKIE, LOCAL_USER_ID
from .http_problems import add_problem_handlers
from .installed_profile import DATA_EPOCH, InstalledProfile, ProfileLock, environment_profile
from .local_schema import prepare_local_database
from .persistence import ProjectStore, build_project_store
from .problem_log import ProblemLog, ProblemRecorder
from .repository import ProjectRepository
from .research_store import ResearchStore
from .research_work import ResearchWork
from .source_data_routes import register_source_data_routes
from .upkeep import upkeep

LOGGER = logging.getLogger(__name__)


def open_profile(settings: Settings) -> tuple[InstalledProfile | None, ProfileLock | None]:
    """The installed profile, if LabViz runs as one, and the lock that keeps others out of it."""
    installed = environment_profile()
    installed_guard = None
    if installed:
        if (
            not settings.local_access_key
            or settings.persistence_backend != "sqlite"
            or settings.object_storage_backend != "local"
            or settings.database_path.resolve() != installed.data / "labviz.db"
            or settings.object_storage_root.resolve() != installed.data / "objects"
        ):
            raise ValueError("Installed settings must match the authenticated local profile.")
        installed_guard = installed.lock()
        if installed.epoch() > DATA_EPOCH:
            installed_guard.close()
            raise ValueError("Newer data requires a compatible runtime or a verified older backup.")
        if not settings.database_path.exists():
            # Before the database is there: a first start cut off after it would leave data
            # without an epoch, which no later start opens.
            installed.set_epoch(DATA_EPOCH)
    return installed, installed_guard


def add_request_context(app: FastAPI, settings: Settings) -> None:
    """The local session that every address needs, the headers of every answer, and its log line."""

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("X-Request-ID", uuid4().hex)
        started = time.perf_counter()
        if settings.local_access_key and request.url.path.startswith(API_PREFIX):
            public_paths = {
                f"{API_PREFIX}/health",
                f"{API_PREFIX}/ready",
                f"{API_PREFIX}/local/session",
            }
            if request.url.path not in public_paths:
                token = request.cookies.get(LOCAL_COOKIE, "")
                if not secrets.compare_digest(token, settings.local_access_key):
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


def create_app(
    settings: Settings | None = None,
    repository: ProjectRepository | None = None,
    auth_service: AuthService | None = None,
    project_store: ProjectStore | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    installed, installed_guard = open_profile(settings)
    resolved_repository = repository or ProjectRepository(
        settings.database_path, settings.project_ttl_seconds
    )
    if settings.persistence_backend == "sqlite":
        prepare_local_database(resolved_repository.database_path)
        if installed and installed.epoch() != DATA_EPOCH:
            # Claim this runtime's epoch only once every migration has run: a profile left
            # half-migrated must stay readable by the release that wrote it.
            installed.set_epoch(DATA_EPOCH)
    resolved_project_store = project_store or build_project_store(settings, resolved_repository)
    resolved_auth_repository = cast(
        AuthRepository,
        (
            resolved_project_store
            if settings.persistence_backend == "postgresql"
            else resolved_repository
        ),
    )
    resolved_auth = auth_service or build_auth_service(settings, resolved_auth_repository)
    problems = ProblemLog(installed.root / "logs" / "problems.json" if installed else None)
    app = FastAPI(
        title="LabViz API",
        version=__version__,
        description="Processing, quality review, chart export, history, sharing, and auth.",
        lifespan=upkeep(
            settings,
            resolved_project_store,
            resolved_repository.database_path,
            installed,
            installed_guard,
            problems,
        ),
    )
    # What the routes work with; `http_access` hands the first of them out.
    app.state.settings = settings
    app.state.repository = resolved_repository
    app.state.project_store = resolved_project_store
    app.state.auth_repository = resolved_auth_repository
    app.state.auth_service = resolved_auth
    app.state.client_identity = ClientIdentityResolver(settings)
    app.state.installed = installed
    app.state.problems = problems
    app.state.analyses = AnalysisMemo()
    app.state.export_operations = ExportOperations()
    # Research data are additive SQLite tables; with PostgreSQL there are none.
    app.state.research = ResearchWork(
        ResearchStore(settings.database_path) if settings.persistence_backend == "sqlite" else None
    )
    if installed_guard is not None:
        weakref.finalize(app, installed_guard.close)
    app.add_middleware(ProblemRecorder, log=problems)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    add_request_context(app, settings)
    add_problem_handlers(app)

    for routes in (
        system_routes,
        classic_routes,
        project_routes,
        auth_routes,
        share_routes,
        export_routes,
        table_project_routes,
        project_file_routes,
        research_routes,
        research_chart_routes,
        research_figure_routes,
        research_reuse_routes,
        workbook_routes,
    ):
        app.include_router(routes.router)
    register_source_data_routes(app, settings, http_access.optional_user, LOCAL_USER_ID)
    return app


app = create_app()
