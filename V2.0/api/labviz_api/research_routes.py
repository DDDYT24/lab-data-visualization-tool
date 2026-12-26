"""Local research API. Existing project ownership checks run before every operation."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Coroutine
from typing import Any, Literal, NamedTuple

from fastapi import Cookie, Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from .cancellation import WorkTurn
from .config import Settings
from .preflight import PreflightReport, inspect_chart
from .prism_files import read_prism
from .refusals import PreparationError
from .research_chart_render import draw_plan
from .research_chart_routes import register_chart_routes
from .research_contract import ResearchModel
from .research_count_chart import CountChartRequest, count_chart
from .research_dataset import version_sources
from .research_figure_routes import register_figure_routes
from .research_preparation import LIMITS, PreparationPlan, parse_sources, prepare
from .research_reuse_routes import register_reuse_routes
from .research_rows import count, observation_page, sample_page
from .research_store import ResearchStore, current_view, present
from .research_survival_chart import SurvivalChartRequest, survival_chart
from .research_tables import (
    PASTED_NAME,
    TableRequest,
    from_table,
    is_chart_table,
    read_pasted,
    saved_table,
)
from .research_tiff import DEFAULT_TIFF_DPI, tiff_resolution
from .saved_work import content
from .workbook_files import read_workbook
from .workbook_routes import register_workbook_routes


class ResearchWork(NamedTuple):
    """What work outside these routes shares with them: the store and the turn to run in."""

    available: Callable[[], ResearchStore]
    slots: threading.BoundedSemaphore
    execution: WorkTurn


class ApplyResearch(ResearchModel):
    token: str
    expected_revision: str | None = None


class MoveResearch(ResearchModel):
    direction: Literal["undo", "redo"]
    expected_revision: str


class PreviewRoute(APIRoute):
    """Names the reason when the plan, a form field, is larger than the 1 MiB the parser takes.

    Only the exclusions grow with the data: about 12,000 of them with short reasons.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def named(request: Request) -> Response:
            try:
                return await handle(request)
            except HTTPException as error:
                cause = error.__context__
                if isinstance(cause, MultiPartException) and "maximum size" in cause.message:
                    raise PreparationError(
                        "exclusion-size", "The exclusions and their reasons exceed 1 MB."
                    ) from error
                raise

        return named


def register_research_routes(
    app: FastAPI,
    settings: Settings,
    repository_dependency: Callable[..., Any],
    user_dependency: Callable[..., Any],
    require_access: Callable[..., Any],
    guest_cookie: str,
) -> ResearchWork:
    # This first local feature uses additive SQLite sidecars; PostgreSQL routes stay unchanged.
    store = (
        ResearchStore(settings.database_path) if settings.persistence_backend == "sqlite" else None
    )
    user_dep = Depends(user_dependency)
    repository_dep = Depends(repository_dependency)
    upload_dep = File(default=None)
    file_dep = File()
    slots = threading.BoundedSemaphore(2)
    execution = WorkTurn()

    @app.exception_handler(PreparationError)
    async def research_error(_request: Any, error: PreparationError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content=error.body())

    def available() -> ResearchStore:
        if store is None:
            raise PreparationError(
                "research-local-only",
                "Research preparation is currently available in the local SQLite profile.",
            )
        return store

    @app.get("/api/v1/projects/{project_id}/research")
    def read_research(
        project_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        if store is None:
            return {
                "schemaVersion": 1,
                "supported": False,
                "revisionId": None,
                "canUndo": False,
                "canRedo": False,
                "data": None,
            }
        return current_view(store, project_id)

    @app.get("/api/v1/projects/{project_id}/research/page")
    def read_research_page(
        project_id: str,
        kind: Literal["observations", "samples"] = "observations",
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=200),
        token: str | None = None,
        revision: str | None = None,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active_store = available()
        if token:
            with active_store.connect() as connection:
                row = connection.execute(
                    "SELECT prepared_json FROM research_drafts WHERE project_id=? AND token=?",
                    (project_id, token),
                ).fetchone()
            if row is None:
                raise PreparationError(
                    "preview-expired", "This preview has expired. Preview again."
                )
        else:
            # An applied revision pages its rows instead of parsing the whole snapshot.
            with active_store.connect() as connection:
                head = connection.execute(
                    "SELECT revision_id FROM research_heads WHERE project_id=?", (project_id,)
                ).fetchone()
                if head is None or head["revision_id"] != revision:
                    raise PreparationError(
                        "research-conflict", "The revision changed. Reload research."
                    )
                page = (observation_page if kind == "observations" else sample_page)(
                    connection, head["revision_id"], offset, limit
                )
                return {
                    "kind": kind,
                    "offset": offset,
                    "total": count(connection, head["revision_id"], kind),
                    "observations": page if kind == "observations" else [],
                    "samples": page if kind == "samples" else [],
                }
        prepared = json.loads(row["prepared_json"])
        return {
            "kind": kind,
            "offset": offset,
            "total": len(prepared[kind]),
            "observations": prepared[kind][offset : offset + limit]
            if kind == "observations"
            else [],
            "samples": prepared[kind][offset : offset + limit] if kind == "samples" else [],
        }

    @app.post("/api/v1/projects/{project_id}/research/inspect")
    def inspect_sources(
        project_id: str,
        files: list[UploadFile] = upload_dep,
        replicates: bool = Query(default=False),
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        if not files or len(files) > LIMITS["filesPerImport"]:
            raise PreparationError("file-count-limit", "Choose between one and five files.")
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                inputs = []
                total = 0
                for file in files:
                    payload = file.file.read(LIMITS["singleFileBytes"] + 1)
                    total += len(payload)
                    if total > LIMITS["aggregateBytes"]:
                        raise PreparationError(
                            "aggregate-byte-limit", "Combined inputs exceed 100 MiB."
                        )
                    inputs.append((file.filename or "data.csv", payload))
                raw = parse_sources(project_id, inputs, replicates=replicates)
                return {
                    "columns": raw["columns"],
                    "sources": raw["sources"],
                    "rows": len(raw["rows"]),
                }
        finally:
            slots.release()

    def preview_research(
        project_id: str,
        plan_json: str = Form(alias="plan"),
        expected_revision: str | None = Form(default=None, alias="expectedRevision"),
        batch_label: str | None = Form(default=None, alias="batchLabel", max_length=128),
        files: list[UploadFile] | None = upload_dep,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active_store = available()
        try:
            plan = PreparationPlan.model_validate_json(plan_json)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"])
            raise PreparationError(
                "invalid-research-plan", str(exc), detail=f"{where}: {first['msg']}"
            ) from exc
        if not slots.acquire(blocking=False):
            raise PreparationError(
                "research-busy", "One research job is running and one is pending. Retry shortly."
            )
        try:
            with execution:
                if files:
                    if len(files) > LIMITS["filesPerImport"]:
                        raise PreparationError("file-count-limit", "Choose at most five files.")
                    inputs = []
                    total = 0
                    for file in files:
                        payload = file.file.read(LIMITS["singleFileBytes"] + 1)
                        total += len(payload)
                        if total > LIMITS["aggregateBytes"]:
                            raise PreparationError(
                                "aggregate-byte-limit", "The combined input exceeds 100 MiB."
                            )
                        inputs.append((file.filename or "data.csv", payload))
                    raw = parse_sources(
                        project_id, inputs, batch=(batch_label or "").strip() or None
                    )
                else:
                    with active_store.connect() as connection:
                        head = connection.execute(
                            "SELECT revision_id FROM research_heads WHERE project_id=?",
                            (project_id,),
                        ).fetchone()
                        if head is None:
                            raise PreparationError(
                                "research-input-required",
                                "Choose source files for the first research revision.",
                            )
                        raw = active_store.raw(connection, project_id, head["revision_id"])
                prepared = prepare(raw, plan)
                token = active_store.stage(project_id, expected_revision, raw, prepared)
                return {
                    "token": token,
                    "expectedRevision": expected_revision,
                    "data": present(prepared),
                }
        finally:
            slots.release()

    app.router.add_api_route(
        "/api/v1/projects/{project_id}/research/preview",
        preview_research,
        methods=["POST"],
        route_class_override=PreviewRoute,
    )

    @app.post("/api/v1/projects/{project_id}/research/table")
    def read_table(
        project_id: str,
        body: TableRequest,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        """Read a grid as a preparation plan, count table or time-to-event rows."""
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        return read_pasted(body, project_id)

    @app.post("/api/v1/projects/{project_id}/research/prism")
    def read_prism_file(
        project_id: str,
        file: UploadFile = file_dep,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        """The data tables of a Prism file, to show in the grid; nothing is stored."""
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                return read_prism(
                    file.filename or "data.pzfx", file.file.read(LIMITS["singleFileBytes"] + 1)
                )
        finally:
            slots.release()

    @app.post("/api/v1/projects/{project_id}/research/workbook")
    def read_workbook_file(
        project_id: str,
        file: UploadFile = file_dep,
        sheet: str | None = Form(default=None, max_length=255),
        header_row: int | None = Form(
            default=None, alias="headerRow", ge=1, le=LIMITS["aggregateRows"] + 1
        ),
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        """A sheet of an Excel workbook as TSV text, to use as a source file; nothing is stored."""
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                payload = file.file.read(LIMITS["singleFileBytes"] + 1)
                return read_workbook(file.filename or "data.xlsx", payload, sheet, header_row)
        finally:
            slots.release()

    @app.post("/api/v1/projects/{project_id}/research/table/chart", response_model=None)
    def count_table_chart(
        project_id: str,
        body: CountChartRequest | SurvivalChartRequest,
        format: Literal["png", "svg", "pdf", "tiff"] | None = None,
        dpi: str = "600",
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any] | Response:
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        resolution = tiff_resolution(dpi) if format == "tiff" else DEFAULT_TIFF_DPI
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                if isinstance(body, SurvivalChartRequest):
                    chart, filename = survival_chart(body.new()), "survival-chart"
                else:
                    chart, filename = count_chart(body.new()), "count-chart"
                if format is None:
                    return chart
                plan = chart["plan"]
                media = {
                    "png": "image/png",
                    "svg": "image/svg+xml",
                    "pdf": "application/pdf",
                    "tiff": "image/tiff",
                }
                return Response(
                    draw_plan(plan, formats=(format,), tiff_dpi=resolution)[format],
                    media_type=media[format],
                    headers={
                        "Content-Disposition": f'attachment; filename="{filename}.{format}"',
                        "X-LabViz-Plan-Hash": plan["planHash"],
                    },
                )
        finally:
            slots.release()

    @app.post("/api/v1/projects/{project_id}/research/table/chart/preflight")
    def table_chart_preflight(
        project_id: str,
        body: CountChartRequest | SurvivalChartRequest,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> PreflightReport:
        """Inspect the exports of a count or survival chart, which is drawn on request."""
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                chart = (
                    survival_chart(body.new())
                    if isinstance(body, SurvivalChartRequest)
                    else count_chart(body.new())
                )
                return inspect_chart(
                    plan=chart["plan"],
                    sources={},
                    **draw_plan(chart["plan"]),
                    width_mm=None,
                    tiff_dpi=DEFAULT_TIFF_DPI,
                )
        finally:
            slots.release()

    @app.get("/api/v1/projects/{project_id}/research/table")
    def read_saved_table(
        project_id: str,
        revision: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        """The table a revision was pasted or typed from, or null for files."""
        require_access(repository, project_id, user, guest_token, ready=True)
        active_store = available()
        with active_store.connect() as connection:
            head = connection.execute(
                "SELECT revision_id FROM research_heads WHERE project_id=?", (project_id,)
            ).fetchone()
            version = active_store.revision(connection, project_id, revision)
            plan = content(version["plan_json"])
            # A counts or survival table is kept beside the current data.
            current = head is not None and head["revision_id"] == revision
            if not current and not is_chart_table(plan):
                raise PreparationError(
                    "research-conflict", "The revision changed. Reload research."
                )
            # Only a pasted table is read whole; a large file is never loaded here.
            names = [
                item["name"] for item in version_sources(connection, version["dataset_version_id"])
            ]
            if names != [PASTED_NAME] or not from_table(plan):
                return {"table": None}
            raw = active_store.raw(connection, project_id, revision)
        return {"table": saved_table(raw, plan)}

    @app.post("/api/v1/projects/{project_id}/research/apply")
    def apply_research(
        project_id: str,
        body: ApplyResearch,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active_store = available()
        active_store.apply(project_id, body.token, body.expected_revision)
        repository.mark_changed(project_id)
        return current_view(active_store, project_id)

    @app.post("/api/v1/projects/{project_id}/research/history")
    def move_research(
        project_id: str,
        body: MoveResearch,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active_store = available()
        active_store.move(project_id, body.expected_revision, body.direction)
        repository.mark_changed(project_id)
        return current_view(active_store, project_id)

    register_chart_routes(
        app,
        store,
        available,
        user_dep,
        repository_dep,
        require_access,
        guest_cookie,
        slots,
        execution,
    )

    register_figure_routes(
        app,
        store,
        available,
        user_dep,
        repository_dep,
        require_access,
        guest_cookie,
        slots,
        execution,
    )

    register_reuse_routes(
        app,
        store,
        available,
        user_dep,
        repository_dep,
        require_access,
        guest_cookie,
        slots,
        execution,
    )

    register_workbook_routes(
        app,
        available,
        user_dep,
        repository_dep,
        require_access,
        guest_cookie,
        slots,
        execution,
    )

    return ResearchWork(available, slots, execution)
