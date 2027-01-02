"""Local research API. Existing project ownership checks run before every operation."""

from __future__ import annotations

import json
from collections.abc import Callable, Coroutine
from typing import Any, Literal

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from .http_access import GuestCookie, OptionalUser, require_project_access, without_file
from .preflight import PreflightReport, inspect_chart
from .prism_files import read_prism
from .refusals import PreparationError
from .research_chart_render import draw_plan
from .research_contract import ResearchModel
from .research_preparation import PreparationPlan, parse_sources, prepare
from .research_store import current_view, present
from .research_tables import (
    TableCells,
    TableRequest,
    from_table,
    grid,
    is_chart_table,
    read_pasted,
    saved_table,
)
from .research_tiff import DEFAULT_TIFF_DPI, tiff_resolution
from .research_work import ProjectRows, Work
from .saved_work import recipe
from .table_charts import TableChartRequest, requested
from .table_labels import labels_in_files, read_labels, refuse_labels, unread_labels
from .table_projects import saved_title
from .table_proposal import (
    are_records,
    names_and_values,
    one_name_each,
    propose_table,
    proposed_roles,
)
from .table_rules import LIMITS, PASTED_NAME
from .workbook_files import read_workbook

router = APIRouter()
UPLOADS = File(default=None)
UPLOAD = File()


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


@router.get("/api/v1/projects/{project_id}/research")
def read_research(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    if work.store is None:
        return {
            "schemaVersion": 1,
            "supported": False,
            "revisionId": None,
            "canUndo": False,
            "canRedo": False,
            "data": None,
        }
    return current_view(work.store, project_id)


@router.get("/api/v1/projects/{project_id}/research/page")
def read_research_page(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    kind: Literal["observations", "samples"] = "observations",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    token: str | None = None,
    revision: str | None = None,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active_store = work.available()
    if token:
        prepared = json.loads(active_store.staged(project_id, token))
    else:
        page, total = active_store.page(project_id, revision, kind, offset, limit)
        return {
            "kind": kind,
            "offset": offset,
            "total": total,
            "observations": page if kind == "observations" else [],
            "samples": page if kind == "samples" else [],
        }
    return {
        "kind": kind,
        "offset": offset,
        "total": len(prepared[kind]),
        "observations": prepared[kind][offset : offset + limit] if kind == "observations" else [],
        "samples": prepared[kind][offset : offset + limit] if kind == "samples" else [],
    }


@router.post("/api/v1/projects/{project_id}/research/inspect")
def inspect_sources(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    files: list[UploadFile] = UPLOADS,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    if not files or len(files) > LIMITS["filesPerImport"]:
        raise PreparationError("file-count-limit", "Choose between one and five files.")
    with work.turn():
        inputs = []
        total = 0
        for file in files:
            payload = file.file.read(LIMITS["singleFileBytes"] + 1)
            total += len(payload)
            if total > LIMITS["aggregateBytes"]:
                raise PreparationError("aggregate-byte-limit", "Combined inputs exceed 100 MiB.")
            inputs.append((file.filename or "data.csv", payload))
        raw = parse_sources(project_id, inputs)
        labelled = labels_in_files(raw, None)
        names = [name for name in raw["columns"] if not name.startswith("__labviz_")]
        return {
            "columns": raw["columns"],
            "sources": raw["sources"],
            "rows": len(raw["rows"]),
            "proposal": proposed_roles(raw),
            # Files with rows below their names that may be labels. One alone is read as a table,
            # where the user says what they are.
            **({"labelled": labelled} if labelled else {}),
            **(
                {"cells": [names, *([row["cells"][name] for name in names] for row in raw["rows"])]}
                if labelled and len(inputs) == 1
                else {}
            ),
        }


def preview_research(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    plan_json: str = Form(alias="plan"),
    expected_revision: str | None = Form(default=None, alias="expectedRevision"),
    batch_label: str | None = Form(default=None, alias="batchLabel", max_length=128),
    files: list[UploadFile] | None = UPLOADS,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active_store = work.available()
    try:
        plan = PreparationPlan.model_validate_json(plan_json)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise PreparationError(
            "invalid-research-plan", str(exc), detail=f"{where}: {first['msg']}"
        ) from exc
    with work.turn():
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
            raw = parse_sources(project_id, inputs, batch=(batch_label or "").strip() or None)
            # Of a table from the grid it was asked there.
            if not from_table(plan.model_dump(mode="json", by_alias=True)):
                refuse_labels(raw, plan.data_rows)
        else:
            head = active_store.head(project_id)
            if head is None:
                raise PreparationError(
                    "research-input-required",
                    "Choose source files for the first research revision.",
                )
            raw = active_store.read_raw(project_id, head)
        prepared = prepare(raw, plan)
        token = active_store.stage(project_id, expected_revision, raw, prepared)
        return {
            "token": token,
            "expectedRevision": expected_revision,
            "data": present(prepared),
        }


router.add_api_route(
    "/api/v1/projects/{project_id}/research/preview",
    preview_research,
    methods=["POST"],
    route_class_override=PreviewRoute,
)


@router.post("/api/v1/projects/{project_id}/research/table")
def read_table(
    project_id: str,
    body: TableRequest,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    """Read a grid as a preparation plan, count table or time-to-event rows."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    return read_pasted(body, project_id)


@router.post("/api/v1/projects/{project_id}/research/table/proposal")
def propose_reading(
    project_id: str,
    body: TableCells,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    """How a pasted grid seems to be meant, and its first chart; nothing is stored."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    rows = grid(TableRequest(table_type="column", cells=body.cells))
    asked = body.roles is not None or unread_labels(rows, body.data_rows)
    if asked and (reading := read_labels(rows, body.roles, body.names)):
        found = reading.proposal
        return {
            "tableType": found.table_type,
            "kind": found.kind,
            **({"replicates": found.replicates} if found.replicates else {}),
            "header": reading.names,
            # Shown to be confirmed: nothing is drawn of the table before.
            "labels": {
                "roles": reading.roles,
                "groups": [{"label": label, "columns": at} for label, at in reading.groups],
                "clear": reading.clear,
                **({"measure": reading.measure} if reading.measure else {}),
                "refusal": reading.refusal,
            },
        }
    header = None
    if repeats := one_name_each(rows):
        header = repeats
        rows = [header, *rows[1:]]
    found, long = propose_table(rows), names_and_values(rows)
    plain = found.table_type in ("column", "grouped") and not found.replicates
    return {
        "tableType": found.table_type,
        "kind": found.kind,
        # Only where the headers say what stands beside a value.
        **({"replicates": found.replicates} if found.replicates else {}),
        **({"header": header} if header else {}),
        **({"long": long} if long else {}),
        **({"records": True} if plain and are_records(rows) else {}),
    }


@router.post("/api/v1/projects/{project_id}/research/prism")
def read_prism_file(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    file: UploadFile = UPLOAD,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    """The data tables of a Prism file, to show in the grid; nothing is stored."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    with work.turn():
        return read_prism(
            file.filename or "data.pzfx", file.file.read(LIMITS["singleFileBytes"] + 1)
        )


@router.post("/api/v1/projects/{project_id}/research/workbook")
def read_workbook_file(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    file: UploadFile = UPLOAD,
    sheet: str | None = Form(default=None, max_length=255),
    header_row: int | None = Form(
        default=None, alias="headerRow", ge=1, le=LIMITS["aggregateRows"] + 1
    ),
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    """A sheet of an Excel workbook as TSV text, to use as a source file; nothing is stored."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    with work.turn():
        payload = file.file.read(LIMITS["singleFileBytes"] + 1)
        return read_workbook(file.filename or "data.xlsx", payload, sheet, header_row)


@router.post("/api/v1/projects/{project_id}/research/table/chart", response_model=None)
def count_table_chart(
    project_id: str,
    body: TableChartRequest,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    format: Literal["png", "svg", "pdf", "tiff"] | None = None,
    dpi: str = "600",
    guest_token: GuestCookie = None,
) -> dict[str, Any] | Response:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    resolution = tiff_resolution(dpi) if format == "tiff" else DEFAULT_TIFF_DPI
    with work.place():
        with work.execution:
            table = requested(body)
            chart = table.compute(body.new())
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
            work.exports.run(None, draw_plan, plan, formats=(format,), tiff_dpi=resolution)[format],
            media_type=media[format],
            headers={
                "Content-Disposition": f'attachment; filename="{table.filename}.{format}"',
                "X-LabViz-Plan-Hash": plan["planHash"],
            },
        )


@router.post("/api/v1/projects/{project_id}/research/table/chart/preflight")
def table_chart_preflight(
    project_id: str,
    body: TableChartRequest,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> PreflightReport:
    """Inspect the exports of a count or survival chart, which is drawn on request."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
    with work.turn():
        chart = requested(body).compute(body.new())
        return inspect_chart(
            plan=chart["plan"],
            sources={},
            **draw_plan(chart["plan"]),
            width_mm=None,
            tiff_dpi=DEFAULT_TIFF_DPI,
        )


@router.get("/api/v1/projects/{project_id}/research/table")
def read_saved_table(
    project_id: str,
    revision: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    """The table a revision was pasted or typed from, or null for files."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active_store = work.available()
    plan = recipe(active_store.read_revision(project_id, revision)["plan_json"])
    # A counts or survival table is kept beside the current data.
    if active_store.head(project_id) != revision and not is_chart_table(plan):
        raise PreparationError("research-conflict", "The revision changed. Reload research.")
    # Only a pasted table is read whole; a large file is never loaded here.
    names = [item["name"] for item in active_store.dataset(project_id, revision)["sources"]]
    if names != [PASTED_NAME] or not from_table(plan):
        return {"table": None}
    raw = active_store.read_raw(project_id, revision)
    return {"table": saved_table(raw, plan)}


@router.post("/api/v1/projects/{project_id}/research/apply")
def apply_research(
    project_id: str,
    body: ApplyResearch,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    project = require_project_access(repository, project_id, user, guest_token, ready=True)
    active_store = work.available()
    active_store.apply(project_id, body.token, body.expected_revision)
    repository.mark_changed(project_id)
    view = current_view(active_store, project_id)
    if without_file(project) and (title := saved_title(active_store, project_id, project["title"])):
        repository.repository.rename_project(project_id, title)
        view["title"] = title
    return view


@router.post("/api/v1/projects/{project_id}/research/history")
def move_research(
    project_id: str,
    body: MoveResearch,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active_store = work.available()
    active_store.move(project_id, body.expected_revision, body.direction)
    repository.mark_changed(project_id)
    return current_view(active_store, project_id)
