"""Private local figure layouts, frozen artifacts and restartable generation."""

from __future__ import annotations

import gc
from collections.abc import Callable
from time import perf_counter
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi import Path as PathParameter
from fastapi.responses import Response
from pydantic import Field
from pydantic_core import to_json

from .cancellation import OPERATION_ID_PATTERN, CancelResponse
from .figure_spec import AnyFigure, FigureBoardSpec
from .http_access import GuestCookie, OptionalUser, require_project_access
from .preflight import PreflightReport
from .processing import ProcessingError
from .refusals import PreparationError, readable
from .research_brought_charts import bring_chart, brought_charts, origin_view
from .research_chart_store import chart_rows
from .research_contract import ResearchModel
from .research_count_chart import CountChartRequest, count_source
from .research_figure_board import (
    board_preflight,
    board_sources,
    interaction,
    list_boards,
    read_board,
    save_board,
)
from .research_figure_moves import FigureMove
from .research_figure_render import render_board
from .research_figure_sources import legacy_snapshot
from .research_figure_store import (
    artifact_row,
    is_drawn,
    read_panel_plan,
    save_source,
    source_rows,
    source_with_result,
)
from .research_preview import preview_png
from .research_survival_chart import SurvivalChartRequest, survival_source
from .research_tiff import DEFAULT_TIFF_DPI, tiff_resolution
from .research_work import ProjectRows, ResearchWork, Work
from .saved_work import chart_choices, panel_kind

router = APIRouter()


def interaction_response(data: dict[str, Any]) -> Response:
    # Immutable JSON primitives bypass recursive FastAPI jsonable_encoder work.
    return Response(
        to_json(data),
        media_type="application/json",
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/api/v1/projects/{project_id}/research/figure-boards")
def history(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return list_boards(work.available(), project_id)


@router.post("/api/v1/projects/{project_id}/research/figure-boards")
def save(
    project_id: str,
    body: AnyFigure,
    response: Response,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    defer_artifacts: bool = Query(default=False, alias="deferArtifacts"),
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    figures = work.available_figures()
    if defer_artifacts:
        started = perf_counter()
        view = figures.jobs.save(project_id, body)
        repository.mark_changed(project_id)
        response.status_code = 202
        response.headers["Server-Timing"] = (
            f"durableLayout;dur={(perf_counter() - started) * 1000:.2f}"
        )
        return view
    large = False
    try:
        with work.turn():
            figures.evict()
            timings: dict[str, float] = {}
            view = save_board(
                work.available(),
                project_id,
                body,
                lambda identifier, scene: figures.remember(project_id, identifier, scene),
                timings,
                batch_sources=True,
            )
            repository.mark_changed(project_id)
            large = sum(panel["observations"] for panel in view["panels"]) > 20_000
            response.headers["Server-Timing"] = ", ".join(
                f"{key};dur={value:.2f}" for key, value in timings.items()
            )
            return view
    finally:
        if large:
            gc.collect()


@router.post("/api/v1/projects/{project_id}/research/figure-drafts")
def draft(
    project_id: str,
    body: AnyFigure,
    session: Annotated[str, Query(pattern=OPERATION_ID_PATTERN)],
    sequence: Annotated[int, Query(ge=0)],
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> Response:
    """Draw a figure that is not saved. A newer draft of the same editor ends this one."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    figures = work.available_figures()
    # The figure is saved, and its files are drawn, a moment after the last change.
    work.exports.warm()
    return interaction_response(figures.drafts.render(project_id, session, sequence, body))


@router.post("/api/v1/projects/{project_id}/research/figure-moves")
def move(
    project_id: str,
    body: FigureMove,
    session: Annotated[str, Query(pattern=OPERATION_ID_PATTERN)],
    sequence: Annotated[int, Query(ge=0)],
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> Response:
    """Move a part of a draft, and draw it there. Takes its turn among the editor's drafts."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    figures = work.available_figures()
    return interaction_response(figures.drafts.render(project_id, session, sequence, body))


@router.post(
    "/api/v1/projects/{project_id}/research/figure-boards/{board_id}/retry", status_code=202
)
def retry(
    project_id: str,
    board_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    figures = work.available_figures()
    view = figures.jobs.retry(project_id, board_id)
    repository.mark_changed(project_id)
    return view


@router.post("/api/v1/projects/{project_id}/research/figure-boards/{board_id}/cancel")
def cancel(
    project_id: str,
    board_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> CancelResponse:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    figures = work.available_figures()
    return {"status": figures.jobs.cancel(project_id, board_id)}


@router.get("/api/v1/projects/{project_id}/research/figure-boards/{board_id}")
def read(
    project_id: str,
    board_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return read_board(work.available(), project_id, board_id)


@router.get("/api/v1/projects/{project_id}/research/figure-sources")
def catalog(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, Any]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active = work.available()
    brought = brought_charts(active, project_id)

    def offered(row: Any, spec: dict[str, Any], legacy: bool) -> dict[str, Any]:
        return {
            "id": row["id"],
            "revisionId": row["revision_id"],
            "createdAt": row["created_at"],
            "spec": spec,
            "legacy": legacy,
            **origin_view(brought.get(row["id"])),
        }

    def captured(row: Any) -> dict[str, Any]:
        return offered(row, {"kind": panel_kind(row["kind"]), "title": row["title"]}, True)

    listed, later = readable(
        chart_rows(active, project_id),
        lambda row: offered(row, chart_choices(row["spec_json"]), False),
    )
    more, also_later = readable(source_rows(active, project_id), captured)
    return {"charts": listed + more, "later": later + also_later}


@router.post("/api/v1/projects/{project_id}/research/figure-sources")
def capture(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    panel: int = Query(default=1, ge=1, le=4),
    sample_field: str | None = Query(default=None, alias="sampleField", max_length=128),
    guest_token: GuestCookie = None,
) -> dict[str, str]:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active = work.available()
    with work.turn():
        work.available_figures().evict()
        try:
            # Sample linkage needs one scalar, not both complete revision snapshots.
            namespace = active.sample_namespace(project_id)
            result = legacy_snapshot(repository, project_id, panel, sample_field, namespace)
            # Validate renderability before retaining the immutable source.
            render_board([result], FigureBoardSpec(panel_chart_ids=["validation"]))
        except ProcessingError as error:
            raise PreparationError(
                "figure-capture-failed", str(error), detail=str(error)
            ) from error
        identifier = save_source(active, project_id, result)
        repository.mark_changed(project_id)
        large = len(result["rows"]) > 20_000
        del result
        if large:
            gc.collect()
        return {"id": identifier}


class ChartOfProject(ResearchModel):
    project_id: str = Field(max_length=64)
    chart_id: str = Field(max_length=64)


@router.post("/api/v1/projects/{project_id}/research/figure-sources/project")
def bring(
    project_id: str,
    body: ChartOfProject,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, str]:
    """Copy a chart of another project of the same person, so that a figure can hold it."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    require_project_access(repository, body.project_id, user, guest_token, ready=True)
    identifier = bring_chart(work.available(), project_id, body.project_id, body.chart_id)
    repository.mark_changed(project_id)
    return {"id": identifier}


def capture_table_chart(
    work: ResearchWork, project_id: str, repository: Any, freeze: Callable[[], dict[str, Any]]
) -> dict[str, str]:
    """Save the chart of a table, unless a figure of the project can already choose it."""
    active = work.available()
    with work.turn():
        frozen = freeze()
        same = source_with_result(active, project_id, frozen["resultSha256"])
        if same is not None:
            return {"id": same}
        identifier = save_source(active, project_id, frozen)
        repository.mark_changed(project_id)
        return {"id": identifier}


@router.post("/api/v1/projects/{project_id}/research/figure-sources/counts")
def capture_counts(
    project_id: str,
    body: CountChartRequest,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, str]:
    """Freeze the count chart of a table so that a figure can hold it."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return capture_table_chart(work, project_id, repository, lambda: count_source(body.new()))


@router.post("/api/v1/projects/{project_id}/research/figure-sources/survival")
def capture_survival(
    project_id: str,
    body: SurvivalChartRequest,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> dict[str, str]:
    """Freeze the survival chart of a table so that a figure can hold it."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return capture_table_chart(work, project_id, repository, lambda: survival_source(body.new()))


@router.get("/api/v1/projects/{project_id}/research/figure-boards/{board_id}/artifact/{format}")
def artifact(
    project_id: str,
    board_id: str,
    format: Literal["svg", "png", "pdf", "tiff"],
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    dpi: str = "600",
    download: bool = False,
    preview: bool = False,
    preview_width: int = Query(default=1400, ge=160, le=1400, alias="previewWidth"),
    guest_token: GuestCookie = None,
) -> Response:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active = work.available()
    if format == "tiff":
        resolution = tiff_resolution(dpi)
        with work.place():
            with work.execution:
                panels, spec, layers = board_sources(
                    active, project_id, read_board(active, project_id, board_id)
                )
            artifacts, _ = work.exports.run(
                None, render_board, panels, spec, layers=layers, tiff_dpi=resolution
            )
            payload = artifacts["tiff"]
    else:
        payload = artifact_row(active, project_id, board_id, format)[format]
    if preview and format == "png" and not download:
        payload = preview_png(project_id, board_id, payload, preview_width)
    return Response(
        payload,
        media_type={
            "svg": "image/svg+xml",
            "png": "image/png",
            "pdf": "application/pdf",
            "tiff": "image/tiff",
        }[format],
        headers={
            "Cache-Control": "private, no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
            "Content-Disposition": (
                f'{"attachment" if download else "inline"}; filename="figure-{board_id}.{format}"'
            ),
        },
    )


@router.get("/api/v1/projects/{project_id}/research/figure-boards/{board_id}/plans/{panel}")
def panel_plan(
    project_id: str,
    board_id: str,
    panel: Annotated[str, PathParameter(pattern="^[A-Za-z]$")],
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> Response:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    return Response(
        read_panel_plan(work.available(), project_id, board_id, panel),
        media_type="application/json",
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/api/v1/projects/{project_id}/research/figure-boards/{board_id}/preflight")
def preflight(
    project_id: str,
    board_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    width_mm: float | None = Query(default=None, alias="widthMm", gt=0, le=2000),
    tiff_dpi: str = Query(default=str(DEFAULT_TIFF_DPI), alias="tiffDpi"),
    guest_token: GuestCookie = None,
) -> PreflightReport:
    """Check saved artifacts at native size or a proportionally resized placement."""
    figures = work.figures
    # Before the access check, so that a deletion after it is noticed.
    generation = figures.check_generation() if figures else 0
    require_project_access(repository, project_id, user, guest_token, ready=True)
    key = (project_id, board_id, width_mm, tiff_resolution(tiff_dpi))
    figures = work.available_figures()
    if (kept := figures.kept_check(key)) is not None:
        return kept
    with work.turn():
        if (kept := figures.kept_check(key)) is not None:
            return kept
        report = board_preflight(work.available(), *key)
        figures.keep_check(key, report, generation)
        return report


@router.get("/api/v1/projects/{project_id}/research/figure-boards/{board_id}/interaction")
def inspect(
    project_id: str,
    board_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    mark: str | None = None,
    row: str | None = None,
    offset: int = Query(default=0, ge=0),
    query: str = Query(default="", max_length=200),
    descending: bool = False,
    highlights_only: bool = Query(default=False, alias="highlightsOnly"),
    guest_token: GuestCookie = None,
) -> Response:
    require_project_access(repository, project_id, user, guest_token, ready=True)
    active = work.available()
    if not is_drawn(active, project_id, board_id):
        raise PreparationError("figure-not-found", "This composed figure is not available.")
    return interaction_response(
        work.available_figures().look(
            project_id,
            board_id,
            lambda scene, index: interaction(
                scene, mark, row, offset, query, descending, index, highlights_only=highlights_only
            ),
        )
    )
