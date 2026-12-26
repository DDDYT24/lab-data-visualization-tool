"""Owner-protected local scientific chart history, preview, data and exports."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import Cookie, FastAPI, Query
from fastapi.responses import Response
from pydantic_core import to_json

from .cancellation import OPERATION_ID_PATTERN, CancelResponse
from .plan_notes import marked_plan
from .preflight import PreflightReport, inspect_chart
from .refusals import PreparationError, readable
from .research_chart_draft import ChartDraftRequest, ChartDrafts
from .research_chart_render import draw_plan
from .research_chart_store import (
    chart_row,
    install_charts,
    read_chart_page,
    read_chart_plan,
)
from .research_charts import ScientificChartSpec
from .research_contract import ResearchModel
from .research_new_chart import save_new_chart
from .research_preview import preview_png
from .research_store import ResearchStore
from .research_tiff import DEFAULT_TIFF_DPI, tiff_resolution, tiff_work
from .research_trace import trace


class CreateScientificChart(ResearchModel):
    revision_id: str
    spec: ScientificChartSpec


def chart_header(row: Any) -> dict[str, Any]:
    spec = json.loads(row["spec_json"])
    ScientificChartSpec.stored(spec)
    return {
        "id": row["id"],
        "revisionId": row["revision_id"],
        "createdAt": row["created_at"],
        "spec": spec,
    }


def register_chart_routes(
    app: FastAPI,
    store: ResearchStore | None,
    available: Callable[[], ResearchStore],
    user_dep: Any,
    repository_dep: Any,
    require_access: Callable[..., Any],
    guest_cookie: str,
    slots: Any,
    execution: Any,
) -> None:
    drafts = None
    if store is not None:
        install_charts(store)
        drafts = app.state.chart_drafts = ChartDrafts(store, execution)

    @app.get("/api/v1/projects/{project_id}/research/charts")
    def list_charts(
        project_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active = available()
        with active.connect() as connection:
            rows = connection.execute(
                "SELECT c.id, c.revision_id, "
                "coalesce(json_extract(h.header_json, '$.spec'), "
                "json_extract(c.result_json, '$.spec')) AS spec_json, "
                "c.created_at FROM research_charts c LEFT JOIN research_panel_headers h "
                "ON h.id=c.id AND h.project_id=c.project_id "
                "WHERE c.project_id=? ORDER BY c.created_at DESC, c.id DESC",
                (project_id,),
            ).fetchall()
        charts, later = readable(rows, chart_header)
        return {"charts": charts, "later": later}

    @app.post("/api/v1/projects/{project_id}/research/charts")
    def create_chart(
        project_id: str,
        body: CreateScientificChart,
        response: Response,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        active = available()
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        large = False
        try:
            with execution:
                view, response.headers["Server-Timing"], large = save_new_chart(
                    active,
                    project_id,
                    body.revision_id,
                    body.spec,
                    app.state.evict_research_scene,
                )
                repository.mark_changed(project_id)
                return view
        finally:
            slots.release()
            if large:
                gc.collect()

    @app.post("/api/v1/projects/{project_id}/research/chart-drafts")
    def draft_chart(
        project_id: str,
        body: ChartDraftRequest,
        session: Annotated[str, Query(pattern=OPERATION_ID_PATTERN)],
        sequence: Annotated[int, Query(ge=0)],
        part: Literal["plan", "results"] = "results",
        idle: bool = False,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Response:
        """What saving this table and this chart would give; nothing is stored.

        `plan` leaves out a comparison that takes longer than the drawing and says so with
        `pending`; the same request with `results` and the same sequence then gives all of it. A
        newer draft of the same editor ends this one. An `idle` one is `superseded` too when any
        other research work is running or comes: ask again later.
        """
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        assert drafts is not None
        view, timings = drafts.answer(
            project_id, session, sequence, body, compare=part != "plan", idle=idle
        )
        return Response(
            to_json(view),
            media_type="application/json",
            headers={"Cache-Control": "private, no-store", "Server-Timing": timings},
        )

    @app.post("/api/v1/projects/{project_id}/research/chart-drafts/png")
    def draft_picture(
        project_id: str,
        body: ChartDraftRequest,
        session: Annotated[str, Query(pattern=OPERATION_ID_PATTERN)],
        sequence: Annotated[int, Query(ge=0)],
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Response:
        """The PNG saving this table and this chart would give, to copy it; nothing is stored.

        A session of its own keeps it from ending the drafts of the editor. A newer picture of the
        same session ends this one, which is then answered without content.
        """
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        assert drafts is not None
        drawn = drafts.picture(project_id, session, sequence, body)
        if drawn is None:
            return Response(status_code=204)
        picture, result_sha = drawn
        return Response(
            picture,
            media_type="image/png",
            headers={"Cache-Control": "private, no-store", "X-LabViz-Result-SHA256": result_sha},
        )

    @app.post("/api/v1/projects/{project_id}/research/chart-drafts/cancel")
    def cancel_draft(
        project_id: str,
        session: Annotated[str, Query(pattern=OPERATION_ID_PATTERN)],
        sequence: Annotated[int, Query(ge=0)],
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> CancelResponse:
        """End an editor's drafts up to this one, as when it closes or a test takes too long."""
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        assert drafts is not None
        return {"status": drafts.cancel(project_id, session, sequence)}

    @app.get("/api/v1/projects/{project_id}/research/charts/{chart_id}")
    def read_chart(
        project_id: str,
        chart_id: str,
        offset: int = Query(default=0, ge=0),
        observation: str | None = Query(default=None, max_length=128),
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> dict[str, Any]:
        require_access(repository, project_id, user, guest_token, ready=True)
        return read_chart_page(available(), project_id, chart_id, offset, observation)

    @app.get("/api/v1/projects/{project_id}/research/charts/{chart_id}/plan")
    def chart_plan(
        project_id: str,
        chart_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Response:
        require_access(repository, project_id, user, guest_token, ready=True)
        return Response(
            read_chart_plan(available(), project_id, chart_id),
            media_type="application/json",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/api/v1/projects/{project_id}/research/charts/{chart_id}/trace")
    def chart_trace(
        project_id: str,
        chart_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Response:
        """The cells behind a saved chart's points and results, as a draft names them."""
        require_access(repository, project_id, user, guest_token, ready=True)
        active = available()
        row = chart_row(active, project_id, chart_id)
        result = json.loads(row["result_json"])
        ScientificChartSpec.stored(result["spec"])
        with active.connect() as connection:
            revision = active.revision(connection, project_id, row["revision_id"])
        plan = json.loads(revision["plan_json"])
        return Response(
            to_json(trace({"plan": plan, "sources": result["sources"]}, result)),
            media_type="application/json",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/api/v1/projects/{project_id}/research/charts/{chart_id}/preflight")
    def chart_preflight(
        project_id: str,
        chart_id: str,
        width_mm: float | None = Query(default=None, alias="widthMm", gt=0, le=2000),
        tiff_dpi: str = Query(default=str(DEFAULT_TIFF_DPI), alias="tiffDpi"),
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> PreflightReport:
        """Inspect the frozen single-chart exports at native size or a resized placement."""
        require_access(repository, project_id, user, guest_token, ready=True)
        active = available()
        resolution = tiff_resolution(tiff_dpi)
        with tiff_work(slots, execution):
            plan: dict[str, Any] | None = None
            sources = {}
            try:
                plan = json.loads(read_chart_plan(active, project_id, chart_id))
            except PreparationError as error:
                if error.code != "chart-plan-missing":
                    raise
            # Group intervals already carry their type and n in the saved plan.
            if plan is not None and any(
                mark["kind"] == "errorbar" and not mark["id"].startswith("interval:")
                for mark in plan["panels"][0]["marks"]
            ):
                result = chart_row(active, project_id, chart_id, "json")["result_json"]
                sources = {0: {"scientific": json.loads(result)}}
            return inspect_chart(
                plan=plan,
                sources=sources,
                svg=chart_row(active, project_id, chart_id, "svg")["svg"],
                png=chart_row(active, project_id, chart_id, "png")["png"],
                pdf=chart_row(active, project_id, chart_id, "pdf")["pdf"],
                width_mm=width_mm,
                tiff_dpi=resolution,
            )

    @app.get("/api/v1/projects/{project_id}/research/charts/{chart_id}/artifact/{format}")
    def chart_artifact(
        project_id: str,
        chart_id: str,
        format: Literal["svg", "png", "pdf", "json", "tiff"],
        dpi: str = "600",
        download: bool = False,
        preview: bool = False,
        preview_width: int = Query(default=960, ge=160, le=1400, alias="previewWidth"),
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Response:
        require_access(repository, project_id, user, guest_token, ready=True)
        active = available()
        if format == "tiff":
            resolution = tiff_resolution(dpi)
            with tiff_work(slots, execution):
                try:
                    plan = json.loads(read_chart_plan(active, project_id, chart_id))
                except PreparationError as error:
                    if error.code != "chart-plan-missing":
                        raise
                    row = chart_row(active, project_id, chart_id, "json")
                    plan = marked_plan(json.loads(row["result_json"]))
                payload = draw_plan(plan, formats=("tiff",), tiff_dpi=resolution)["tiff"]
                result_sha = plan["source"]["resultSha256"]
        elif format == "json":
            row = chart_row(active, project_id, chart_id, format)
            result = json.loads(row["result_json"])
            result_sha = result["resultSha256"]
            payload = json.dumps(
                {"chartId": chart_id, "revisionId": row["revision_id"], "result": result},
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        else:
            row = chart_row(active, project_id, chart_id, format)
            result_sha, payload = row["result_sha256"], row[format]
        if preview and format == "png" and not download:
            payload = preview_png(project_id, chart_id, payload, preview_width)
        mime = {
            "svg": "image/svg+xml",
            "png": "image/png",
            "pdf": "application/pdf",
            "json": "application/json",
            "tiff": "image/tiff",
        }[format]
        headers = {
            "Cache-Control": "private, no-store",
            "X-LabViz-Result-SHA256": result_sha,
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
            "Content-Disposition": (
                f'{"attachment" if download else "inline"}; filename="research-{chart_id}.{format}"'
            ),
        }
        return Response(payload, media_type=mime, headers=headers)
