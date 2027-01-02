"""Immutable computed chart revisions and their three frozen artifacts."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic_core import to_json

from .artifacts import MEDIA_TYPES, pack, remember
from .chart_notes import bracket_label
from .engine.layers import LAYERS
from .engine.layers.counts import column_numbers, group_counts
from .refusals import PreparationError
from .render_plan import check_stored_plan, plan_bytes
from .research_charts import chosen_styles
from .research_panel_headers import remember_header, scientific_header
from .research_store import ResearchStore
from .saved_work import chart_result
from .storage.base import ObjectIntegrityError

CHART_PAGE_ROWS = 100
#: What `chart_view` says of a chart. Raise it whenever a view gains, loses or changes a field: the
#: first page kept with a chart is read only by the version that wrote it, and built from the
#: result by every other. Releases before 2.7 kept theirs without a version and read any page, so
#: the page stays as they wrote it and its version stands beside it.
CHART_VIEW_VERSION = 1


def packed_result(result: dict[str, Any]) -> bytes:
    """A chart's result, or a captured panel, as it is stored."""
    return pack(to_json(result, ensure_ascii=False, round_trip=True).decode("utf-8"))


def insert_chart(
    connection: sqlite3.Connection,
    store: ResearchStore,
    project_id: str,
    revision: str,
    identifier: str,
    *,
    result: dict[str, Any],
    packed: bytes,
    artifacts: dict[str, bytes],
    plan: bytes,
    created_at: str,
) -> None:
    """Store a chart; ``packed`` is its result as ``packed_result`` gives it, made unlocked."""
    digests = [
        remember(connection, store.artifacts, artifacts[kind], media_type=MEDIA_TYPES[kind])
        for kind in ("svg", "png", "pdf")
    ]
    connection.execute(
        "INSERT INTO research_charts "
        "(id,project_id,revision_id,packed_sha256,result_sha256,spec_json,"
        "svg_sha256,png_sha256,pdf_sha256,plan_sha256,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            identifier,
            project_id,
            revision,
            remember(connection, store.artifacts, packed, media_type=MEDIA_TYPES["packed"]),
            result["resultSha256"],
            json.dumps(result["spec"], ensure_ascii=False, allow_nan=False),
            *digests,
            remember(connection, store.artifacts, plan, media_type=MEDIA_TYPES["json"]),
            created_at,
        ),
    )


def record_chart(
    connection: sqlite3.Connection,
    store: ResearchStore,
    project_id: str,
    revision: str,
    identifier: str,
    *,
    result: dict[str, Any],
    packed: bytes,
    artifacts: dict[str, bytes],
    plan: bytes,
    created_at: str,
    more: dict[str, Any] | None = None,
) -> None:
    """Store a chart with its header, which holds the first page of its view, and `more`."""
    insert_chart(
        connection,
        store,
        project_id,
        revision,
        identifier,
        result=result,
        packed=packed,
        artifacts=artifacts,
        plan=plan,
        created_at=created_at,
    )
    header = scientific_header(result, revision)
    header["firstPage"] = {
        key: value
        for key, value in chart_view(
            {"id": identifier, "revision_id": revision, "created_at": created_at}, result=result
        ).items()
        if key not in {"id", "revisionId", "createdAt"}
    }
    header["firstPageVersion"] = CHART_VIEW_VERSION
    remember_header(connection, project_id, identifier, header | (more or {}))


def save_chart(
    store: ResearchStore,
    project_id: str,
    revision: str,
    result: dict[str, Any],
    artifacts: dict[str, bytes],
    plan: dict[str, Any],
) -> str:
    identifier = uuid4().hex
    created_at = datetime.now(UTC).isoformat()
    packed = packed_result(result)
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        store.check_head(connection, project_id, revision)
        record_chart(
            connection,
            store,
            project_id,
            revision,
            identifier,
            result=result,
            packed=packed,
            artifacts=artifacts,
            plan=plan_bytes(plan),
            created_at=created_at,
        )
    return identifier


def chart_row(
    store: ResearchStore,
    project_id: str,
    chart_id: str,
    field: Literal["svg", "png", "pdf", "json"] | None = None,
    *,
    header_only: bool = False,
) -> dict[str, Any]:
    if field not in {None, "svg", "png", "pdf", "json"}:
        raise ValueError("Unknown chart artifact")
    columns = (
        "id, revision_id, created_at, plan_sha256, packed_sha256"
        if field in {None, "json"}
        else f"{field}_sha256 AS {field}, result_sha256"
    )
    if header_only:
        columns = "id, revision_id, created_at, plan_sha256"
    with store.connect() as connection:
        row = connection.execute(
            f"SELECT {columns} FROM research_charts WHERE id=? AND project_id=?",
            (chart_id, project_id),
        ).fetchone()
    gone = PreparationError("chart-not-found", "This chart is not available in this project.")
    if row is None:
        raise gone
    chart = dict(row)
    if header_only:
        return chart
    if field in {"svg", "png", "pdf"}:
        chart[field] = store.artifacts.read(chart[field])
    else:
        chart["result_json"] = store.text(chart.pop("packed_sha256"), gone)
    return chart


def chart_rows(store: ResearchStore, project_id: str) -> list[sqlite3.Row]:
    """What a list says of every chart, newest first."""
    with store.connect() as connection:
        return connection.execute(
            "SELECT id, revision_id, spec_json, created_at FROM research_charts "
            "WHERE project_id=? ORDER BY created_at DESC, id DESC",
            (project_id,),
        ).fetchall()


def chart_with_result(
    store: ResearchStore, project_id: str, revision_id: str, result_sha256: str
) -> str | None:
    """The chart of a revision that already holds this result."""
    with store.connect() as connection:
        row = connection.execute(
            "SELECT id FROM research_charts "
            "WHERE project_id=? AND revision_id=? AND result_sha256=?",
            (project_id, revision_id, result_sha256),
        ).fetchone()
    return None if row is None else str(row["id"])


def read_stored_plan(store: ResearchStore, digest: str) -> bytes:
    try:
        payload = store.artifacts.read(digest)
    except (FileNotFoundError, ObjectIntegrityError) as error:
        raise PreparationError("plan-invalid", "The saved drawing data cannot be read.") from error
    check_stored_plan(payload)
    return payload


def read_chart_plan(store: ResearchStore, project_id: str, chart_id: str) -> bytes:
    with store.connect() as connection:
        row = connection.execute(
            "SELECT plan_sha256 FROM research_charts WHERE id=? AND project_id=?",
            (chart_id, project_id),
        ).fetchone()
    if row is None:
        raise PreparationError("chart-not-found", "This chart is not available in this project.")
    if row["plan_sha256"] is None:
        raise PreparationError("chart-plan-missing", "This chart was saved without a render plan.")
    return read_stored_plan(store, row["plan_sha256"])


def read_chart_page(
    store: ResearchStore,
    project_id: str,
    chart_id: str,
    offset: int = 0,
    observation: str | None = None,
) -> dict[str, Any]:
    """One page of source rows, or with ``observation`` the page that holds that row."""
    if offset == 0 and observation is None:
        with store.connect() as connection:
            row = connection.execute(
                "SELECT c.id,c.revision_id,c.created_at,c.plan_sha256,"
                "json_extract(h.header_json, '$.firstPage') AS first_page "
                "FROM research_charts c LEFT JOIN research_panel_headers h "
                "ON h.id=c.id AND h.project_id=c.project_id "
                "AND json_extract(h.header_json, '$.firstPageVersion')=? "
                "WHERE c.id=? AND c.project_id=?",
                (CHART_VIEW_VERSION, chart_id, project_id),
            ).fetchone()
        if row is None:
            raise PreparationError(
                "chart-not-found", "This chart is not available in this project."
            )
        if row["first_page"] is not None:
            # IDs/timestamp are read from this chart, so duplicated projects retain
            # their remapped identity while the frozen rows and method remain exact.
            first_page = chart_result(row["first_page"])
            return {
                **first_page,
                "id": row["id"],
                "revisionId": row["revision_id"],
                "createdAt": row["created_at"],
                "hasPlan": row["plan_sha256"] is not None,
            }
    chart = chart_row(store, project_id, chart_id)
    result = chart_result(chart["result_json"])
    if observation is None:
        return chart_view(chart, offset, result=result)
    for index, item in enumerate(chart_observations(result)):
        if item["id"] == observation:
            return chart_view(chart, index // CHART_PAGE_ROWS * CHART_PAGE_ROWS, result=result)
    raise PreparationError("chart-not-found", "This observation is not part of this chart.")


def chart_observations(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [*(p["observation"] for p in result["points"]), *result["excluded"]]


def told_analysis(analysis: dict[str, Any] | None) -> dict[str, Any] | None:
    """An analysis with each p of its test as the brackets of the figure say it. The stored one,
    whose hash is the chart's, stays as it is."""
    if analysis is None:
        return None

    def told(part: dict[str, Any]) -> dict[str, Any]:
        return part if part.get("p") is None else part | {"pText": bracket_label(part["p"], "p")}

    result = told(analysis["result"])
    if result.get("comparisons"):
        rows = [told(row) for row in result["comparisons"]["rows"]]
        result = result | {"comparisons": result["comparisons"] | {"rows": rows}}
    if result.get("effects"):
        result = result | {"effects": [told(effect) for effect in result["effects"]]}
    return analysis | {"result": result}


def result_view(result: dict[str, Any]) -> dict[str, Any]:
    """What a chart's result says beside its source rows; a chart that is not saved has it too."""
    return {
        "spec": result["spec"],
        # The spec names a style for every label; these are the ones to go on with.
        "chosenStyles": chosen_styles(result),
        "resultSha256": result["resultSha256"],
        "groups": result["groups"],
        "sources": result["sources"],
        "observations": len(result["points"]),
        "excluded": len(result["excluded"]),
        # Beside each group, what its values count as; charts saved before 2.7 may have none.
        "counts": group_counts(result),
        "columnNumbers": column_numbers(result),
        # The chart's test (P13); charts saved without one, V2.4's included, have none.
        "analysis": told_analysis(result.get("analysis")),
        # What each value was divided by, when the chart normalises to a control.
        "normalisation": result.get("normalisation"),
        # The most of its comparisons that can be marked; charts without marks have none.
        "marksFit": result.get("marksFit"),
        # The numbers only this kind has; what is drawn of them is in the plan.
        **LAYERS[result["spec"]["kind"]].told(result),
        "densityMethods": [
            {
                k: v
                for k, v in d.items()
                if k not in {"grid", "density", "halfWidths", "observationIds"}
            }
            for d in result["densities"]
        ],
    }


def chart_view(row: dict[str, Any], offset: int = 0, *, result: dict[str, Any]) -> dict[str, Any]:
    observations = chart_observations(result)
    return {
        "id": row["id"],
        "revisionId": row["revision_id"],
        "createdAt": row["created_at"],
        **result_view(result),
        "totalRows": len(observations),
        "offset": offset,
        "rows": observations[offset : offset + CHART_PAGE_ROWS],
        "pairCount": len(result["pairs"]),
        "pairs": result["pairs"][offset : offset + CHART_PAGE_ROWS],
        "hasPlan": row.get("plan_sha256") is not None,
    }
