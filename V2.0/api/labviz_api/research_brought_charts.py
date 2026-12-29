"""Charts of other projects, copied into the project of a figure.

A copy has its own rows for the chart, its revision and its data, as those of a copied project
have, so the figure and all that is made from it need nothing of the other project any more. The
header of the panel names the `origin`; a chart that has one belongs to figures only.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any, NamedTuple
from uuid import uuid4

from .local_projects.rows import DELETED
from .refusals import PreparationError
from .research_dataset import copy_version
from .research_panel_headers import remember_header, scientific_header, source_header
from .research_store import ResearchStore
from .saved_work import captured_panel, chart_choices, chart_result, content, panel_kind


class Origin(NamedTuple):
    """Where a chart was brought from. The title is the project's at that time."""

    project_id: str
    chart_id: str
    revision_id: str
    title: str


def brought_charts(store: ResearchStore, project_id: str) -> dict[str, Origin]:
    """The charts of a project that come from another one."""
    with store.connect() as connection:
        return origins(connection, project_id)


def origins(connection: sqlite3.Connection, project_id: str) -> dict[str, Origin]:
    rows = connection.execute(
        "SELECT id, json_extract(header_json,'$.origin') AS origin FROM research_panel_headers "
        "WHERE project_id=? AND json_type(header_json,'$.origin') IS NOT NULL",
        (project_id,),
    )
    return {row["id"]: Origin(*json.loads(row["origin"])) for row in rows}


def bring_chart(store: ResearchStore, project_id: str, other: str, chart_id: str) -> str:
    """Copy a chart or captured panel of ``other``; one that was brought before is found again."""
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        titles = {
            row["id"]: row["title"]
            for row in connection.execute(
                "SELECT id,title FROM projects WHERE id IN (?,?) AND storage_mode NOT LIKE ?",
                (project_id, other, f"{DELETED}%"),
            )
        }
        table = "research_charts"
        chart = connection.execute(
            "SELECT * FROM research_charts WHERE id=? AND project_id=?", (chart_id, other)
        ).fetchone()
        if chart is None:
            table = "research_figure_sources"
            chart = connection.execute(
                "SELECT * FROM research_figure_sources WHERE id=? AND project_id=?",
                (chart_id, other),
            ).fetchone()
        if chart is None or len(titles) < 2:
            raise PreparationError("chart-not-found", "This chart no longer exists.")
        row = connection.execute(
            "SELECT header_json FROM research_panel_headers WHERE id=?", (chart_id,)
        ).fetchone()
        header = content(row["header_json"]) if row else None
        # A chart that was brought there itself keeps the name of where it was made.
        origin = Origin(
            *(header or {}).get("origin", (other, chart_id, chart["revision_id"], titles[other]))
        )
        if origin.project_id == project_id and any(
            connection.execute(
                f"SELECT 1 FROM {own} WHERE id=? AND project_id=?", (origin.chart_id, project_id)
            ).fetchone()
            for own in ("research_charts", "research_figure_sources")
        ):
            return origin.chart_id  # It was made here, and is still there.
        known = origins(connection, project_id)
        for identifier, there in known.items():
            if there[:2] == origin[:2]:
                return identifier
        values = dict(chart)
        if table == "research_charts":
            chart_choices(chart["spec_json"])
            values["revision_id"] = copy_revision(
                connection, project_id, chart["revision_id"], origin, known
            )
            if header is None:
                result = chart_result(store.text(chart["packed_sha256"]))
                header = scientific_header(result, values["revision_id"])
        else:
            panel_kind(chart["kind"])
            if header is None:
                header = source_header(captured_panel(store.text(chart["packed_sha256"])))
        values |= {
            "id": uuid4().hex,
            "project_id": project_id,
            "created_at": datetime.now(UTC).isoformat(),
        }
        connection.execute(
            f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
            tuple(values.values()),
        )
        header |= {"revisionId": values["revision_id"], "origin": origin}
        remember_header(connection, project_id, values["id"], header)
    return str(values["id"])


def copy_revision(
    connection: sqlite3.Connection,
    project_id: str,
    revision_id: str,
    origin: Origin,
    known: dict[str, Origin],
) -> str:
    """The revision with its data. Charts of one revision share it, so they fit in one panel."""
    for identifier, there in known.items():
        if there.project_id == origin.project_id and there.revision_id == origin.revision_id:
            row = connection.execute(
                "SELECT revision_id FROM research_charts WHERE id=?", (identifier,)
            ).fetchone()
            if row:
                return str(row["revision_id"])
    copied = uuid4().hex
    revision = connection.execute(
        "SELECT * FROM research_revisions WHERE id=?", (revision_id,)
    ).fetchone()
    connection.execute(
        "INSERT INTO research_revisions "
        "(id,project_id,parent_id,dataset_version_id,plan_json,created_at) VALUES (?,?,NULL,?,?,?)",
        (
            copied,
            project_id,
            copy_version(connection, project_id, revision["dataset_version_id"]),
            revision["plan_json"],
            revision["created_at"],
        ),
    )
    connection.execute(
        "INSERT INTO research_prepared (revision_id,packed_sha256) "
        "SELECT ?,packed_sha256 FROM research_prepared WHERE revision_id=?",
        (copied, revision_id),
    )
    return copied


def origin_view(origin: Origin | None) -> dict[str, Any]:
    """What a list says of where a chart comes from; nothing for the project's own."""
    return {"origin": {"projectId": origin.project_id, "title": origin.title}} if origin else {}
