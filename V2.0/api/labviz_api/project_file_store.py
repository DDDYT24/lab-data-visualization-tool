"""What a project file is written from, and what opening one writes: rows of one project."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from .artifacts import pack
from .research_brought_charts import Origin, origins
from .research_chart_store import packed_result, record_chart
from .research_figure_store import insert_artifacts, insert_board, insert_source
from .research_panel_headers import remember_header, source_header
from .research_store import ResearchStore, snapshot, stored_view


@dataclass
class ProjectRows:
    """The rows of a project as they stood at one moment, oldest first."""

    title: str
    description: str
    #: What the project started from, as `SourceFile`.
    source: dict[str, Any]
    revisions: list[sqlite3.Row]
    head: str | None
    future: list[str]
    #: Saved charts, then captured panels, which have no `revision_id`.
    charts: list[sqlite3.Row]
    figures: list[sqlite3.Row]
    templates: list[sqlite3.Row]
    #: Frozen packages and bundles.
    outputs: int
    origins: dict[str, Origin] = field(default_factory=dict)


def project_rows(store: ResearchStore, project_id: str) -> ProjectRows:
    with store.connect() as connection:
        # One moment for all of them, while the project may be edited.
        connection.execute("BEGIN")

        def rows(statement: str, *more: str) -> list[sqlite3.Row]:
            return connection.execute(statement, (project_id, *more)).fetchall()

        (project,) = rows("SELECT title,description,source_json FROM projects WHERE id=?")
        head = rows("SELECT revision_id,future_json FROM research_heads WHERE project_id=?")
        return ProjectRows(
            title=project["title"],
            description=project["description"],
            source=json.loads(project["source_json"]),
            revisions=_parents_first(
                rows("SELECT * FROM research_revisions WHERE project_id=? ORDER BY rowid")
            ),
            head=head[0]["revision_id"] if head else None,
            future=json.loads(head[0]["future_json"]) if head else [],
            charts=rows(
                "SELECT id,revision_id,packed_sha256,created_at FROM research_charts "
                "WHERE project_id=? ORDER BY created_at,rowid"
            )
            + rows(
                "SELECT id,NULL AS revision_id,packed_sha256,created_at "
                "FROM research_figure_sources WHERE project_id=? ORDER BY created_at,rowid"
            ),
            figures=rows(
                "SELECT b.id,b.spec_json,b.created_at,"
                "json_extract(a.scene_json,'$.panelRowSets') AS row_sets "
                "FROM research_figure_boards b "
                "LEFT JOIN research_figure_artifacts a ON a.board_id=b.id "
                "WHERE b.project_id=? ORDER BY b.created_at,b.rowid"
            ),
            templates=rows(
                "SELECT spec_json,created_at FROM research_templates "
                "WHERE project_id=? ORDER BY created_at,rowid"
            ),
            outputs=len(rows("SELECT id FROM research_outputs WHERE project_id=?")),
            origins=origins(connection, project_id),
        )


def _parents_first(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    """A copied project keeps its revisions in any order."""
    known = {row["id"]: row for row in rows}
    placed: dict[str, sqlite3.Row] = {}
    for row in rows:
        above = []
        at: sqlite3.Row | None = row
        while at is not None and at["id"] not in placed:
            above.append(at)
            at = known.get(at["parent_id"])
        placed |= {item["id"]: item for item in reversed(above)}
    return list(placed.values())


@dataclass
class OpenedProject:
    """Fills a new project. No list shows it before all is there, so each part is written alone."""

    store: ResearchStore
    project_id: str

    def describe(self, description: str) -> None:
        with self.store.connect() as connection:
            connection.execute(
                "UPDATE projects SET description=? WHERE id=?", (description, self.project_id)
            )

    def revision(
        self,
        identifier: str,
        parent: str | None,
        raw: dict[str, Any],
        dataset: Any,
        prepared: dict[str, Any],
        created_at: str,
    ) -> None:
        packed = pack(snapshot(prepared))
        with self.store.connect() as connection:
            self.store.insert_revision(
                connection,
                revision_id=identifier,
                project_id=self.project_id,
                parent_id=parent,
                raw=raw,
                dataset=dataset,
                plan=prepared["plan"],
                packed=packed,
                created_at=created_at,
            )

    def head(self, revision: str, future: list[str], prepared: dict[str, Any]) -> None:
        with self.store.connect() as connection:
            connection.execute(
                "INSERT INTO research_heads (project_id,revision_id,future_json) VALUES (?,?,?)",
                (self.project_id, revision, json.dumps(future)),
            )
            connection.execute(
                "INSERT INTO research_public_views (id,project_id,data_json) VALUES (?,?,?)",
                (revision, self.project_id, stored_view(prepared)),
            )

    def chart(
        self,
        identifier: str,
        revision: str,
        result: dict[str, Any],
        artifacts: dict[str, bytes],
        plan: bytes,
        created_at: str,
        more: dict[str, Any],
    ) -> None:
        packed = packed_result(result)
        with self.store.connect() as connection:
            record_chart(
                connection,
                self.store,
                self.project_id,
                revision,
                identifier,
                result=result,
                packed=packed,
                artifacts=artifacts,
                plan=plan,
                created_at=created_at,
                more=more,
            )

    def panel(
        self, identifier: str, panel: dict[str, Any], created_at: str, more: dict[str, Any]
    ) -> None:
        packed = packed_result(panel)
        with self.store.connect() as connection:
            insert_source(
                connection,
                self.store,
                self.project_id,
                identifier,
                result=panel,
                packed=packed,
                created_at=created_at,
            )
            remember_header(connection, self.project_id, identifier, source_header(panel) | more)

    def figure(
        self,
        identifier: str,
        spec: str,
        artifacts: dict[str, bytes],
        scene_json: str,
        created_at: str,
    ) -> None:
        with self.store.connect() as connection:
            insert_board(connection, self.project_id, identifier, spec, created_at)
            insert_artifacts(connection, self.store, identifier, artifacts, scene_json)
