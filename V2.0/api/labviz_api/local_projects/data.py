"""What is known of a project's data: preview, quality, cleaning, frozen rows, the quick chart."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from labviz_api.artifacts import MEDIA_TYPES, remember
from labviz_api.local_schema import connect

from .rows import (
    iso_now,
)
from .store import LocalStore

if TYPE_CHECKING:
    from labviz_api.cleaning_recipe import CleanedVersion, FrozenRows


class LocalData(LocalStore):
    def get_experiment_context(self, project_id: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT e.id AS experiment_id, e.title, r.id AS experiment_run_id,
                       r.run_label, r.replicate_id, r.batch_id
                FROM projects p
                JOIN experiment_runs r ON r.id = p.experiment_run_id
                JOIN experiments e ON e.id = r.experiment_id
                WHERE p.id = ?
                """,
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "experimentId": row["experiment_id"],
            "experimentRunId": row["experiment_run_id"],
            "title": row["title"],
            "runLabel": row["run_label"],
            "replicateId": row["replicate_id"],
            "batchId": row["batch_id"],
        }

    def get_project_json(self, project_id: str, column: str) -> dict[str, Any] | None:
        if column not in {"preview_json", "quality_json", "chart_json"}:
            raise ValueError("Unsupported project JSON column.")
        project = self.get_project(project_id)
        if not project or not project[column]:
            return None
        return cast(dict[str, Any], json.loads(project[column]))

    def dataset_digest(self, project_id: str, *, touch: bool = True) -> str | None:
        """Return the artifact digest of the project's current dataset version."""
        project = self.get_project(project_id, touch=touch)
        if not project or project["dataset_version_id"] is None:
            return None
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT content_sha256 FROM dataset_versions WHERE id = ?",
                (project["dataset_version_id"],),
            ).fetchone()
        return str(row[0]) if row else None

    def replace_quality(self, project_id: str, quality: dict[str, Any]) -> str:
        updated_at = iso_now()
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)
            connection.execute(
                "UPDATE projects SET quality_json = ?, cleaned_version_id = NULL, updated_at = ? "
                "WHERE id = ?",
                (json.dumps(quality, ensure_ascii=False), updated_at, project_id),
            )
            connection.execute("DELETE FROM decisions WHERE project_id = ?", (project_id,))
            connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return updated_at

    def save_decisions(
        self,
        project_id: str,
        decisions: Iterable[dict[str, str]],
        *,
        dataset_version_id: str | None = None,
        row_sets: Mapping[str, FrozenRows] | None = None,
        cleaned: CleanedVersion | None = None,
    ) -> str:
        """Replace the project's decisions.

        ``row_sets`` freezes the rows each named finding removes, as positions in
        ``dataset_version_id``. A frozen set stays while its decision keeps removing rows,
        and is dropped with the decision or when it is set to ``ignore``. The project then
        reads ``cleaned``, or its parsed version when no decision drops rows.
        """
        now = iso_now()
        decision_rows = [(project_id, item["findingId"], item["action"], now) for item in decisions]
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)
            previous_rows = connection.execute(
                """
                SELECT finding_id, action FROM decisions
                WHERE project_id = ? ORDER BY finding_id
                """,
                (project_id,),
            ).fetchall()
            previous = [(row["finding_id"], row["action"]) for row in previous_rows]
            replacement = sorted((row[1], row[2]) for row in decision_rows)
            kept = {row[1] for row in decision_rows}
            # Deleting a decision cascades to its frozen rows, so only the dropped ones go.
            connection.executemany(
                "DELETE FROM decisions WHERE project_id = ? AND finding_id = ?",
                [(project_id, finding) for finding, _ in previous if finding not in kept],
            )
            connection.executemany(
                """
                INSERT INTO decisions (project_id, finding_id, action, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, finding_id)
                DO UPDATE SET action = excluded.action, updated_at = excluded.updated_at
                """,
                decision_rows,
            )
            connection.executemany(
                "DELETE FROM decision_row_sets WHERE project_id = ? AND finding_id = ?",
                [(project_id, row[1]) for row in decision_rows if row[2] == "ignore"],
            )
            for finding, rows in (row_sets or {}).items():
                if dataset_version_id is None or finding not in kept:
                    continue
                connection.execute(
                    "DELETE FROM decision_row_sets WHERE project_id = ? AND finding_id = ?",
                    (project_id, finding),
                )
                connection.execute(
                    """
                    INSERT INTO decision_row_sets (
                        project_id, finding_id, dataset_version_id, row_count, frozen_at,
                        rows_sha256, rows_packed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        finding,
                        dataset_version_id,
                        rows.row_count,
                        now,
                        rows.sha256,
                        rows.packed,
                    ),
                )
            cleaned_id = (
                None
                if cleaned is None or dataset_version_id is None
                else self._cleaned_version(connection, project_id, dataset_version_id, cleaned)
            )
            connection.execute(
                "UPDATE projects SET cleaned_version_id = ? WHERE id = ?", (cleaned_id, project_id)
            )
            if previous != replacement:
                connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return now

    def _cleaned_version(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        parent_id: str,
        cleaned: CleanedVersion,
    ) -> str:
        """Return the project's version for this recipe, writing it the first time.

        Undoing a decision returns to an earlier recipe, and so to the version it wrote.
        """
        existing = connection.execute(
            "SELECT id FROM dataset_versions WHERE project_id = ? AND recipe_sha256 = ?",
            (project_id, cleaned.sha256),
        ).fetchone()
        if existing:
            return str(existing[0])
        if cleaned.dataset is None:
            parent = connection.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (parent_id,)
            ).fetchone()
            digest = str(parent["content_sha256"])
            schema_json = str(parent["schema_json"])
            provenance = json.loads(parent["provenance_json"])
            row_count = int(parent["row_count"])
            column_count = int(parent["column_count"])
        else:
            dataset = cleaned.dataset
            remember(connection, self.artifacts, dataset.payload, media_type=MEDIA_TYPES["parquet"])
            digest = dataset.sha256
            schema_json = json.dumps(dataset.schema_document, sort_keys=True)
            provenance = dict(dataset.provenance)
            row_count = dataset.row_count
            column_count = dataset.column_count
        version_id = uuid4().hex
        connection.execute(
            """
            INSERT INTO dataset_versions (
                id, project_id, parent_version_id, version_number, kind, content_sha256,
                schema_json, provenance_json, row_count, column_count, created_at,
                recipe_sha256
            )
            SELECT ?, ?, ?, COALESCE(MAX(version_number), 0) + 1, 'cleaned',
                   ?, ?, ?, ?, ?, ?, ?
            FROM dataset_versions WHERE project_id = ?
            """,
            (
                version_id,
                project_id,
                parent_id,
                digest,
                schema_json,
                json.dumps({**provenance, "recipe": cleaned.recipe}, sort_keys=True),
                row_count,
                column_count,
                iso_now(),
                cleaned.sha256,
                project_id,
            ),
        )
        return version_id

    def has_recipe(self, project_id: str, recipe_sha256: str) -> bool:
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM dataset_versions WHERE project_id = ? AND recipe_sha256 = ?",
                (project_id, recipe_sha256),
            ).fetchone()
        return row is not None

    def dataset_version(self, version_id: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (version_id,)
            ).fetchone()
        return dict(row) if row else None

    def frozen_rows(self, project_id: str, dataset_version_id: str) -> dict[str, FrozenRows]:
        """Return the rows each finding froze in ``dataset_version_id``, still packed."""
        from labviz_api.cleaning_recipe import FrozenRows

        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT finding_id, row_count, rows_sha256, rows_packed FROM decision_row_sets
                WHERE project_id = ? AND dataset_version_id = ?
                """,
                (project_id, dataset_version_id),
            ).fetchall()
        return {str(row[0]): FrozenRows(int(row[1]), str(row[2]), bytes(row[3])) for row in rows}

    def get_decisions(self, project_id: str) -> list[dict[str, str]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT finding_id, action FROM decisions
                WHERE project_id = ? ORDER BY updated_at, finding_id
                """,
                (project_id,),
            ).fetchall()
        return [{"findingId": row["finding_id"], "action": row["action"]} for row in rows]

    def save_chart(self, project_id: str, chart: dict[str, Any]) -> str:
        now = iso_now()
        serialized = json.dumps(chart, ensure_ascii=False, sort_keys=True)
        with connect(self.database_path) as connection:
            self._touch(connection, project_id)
            row = connection.execute(
                "SELECT chart_json FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            previous = (
                json.dumps(json.loads(row["chart_json"]), ensure_ascii=False, sort_keys=True)
                if row and row["chart_json"]
                else None
            )
            connection.execute(
                "UPDATE projects SET chart_json = ?, title = ? WHERE id = ?",
                (
                    serialized,
                    chart["title"] or "Untitled figure",
                    project_id,
                ),
            )
            if previous != serialized:
                connection.execute("DELETE FROM exports WHERE project_id = ?", (project_id,))
        return now
