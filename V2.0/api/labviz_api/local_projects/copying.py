"""A copy of a project with everything in it."""

from __future__ import annotations

import json
from uuid import uuid4

from labviz_api.local_schema import connect
from labviz_api.refusals import later_version

from .rows import (
    iso_now,
    saved_mode,
)
from .store import LocalStore


class LocalCopying(LocalStore):
    def duplicate_project(
        self,
        *,
        source_project_id: str,
        project_id: str,
        job_id: str,
        owner_user_id: str,
    ) -> None:
        now = iso_now()
        copy_revision_id = uuid4().hex
        with connect(self.database_path) as connection:
            source = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (source_project_id,)
            ).fetchone()
            if source is None:
                raise ValueError("Source project does not exist.")
            connection.execute(
                """
                INSERT INTO projects (
                    id, title, description, current_revision_id, source_json, storage_mode,
                    owner_user_id, expires_at, updated_at, chart_json, preview_json,
                    quality_json, experiment_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    f"{source['title']} copy",
                    source["description"],
                    copy_revision_id,
                    source["source_json"],
                    saved_mode(source["source_json"], "saved-cloud"),
                    owner_user_id,
                    now,
                    source["chart_json"],
                    source["preview_json"],
                    source["quality_json"],
                    source["experiment_run_id"],
                ),
            )
            # Versions are immutable, so the copy shares their bytes and only owns new rows.
            versions = connection.execute(
                "SELECT * FROM dataset_versions WHERE project_id = ? ORDER BY version_number",
                (source_project_id,),
            ).fetchall()
            version_ids = {row["id"]: uuid4().hex for row in versions}
            for row in versions:
                parent = row["parent_version_id"]
                connection.execute(
                    """
                    INSERT INTO dataset_versions (
                        id, project_id, parent_version_id, version_number, kind,
                        content_sha256, schema_json, provenance_json, row_count, column_count,
                        created_at, namespace, recipe_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_ids[row["id"]],
                        project_id,
                        version_ids[parent] if parent else None,
                        row["version_number"],
                        row["kind"],
                        row["content_sha256"],
                        row["schema_json"],
                        row["provenance_json"],
                        row["row_count"],
                        row["column_count"],
                        row["created_at"],
                        row["namespace"],
                        row["recipe_sha256"],
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO dataset_sources (
                        dataset_version_id, ordinal, source_id, name, sha256, byte_size
                    )
                    SELECT ?, ordinal, source_id, name, sha256, byte_size
                    FROM dataset_sources WHERE dataset_version_id = ?
                    """,
                    (version_ids[row["id"]], row["id"]),
                )
            if source["dataset_version_id"]:
                cleaned_id = source["cleaned_version_id"]
                connection.execute(
                    "UPDATE projects SET dataset_version_id = ?, cleaned_version_id = ? "
                    "WHERE id = ?",
                    (
                        version_ids[source["dataset_version_id"]],
                        version_ids[cleaned_id] if cleaned_id else None,
                        project_id,
                    ),
                )
            connection.execute(
                """
                INSERT INTO project_description_revisions (
                    id, project_id, revision_number, description, created_at
                ) VALUES (?, ?, 1, ?, ?)
                """,
                (copy_revision_id, project_id, source["description"], now),
            )
            connection.execute(
                """
                INSERT INTO jobs (
                    id, project_id, stage, progress, message, error_code, updated_at
                ) VALUES (?, ?, 'ready', 100, 'Copied project is ready.', NULL, ?)
                """,
                (job_id, project_id, now),
            )
            connection.execute(
                """
                INSERT INTO decisions (project_id, finding_id, action, updated_at)
                SELECT ?, finding_id, action, ? FROM decisions WHERE project_id = ?
                """,
                (project_id, now, source_project_id),
            )
            frozen_sets = connection.execute(
                "SELECT * FROM decision_row_sets WHERE project_id = ?", (source_project_id,)
            ).fetchall()
            for frozen_set in frozen_sets:
                connection.execute(
                    """
                    INSERT INTO decision_row_sets (
                        project_id, finding_id, dataset_version_id, row_count, frozen_at,
                        migrated_from, rows_sha256, rows_packed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        frozen_set["finding_id"],
                        version_ids[frozen_set["dataset_version_id"]],
                        frozen_set["row_count"],
                        frozen_set["frozen_at"],
                        frozen_set["migrated_from"],
                        frozen_set["rows_sha256"],
                        frozen_set["rows_packed"],
                    ),
                )

            # Copy applied research history atomically with the project. Observation/source
            # identities describe the same acquired data; only revision ownership changes.
            # Every row keeps its time: the lists and the project's last drawing go by it.
            research = connection.execute(
                "SELECT * FROM research_revisions WHERE project_id=?", (source_project_id,)
            ).fetchall()
            revision_ids = {row["id"]: uuid4().hex for row in research}
            for row in research:
                connection.execute(
                    "INSERT INTO research_revisions "
                    "(id,project_id,parent_id,dataset_version_id,plan_json,created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        revision_ids[row["id"]],
                        project_id,
                        revision_ids[row["parent_id"]] if row["parent_id"] else None,
                        version_ids[row["dataset_version_id"]],
                        row["plan_json"],
                        row["created_at"],
                    ),
                )
                connection.execute(
                    "INSERT INTO research_prepared (revision_id,packed_sha256) "
                    "SELECT ?,packed_sha256 FROM research_prepared WHERE revision_id=?",
                    (revision_ids[row["id"]], row["id"]),
                )
            head = connection.execute(
                "SELECT * FROM research_heads WHERE project_id=?", (source_project_id,)
            ).fetchone()
            if head:
                connection.execute(
                    "INSERT INTO research_heads (project_id,revision_id,future_json) "
                    "VALUES (?,?,?)",
                    (
                        project_id,
                        revision_ids[head["revision_id"]],
                        json.dumps([revision_ids[key] for key in json.loads(head["future_json"])]),
                    ),
                )

            chart_ids: dict[str, str] = {}
            for chart in connection.execute(
                "SELECT * FROM research_charts WHERE project_id=?", (source_project_id,)
            ).fetchall():
                chart_ids[chart["id"]] = uuid4().hex
                connection.execute(
                    "INSERT INTO research_charts "
                    "(id,project_id,revision_id,packed_sha256,result_sha256,spec_json,"
                    "svg_sha256,png_sha256,pdf_sha256,plan_sha256,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        chart_ids[chart["id"]],
                        project_id,
                        revision_ids[chart["revision_id"]],
                        chart["packed_sha256"],
                        chart["result_sha256"],
                        chart["spec_json"],
                        chart["svg_sha256"],
                        chart["png_sha256"],
                        chart["pdf_sha256"],
                        chart["plan_sha256"],
                        chart["created_at"],
                    ),
                )

            for source_panel in connection.execute(
                "SELECT * FROM research_figure_sources WHERE project_id=?",
                (source_project_id,),
            ).fetchall():
                chart_ids[source_panel["id"]] = uuid4().hex
                connection.execute(
                    "INSERT INTO research_figure_sources "
                    "(id,project_id,packed_sha256,result_sha256,revision_id,kind,title,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        chart_ids[source_panel["id"]],
                        project_id,
                        source_panel["packed_sha256"],
                        source_panel["result_sha256"],
                        revision_ids.get(source_panel["revision_id"], source_panel["revision_id"]),
                        source_panel["kind"],
                        source_panel["title"],
                        source_panel["created_at"],
                    ),
                )
            for old_id, new_id in chart_ids.items():
                header = connection.execute(
                    "SELECT header_json FROM research_panel_headers WHERE id=?",
                    (old_id,),
                ).fetchone()
                if header:
                    data = json.loads(header["header_json"])
                    data["revisionId"] = revision_ids.get(data["revisionId"], data["revisionId"])
                    connection.execute(
                        "INSERT INTO research_panel_headers "
                        "(id,project_id,header_json) VALUES (?,?,?)",
                        (new_id, project_id, json.dumps(data)),
                    )
            board_ids: dict[str, str] = {}
            for board in connection.execute(
                "SELECT * FROM research_figure_boards WHERE project_id=?",
                (source_project_id,),
            ).fetchall():
                board_spec = json.loads(board["spec_json"])
                if board_spec.get("schemaVersion") == 2:
                    for panel in board_spec["panels"]:
                        for layer in panel["layers"]:
                            if layer.get("chartId"):
                                layer["chartId"] = chart_ids[layer["chartId"]]
                        for note in panel.get("annotations", []):
                            if note["kind"] == "bound_bracket":
                                old_id = note["chartId"]
                                note["chartId"] = chart_ids.get(old_id, old_id)
                elif "panelChartIds" not in board_spec:
                    raise later_version()
                else:
                    board_spec["panelChartIds"] = [
                        chart_ids[key] for key in board_spec["panelChartIds"]
                    ]
                new_board_id = uuid4().hex
                board_ids[board["id"]] = new_board_id
                connection.execute(
                    "INSERT INTO research_figure_boards "
                    "(id,project_id,spec_json,created_at) VALUES (?,?,?,?)",
                    (
                        new_board_id,
                        project_id,
                        json.dumps(board_spec),
                        board["created_at"],
                    ),
                )
                connection.execute(
                    "INSERT INTO research_figure_artifacts "
                    "(board_id,svg_sha256,png_sha256,pdf_sha256,scene_json) "
                    "SELECT ?,svg_sha256,png_sha256,pdf_sha256,scene_json "
                    "FROM research_figure_artifacts WHERE board_id=?",
                    (new_board_id, board["id"]),
                )
                connection.execute(
                    "INSERT INTO research_figure_panel_plans "
                    "(board_id,panel,plan_sha256) "
                    "SELECT ?,panel,plan_sha256 "
                    "FROM research_figure_panel_plans WHERE board_id=?",
                    (new_board_id, board["id"]),
                )

                job = connection.execute(
                    "SELECT * FROM research_figure_jobs WHERE board_id=?", (board["id"],)
                ).fetchone()
                if job:
                    panels = json.loads(job["panels_json"])
                    for panel in panels:
                        panel["chartId"] = chart_ids[panel["chartId"]]
                        panel["revisionId"] = revision_ids.get(
                            panel["revisionId"], panel["revisionId"]
                        )
                    completed = job["state"] == "ready"
                    connection.execute(
                        "INSERT INTO research_figure_jobs "
                        "(board_id,state,panels_json,error) "
                        "VALUES (?,?,?,?)",
                        (
                            new_board_id,
                            "ready" if completed else "failed",
                            json.dumps(panels),
                            None if completed else "Copied layout saved; retry generation.",
                        ),
                    )

            for template in connection.execute(
                "SELECT * FROM research_templates WHERE project_id=?",
                (source_project_id,),
            ).fetchall():
                connection.execute(
                    "INSERT INTO research_templates "
                    "(id,project_id,spec_json,created_at) "
                    "VALUES (?,?,?,?)",
                    (
                        uuid4().hex,
                        project_id,
                        template["spec_json"],
                        template["created_at"],
                    ),
                )
            for output in connection.execute(
                "SELECT * FROM research_outputs WHERE project_id=?",
                (source_project_id,),
            ).fetchall():
                # Keep the frozen archive and its original provenance byte-for-byte.
                connection.execute(
                    "INSERT INTO research_outputs "
                    "(id,project_id,board_id,manifest_json,notes_json,"
                    "sha256,created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        uuid4().hex,
                        project_id,
                        board_ids[output["board_id"]],
                        output["manifest_json"],
                        output["notes_json"],
                        output["sha256"],
                        output["created_at"],
                    ),
                )
