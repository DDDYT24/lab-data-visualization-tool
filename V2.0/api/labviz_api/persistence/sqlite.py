"""Adapter preserving the existing SQLite reference repository unchanged."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import pandas as pd
else:
    pd = scientific_module("pandas")

import hashlib
import io
import json
from typing import Any
from uuid import UUID, uuid4

from PIL import Image

from labviz_api.cleaning_recipe import (
    EXCLUDING_ACTIONS,
    CleanedVersion,
    FrozenRows,
    recipe_from_sets,
    recipe_sha256,
)
from labviz_api.local_projects.rows import expires_in, iso_now
from labviz_api.local_schema import connect
from labviz_api.persistence.exceptions import (
    IdempotencyConflict,
    PersistenceConflict,
    PersistenceNotFound,
    ProjectRevisionConflict,
)
from labviz_api.persistence_types import ProjectCreation
from labviz_api.processing import (
    cleaned_frame,
    decided_mask,
    freeze_decision_rows,
    select_cleaned_rows,
)
from labviz_api.repository import ProjectRepository as SqliteReferenceRepository
from labviz_api.share_tokens import ShareTokenCodec


class SqliteProjectStore:
    def __init__(
        self,
        repository: SqliteReferenceRepository,
        share_tokens: ShareTokenCodec | None = None,
        export_ttl_seconds: int = 7_200,
        local_profile: bool = False,
    ) -> None:
        self.repository = repository
        self.share_tokens = share_tokens or ShareTokenCodec.from_strings(
            ((1, "labviz-development-share-token-key-v1"),), 1
        )
        self.export_ttl_seconds = export_ttl_seconds
        self.local_profile = local_profile

    def ping(self) -> bool:
        return self.repository.ping()

    def readiness_error(self) -> str | None:
        return None if self.ping() else "database-unavailable"

    def cleanup_expired(self) -> None:
        self.repository.cleanup_expired()

    def recover_stale_jobs(self, stale_after_seconds: int = 900) -> int:
        return self.repository.recover_stale_jobs(stale_after_seconds)

    def create_project(
        self,
        *,
        project_id: str,
        job_id: str,
        title: str,
        source: dict[str, Any],
        source_sha256: str,
        guest_token_digest: str,
        owner_user_id: str | None = None,
        experiment: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
    ) -> ProjectCreation:
        try:
            return self.repository.create_project(
                project_id=project_id,
                job_id=job_id,
                title=title,
                source=source,
                guest_token_digest=guest_token_digest,
                owner_user_id=owner_user_id,
                experiment=experiment,
                idempotency_key=idempotency_key,
                request_sha256=request_sha256,
            )
        except ValueError as exc:
            message = str(exc)
            if message.startswith("idempotency-key-reused:"):
                raise IdempotencyConflict(message.split(":", 1)[1].strip()) from exc
            raise PersistenceConflict(message) from exc

    def update_job(
        self,
        job_id: str,
        *,
        stage: str,
        progress: float,
        message: str,
        error_code: str | None = None,
        error_params: dict[str, str | int] | None = None,
    ) -> None:
        self.repository.update_job(
            job_id,
            stage=stage,
            progress=progress,
            message=message,
            error_code=error_code,
            error_params=error_params,
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.repository.get_job(job_id)

    def get_job_for_project(self, project_id: str) -> dict[str, Any] | None:
        return self.repository.get_job_for_project(project_id)

    def complete_project(
        self,
        *,
        project_id: str,
        source: dict[str, Any],
        frame: pd.DataFrame,
        preview: dict[str, Any],
        quality: dict[str, Any],
        chart: dict[str, Any],
    ) -> None:
        from labviz_api.parquet import write_parquet

        units = {str(item["field"]): item.get("unit") for item in preview["columns"]}
        self.repository.complete_project(
            project_id=project_id,
            source=source,
            dataset=write_parquet(frame, units=units),
            preview=preview,
            quality=quality,
            chart=chart,
        )

    def get_project(self, project_id: str, *, touch: bool = True) -> dict[str, Any] | None:
        project = self.repository.get_project(project_id, touch=touch)
        if project is not None:
            project["experiment"] = self.repository.get_experiment_context(project_id)
            project["ready"] = bool(
                project.get("preview_json")
                and project.get("quality_json")
                and project.get("dataset_version_id")
            )
        return project

    def mark_changed(self, project_id: str) -> None:
        self.repository.mark_changed(project_id)

    def save_chart(self, project_id: str, chart: dict[str, Any]) -> str:
        return self.repository.save_chart(project_id, chart)

    def load_quality_dataframe(self, project_id: str, *, touch: bool = True) -> pd.DataFrame:
        from labviz_api.parquet import read_parquet

        digest = self.repository.dataset_digest(project_id, touch=touch)
        if digest is None:
            raise ValueError("Ready project data does not exist.")
        return read_parquet(self.repository.artifacts.read(digest), expected_sha256=digest)

    def save_quality_report(
        self,
        project_id: str,
        quality: dict[str, Any],
        *,
        parameters: dict[str, Any],
    ) -> str:
        del parameters
        return self.repository.replace_quality(project_id, quality)

    def save_decisions(self, project_id: str, decisions: list[dict[str, str]]) -> str:
        from labviz_api.parquet import read_parquet, write_parquet

        project = self.repository.get_project(project_id, touch=False)
        version_id = project["dataset_version_id"] if project else None
        if project is None or version_id is None or project["quality_json"] is None:
            return self.repository.save_decisions(project_id, decisions)
        parent = self.repository.dataset_version(version_id)
        if parent is None:
            raise ValueError("Ready project data does not exist.")
        loaded: list[pd.DataFrame] = []

        def parsed() -> pd.DataFrame:
            if not loaded:
                digest = parent["content_sha256"]
                loaded.append(
                    read_parquet(self.repository.artifacts.read(digest), expected_sha256=digest)
                )
            return loaded[0]

        # Rows are detected once, when a finding first removes rows from this version;
        # later saves keep what was frozen then, and readers never detect again.
        frozen = self.repository.frozen_rows(project_id, version_id)
        pending = [
            item["findingId"]
            for item in decisions
            if item["action"] in EXCLUDING_ACTIONS and item["findingId"] not in frozen
        ]
        row_sets = (
            {
                finding: FrozenRows.of(rows)
                for finding, rows in freeze_decision_rows(
                    parsed(), json.loads(project["quality_json"]), pending
                ).items()
            }
            if pending
            else {}
        )
        cleaned = None
        if any(item["action"] in EXCLUDING_ACTIONS for item in decisions):
            rows = {**frozen, **row_sets}
            recipe = recipe_from_sets(parent["content_sha256"], decisions, rows)
            sha256 = recipe_sha256(recipe)
            removed = decided_mask(decisions, rows, {"remove"}, parent["row_count"]).nonzero()[0]
            dataset = None
            # Undoing a decision returns to a version that already holds this table.
            if len(removed) and not self.repository.has_recipe(project_id, sha256):
                schema = json.loads(parent["schema_json"])
                units = {str(column["name"]): column.get("unit") for column in schema["columns"]}
                dataset = write_parquet(cleaned_frame(parsed(), removed), units=units)
            cleaned = CleanedVersion(recipe, sha256, dataset)
        return self.repository.save_decisions(
            project_id,
            decisions,
            dataset_version_id=version_id,
            row_sets=row_sets,
            cleaned=cleaned,
        )

    def get_decisions(self, project_id: str) -> list[dict[str, str]]:
        return self.repository.get_decisions(project_id)

    def _decided_dataframe(
        self, project_id: str, *, touch: bool = True, actions: set[str] | None = None
    ) -> pd.DataFrame:
        """Read the project's cleaned version and drop the rows ``actions`` leave out."""
        from labviz_api.parquet import read_parquet

        project = self.repository.get_project(project_id, touch=touch)
        if project is None or project["quality_json"] is None:
            raise ValueError("Ready project quality report does not exist.")
        decisions = self.get_decisions(project_id)
        if project["cleaned_version_id"] is None:
            if any(item["action"] in EXCLUDING_ACTIONS for item in decisions):
                raise ValueError("Saved decisions have no cleaned dataset version.")
            return self.load_quality_dataframe(project_id, touch=False)
        parent = self.repository.dataset_version(project["dataset_version_id"])
        cleaned = self.repository.dataset_version(project["cleaned_version_id"])
        if parent is None or cleaned is None:
            raise ValueError("Ready project data does not exist.")
        frozen = self.repository.frozen_rows(project_id, parent["id"])
        recipe = recipe_from_sets(parent["content_sha256"], decisions, frozen)
        if recipe_sha256(recipe) != cleaned["recipe_sha256"]:
            raise ValueError("The cleaned dataset version does not match the saved decisions.")
        digest = cleaned["content_sha256"]
        return select_cleaned_rows(
            read_parquet(self.repository.artifacts.read(digest), expected_sha256=digest),
            parent["row_count"],
            decisions,
            frozen,
            actions or EXCLUDING_ACTIONS,
        )

    def load_cleaned_dataframe(self, project_id: str) -> pd.DataFrame:
        return self._decided_dataframe(project_id, actions={"remove"})

    def load_chart_dataframe(self, project_id: str) -> pd.DataFrame:
        return self._decided_dataframe(project_id)

    def save_project(
        self,
        project_id: str,
        owner_user_id: str,
        *,
        guest_token_digest: str | None,
    ) -> str:
        del guest_token_digest
        return self.repository.save_project(project_id, owner_user_id)

    def save_local_project(
        self,
        project_id: str,
        owner_user_id: str,
        *,
        ready: tuple[str, str, str | None] | None = None,
    ) -> str:
        return self.repository.save_local_project(project_id, owner_user_id, ready=ready)

    def update_project_description(
        self,
        *,
        project_id: str,
        owner_user_id: str,
        description: str,
        expected_revision_id: str,
    ) -> dict[str, Any]:
        expected_id = UUID(expected_revision_id).hex
        with connect(self.repository.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            project = connection.execute(
                """
                SELECT id, description, current_revision_id, updated_at
                FROM projects
                WHERE id = ? AND storage_mode IN ('saved-cloud', 'saved-table')
                    AND owner_user_id = ?
                """,
                (project_id, owner_user_id),
            ).fetchone()
            if project is None or project["current_revision_id"] is None:
                raise PersistenceNotFound("Active saved project does not exist.")
            if project["current_revision_id"] != expected_id:
                raise ProjectRevisionConflict("The project description changed in another session.")
            current = connection.execute(
                """
                SELECT revision_number FROM project_description_revisions
                WHERE id = ? AND project_id = ?
                """,
                (expected_id, project_id),
            ).fetchone()
            if current is None:
                raise ProjectRevisionConflict(
                    "The project changed before its description could be saved."
                )
            if description == project["description"]:
                return {
                    "projectId": project_id,
                    "description": description,
                    "revisionId": UUID(expected_id),
                    "revisionNumber": int(current["revision_number"]),
                    "updatedAt": project["updated_at"],
                }
            revision_id = uuid4()
            revision_number = int(current["revision_number"]) + 1
            updated_at = iso_now()
            connection.execute(
                """
                INSERT INTO project_description_revisions (
                    id, project_id, revision_number, description, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (revision_id.hex, project_id, revision_number, description, updated_at),
            )
            updated = connection.execute(
                """
                UPDATE projects
                SET description = ?, current_revision_id = ?, updated_at = ?
                WHERE id = ? AND current_revision_id = ?
                """,
                (description, revision_id.hex, updated_at, project_id, expected_id),
            )
            if updated.rowcount != 1:
                raise ProjectRevisionConflict("The project description changed in another session.")
        return {
            "projectId": project_id,
            "description": description,
            "revisionId": revision_id,
            "revisionNumber": revision_number,
            "updatedAt": updated_at,
        }

    def duplicate_project(
        self,
        *,
        source_project_id: str,
        project_id: str,
        job_id: str,
        owner_user_id: str,
        guest_token_digest: str | None,
        idempotency_key: str | None = None,
    ) -> str:
        del guest_token_digest, idempotency_key
        self.repository.duplicate_project(
            source_project_id=source_project_id,
            project_id=project_id,
            job_id=job_id,
            owner_user_id=owner_user_id,
        )
        if owner_user_id == "local-profile":
            self.repository.save_local_project(project_id, owner_user_id)
        return project_id

    def delete_project(
        self,
        project_id: str,
        *,
        owner_user_id: str,
        guest_token_digest: str | None,
    ) -> bool:
        del owner_user_id, guest_token_digest
        store = self.repository
        # The last step is for a project that was filled between the first two.
        return (
            store.set_aside(project_id) or store.discard(project_id) or store.set_aside(project_id)
        )

    def restore_deleted_project(self, project_id: str, owner_user_id: str) -> str:
        restored = self.repository.restore_project(project_id, owner_user_id)
        if restored is None:
            raise PersistenceNotFound("Deleted project does not exist.")
        return restored

    def purge_deleted_project(self, project_id: str, owner_user_id: str) -> None:
        if not self.repository.purge(project_id, owner_user_id):
            raise PersistenceNotFound("Deleted project does not exist.")

    def restore_project_revision(
        self,
        project_id: str,
        revision_number: int,
        owner_user_id: str | None = None,
    ) -> str:
        del project_id, revision_number, owner_user_id
        raise PersistenceNotFound("The SQLite reference repository has no immutable history.")

    def list_projects(self, owner_user_id: str | None) -> list[dict[str, Any]]:
        projects = self.repository.list_projects(owner_user_id)
        for project in projects:
            # Each lookup opens the database, and few projects name an experiment.
            project["experiment"] = (
                self.repository.get_experiment_context(project["id"])
                if project["experiment_run_id"]
                else None
            )
        return projects

    def list_deleted_projects(self, owner_user_id: str) -> list[dict[str, Any]]:
        projects = self.repository.deleted_projects(owner_user_id)
        return [project | {"purge_after": project["expires_at"]} for project in projects]

    def get_workspace(self, project_id: str) -> dict[str, Any]:
        project = self.repository.get_project(project_id, touch=False)
        if project is None:
            raise PersistenceNotFound("Project does not exist.")
        # A project without an imported file has none of the three.
        preview, quality, chart = (
            json.loads(project[column]) if project[column] else None
            for column in ("preview_json", "quality_json", "chart_json")
        )
        return {
            "project": project,
            "preview": preview,
            "quality": quality,
            "decisions": self.repository.get_decisions(project_id),
            "chart": chart,
            "shares": self.repository.list_shares(project_id),
        }

    def create_share(
        self,
        *,
        project_id: str,
        owner_user_id: str,
        downloads_enabled: bool,
    ) -> dict[str, Any]:
        token = self.share_tokens.issue(uuid4())
        created_at = self.repository.create_share(
            token=token,
            project_id=project_id,
            owner_user_id=owner_user_id,
            downloads_enabled=downloads_enabled,
        )
        if created_at is None:
            raise PersistenceNotFound("Project does not exist.")
        return {
            "token": token,
            "downloads_enabled": downloads_enabled,
            "created_at": created_at,
        }

    def update_share(
        self,
        *,
        token: str,
        project_id: str,
        owner_user_id: str,
        downloads_enabled: bool,
    ) -> dict[str, Any] | None:
        project = self.repository.get_project(project_id, touch=False)
        share = self.repository.get_share(token)
        if (
            project is None
            or project.get("owner_user_id") != owner_user_id
            or share is None
            or share["project_id"] != project_id
        ):
            return None
        self.repository.update_share(token, project_id, downloads_enabled)
        return {
            "token": token,
            "downloads_enabled": downloads_enabled,
            "created_at": share["created_at"],
        }

    def revoke_share(
        self,
        *,
        token: str,
        project_id: str,
        owner_user_id: str,
    ) -> bool:
        project = self.repository.get_project(project_id, touch=False)
        if project is None or project.get("owner_user_id") != owner_user_id:
            return False
        share = self.repository.get_share(token)
        if share is None:
            return True
        if share["project_id"] != project_id:
            return False
        return self.repository.revoke_share(token, project_id)

    def get_shared_project(self, token: str) -> tuple[dict[str, Any], pd.DataFrame] | None:
        share = self.repository.get_share(token)
        if share is None:
            return None
        project = self.repository.get_project(share["project_id"], touch=False)
        if project is None:
            return None
        chart = json.loads(project["chart_json"])
        frame = self._decided_dataframe(project["id"], touch=False)
        formats = self.repository.latest_exports(project["id"])
        return (
            {
                "token": token,
                "project_id": project["id"],
                "title": project["title"],
                "description": str(share["description_snapshot"]),
                "updated_at": project["updated_at"],
                "chart": chart,
                "preview": json.loads(project["preview_json"]),
                "downloads_enabled": bool(share["downloads_enabled"]),
                "download_formats": sorted(formats),
            },
            frame,
        )

    def create_publication_export(
        self,
        *,
        project_id: str,
        expected_revision_id: str | None,
        chart: dict[str, Any],
        payload: bytes,
        owner_user_id: str | None,
        guest_token_digest: str | None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        del expected_revision_id, owner_user_id, guest_token_digest, idempotency_key
        export_id = uuid4().hex
        format_name = str(chart["export"]["format"])
        expires_at = expires_in(self.export_ttl_seconds)
        self.repository.save_chart(project_id, chart)
        figure_snapshot = None
        if self.local_profile:
            thumbnail_png = self._make_figure_thumbnail(payload) if format_name == "png" else None
            figure_snapshot = {
                "id": uuid4().hex,
                "title": str(chart.get("title") or "Untitled figure"),
                "chart_json": json.dumps(chart, ensure_ascii=False, separators=(",", ":")),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "thumbnail_png": thumbnail_png,
            }
        self.repository.save_export(
            export_id=export_id,
            project_id=project_id,
            format_name=format_name,
            payload=payload,
            expires_at=expires_at,
            message="Your publication-ready figure is ready to download.",
            experiment=self.repository.get_experiment_context(project_id),
            figure_snapshot=figure_snapshot,
        )
        return {
            "id": export_id,
            "project_id": project_id,
            "status": "ready",
            "format": format_name,
            "expires_at": expires_at,
            "message": "Your publication-ready figure is ready to download.",
        }

    @staticmethod
    def _make_figure_thumbnail(payload: bytes) -> bytes | None:
        """Create a compact PNG preview without changing the archived export bytes."""
        try:
            with Image.open(io.BytesIO(payload), formats=("PNG",)) as image:
                if image.width * image.height > 16_000_000:
                    return None
                image.thumbnail((640, 400), Image.Resampling.LANCZOS)
                preview = image.convert("RGBA")
                output = io.BytesIO()
                preview.save(output, format="PNG", compress_level=4)
                thumbnail = output.getvalue()
                return thumbnail if len(thumbnail) <= 1_000_000 else None
        except (Image.DecompressionBombError, OSError, ValueError):
            return None

    def get_export(self, export_id: str) -> dict[str, Any] | None:
        export = self.repository.get_export(export_id)
        if export is not None:
            export["experiment"] = (
                json.loads(export["experiment_json"]) if export.get("experiment_json") else None
            )
        return export

    def get_export_metadata(self, export_id: str) -> dict[str, Any] | None:
        self.repository.cleanup_expired()
        with connect(self.repository.database_path) as connection:
            row = connection.execute(
                "SELECT id, project_id, format, experiment_json FROM exports WHERE id = ?",
                (export_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "format": row["format"],
            "experiment": (json.loads(row["experiment_json"]) if row["experiment_json"] else None),
        }

    def get_shared_export(self, token: str, format_name: str) -> dict[str, Any] | None:
        share = self.repository.get_share(token)
        if share is None:
            return None
        if not bool(share["downloads_enabled"]):
            return {"downloads_enabled": False, "export": None}
        export_id = self.repository.latest_exports(share["project_id"]).get(format_name)
        return {
            "downloads_enabled": True,
            "export": self.repository.get_export(export_id) if export_id else None,
        }
