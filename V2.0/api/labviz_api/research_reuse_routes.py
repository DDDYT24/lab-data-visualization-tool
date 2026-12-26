"""Project-scoped local workflow reuse and immutable research output routes."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import APIRouter, Cookie, Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import Response
from pydantic import Field, TypeAdapter, ValidationError

from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_outputs import (
    RESEARCH_OUTPUT,
    OutputNotes,
    freeze_output,
    preview_output,
    save_bundle,
)
from .research_preparation import LIMITS, parse_sources
from .research_reuse import (
    NewTable,
    apply_template,
    install_reuse,
    preview_template,
    save_template,
    template_from_board,
    template_text,
    template_view,
)
from .research_store import ResearchStore
from .research_tiff import tiff_resolution
from .workflow_template import AnyTemplate, parse_template, template_file

#: The largest template file read; a recipe without data is far smaller.
MAX_TEMPLATE_FILE = 1_000_000
TEMPLATE_FILE: TypeAdapter[Any] = TypeAdapter(AnyTemplate)


class TemplateRequest(ResearchModel):
    board_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=100)


class ApplyTemplate(ResearchModel):
    token: str = Field(min_length=1, max_length=128)
    expected_revision: str | None = None


class OutputRequest(ResearchModel):
    board_id: str = Field(min_length=1, max_length=128)


class FreezeRequest(ResearchModel):
    token: str = Field(min_length=1, max_length=128)
    notes: OutputNotes
    reviewed_included_data: bool


class BundleRequest(OutputRequest):
    reviewed_included_data: bool


class FieldMapping(ResearchModel):
    fields: dict[str, str] = Field(max_length=128)


class TableChoice(FieldMapping):
    """Which of the uploaded files fills one of the template's tables, and its column names."""

    file: int = Field(ge=0)


class TableChoices(ResearchModel):
    tables: list[TableChoice]


def register_reuse_routes(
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
    if store is not None:
        install_reuse(store)

    def access(
        project_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> None:
        require_access(repository, project_id, user, guest_token, ready=True)
        available()

    router = APIRouter(
        prefix="/api/v1/projects/{project_id}/research", dependencies=[Depends(access)]
    )

    @contextmanager
    def work() -> Iterator[None]:
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                yield
        finally:
            slots.release()

    @router.get("/templates")
    def templates(project_id: str) -> dict[str, Any]:
        """The project's templates, newest first, and how many only a later version can read."""
        with available().connect() as c:
            rows = c.execute(
                "SELECT * FROM research_templates WHERE project_id=? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        listed = []
        for row in rows:
            try:
                listed.append(template_view(row["id"], row["spec_json"], row["created_at"]))
            except PreparationError as error:
                if error.code != "later-version":
                    raise
        return {"templates": listed, "later": len(rows) - len(listed)}

    @router.post("/templates")
    def create(
        project_id: str, body: TemplateRequest, repository: Any = repository_dep
    ) -> dict[str, Any]:
        with work():
            active = available()
            saved = save_template(
                active,
                project_id,
                template_from_board(active, project_id, body.board_id, body.name),
            )
            repository.mark_changed(project_id)
            return saved

    async def template_bytes(request: Request) -> bytes:
        data = b""
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_TEMPLATE_FILE:
                raise PreparationError("template-file-size", "The template is larger than 1 MB.")
        return data

    template_body = Depends(template_bytes)

    @router.post("/templates/import")
    def import_template(
        project_id: str, body: bytes = template_body, repository: Any = repository_dep
    ) -> dict[str, Any]:
        try:
            spec = TEMPLATE_FILE.validate_json(body)
        except (ValidationError, ValueError) as error:
            raise PreparationError(
                "template-file", "This file is not a template this version can read."
            ) from error
        saved = save_template(available(), project_id, spec)
        repository.mark_changed(project_id)
        return saved

    @router.get("/templates/{template_id}")
    def read(project_id: str, template_id: str) -> dict[str, Any]:
        return template_file(template_text(available(), project_id, template_id))

    uploads = File(..., alias="file")
    mapping_form = Form("{}")
    tables_form = Form(None)
    revision_form = Form(None, alias="expectedRevision")

    @router.post("/templates/{template_id}/preview")
    def preview(
        project_id: str,
        template_id: str,
        files: list[UploadFile] = uploads,
        mapping: str = mapping_form,
        tables: str | None = tables_form,
        expected_revision: str | None = revision_form,
    ) -> dict[str, Any]:
        """Draw a template from new data.

        `tables` gives each of the template's tables its file and column names. Without it, one
        file and one `mapping` fill them all.
        """
        with work():
            active = available()
            spec = parse_template(template_text(active, project_id, template_id))
            try:
                if tables is None:
                    fields = FieldMapping.model_validate({"fields": json.loads(mapping)}).fields
                    choices = [
                        TableChoice(
                            file=0, fields={k: v for k, v in fields.items() if k in table.columns}
                        )
                        for table in spec.sources
                    ]
                    unknown = set(fields) - {
                        name for table in spec.sources for name in table.columns
                    }
                else:
                    choices = TableChoices.model_validate({"tables": json.loads(tables)}).tables
                    unknown = set()
            except (ValidationError, ValueError) as error:
                raise PreparationError(
                    "template-mapping", "Use a JSON field-to-field mapping."
                ) from error
            if (
                unknown
                or len(choices) != len(spec.sources)
                or {choice.file for choice in choices} != set(range(len(files)))
            ):
                raise PreparationError(
                    "template-mapping",
                    "Map only listed source columns to non-empty replacement names.",
                )
            payloads: list[tuple[str, bytes]] = []
            for file in files:
                data = file.file.read(LIMITS["singleFileBytes"] + 1)
                payloads.append((file.filename or "replacement.csv", data))
                if sum(len(data) for _, data in payloads) > LIMITS["aggregateBytes"]:
                    raise PreparationError(
                        "aggregate-byte-limit", "The combined input exceeds 100 MiB."
                    )
            raws = [parse_sources(project_id, [file], replicates=True) for file in payloads]
            return preview_template(
                active,
                project_id,
                spec,
                [NewTable(raws[choice.file], choice.fields) for choice in choices],
                expected_revision,
            )

    @router.post("/template-apply")
    def apply(
        project_id: str, body: ApplyTemplate, repository: Any = repository_dep
    ) -> dict[str, Any]:
        with work():
            applied = apply_template(available(), project_id, body.token, body.expected_revision)
            repository.mark_changed(project_id)
            return applied

    @router.post("/outputs/preview")
    def output_preview(project_id: str, body: OutputRequest, dpi: str = "600") -> dict[str, Any]:
        with work():
            return preview_output(available(), project_id, body.board_id, tiff_resolution(dpi))

    @router.post("/outputs")
    def freeze(
        project_id: str, body: FreezeRequest, repository: Any = repository_dep
    ) -> dict[str, Any]:
        if not body.reviewed_included_data:
            raise PreparationError("output-review", "Review included data and identifiers first.")
        with work():
            output = freeze_output(available(), project_id, body.token, body.notes)
            repository.mark_changed(project_id)
            return output

    @router.post("/outputs/bundle")
    def bundle(
        project_id: str, body: BundleRequest, repository: Any = repository_dep
    ) -> dict[str, Any]:
        if not body.reviewed_included_data:
            raise PreparationError("output-review", "Review included data and identifiers first.")
        with work():
            output = save_bundle(available(), project_id, body.board_id)
            repository.mark_changed(project_id)
            return output

    @router.get("/outputs")
    def outputs(project_id: str) -> dict[str, Any]:
        with available().connect() as c:
            return {
                "outputs": [
                    {
                        "id": r["id"],
                        "kind": r["kind"] or RESEARCH_OUTPUT,
                        "boardId": r["board_id"],
                        "sha256": r["sha256"],
                        "createdAt": r["created_at"],
                    }
                    for r in c.execute(
                        "SELECT id,board_id,sha256,created_at,"
                        "json_extract(manifest_json,'$.kind') AS kind FROM research_outputs "
                        "WHERE project_id=? ORDER BY created_at DESC",
                        (project_id,),
                    )
                ]
            }

    @router.get("/outputs/{output_id}/download")
    def download(project_id: str, output_id: str) -> Response:
        active = available()
        with active.connect() as c:
            row = c.execute(
                "SELECT id,sha256,json_extract(manifest_json,'$.kind') AS kind "
                "FROM research_outputs WHERE project_id=? AND id=?",
                (project_id, output_id),
            ).fetchone()
        if row is None:
            raise PreparationError(
                "output-not-found", "This output is not available in the project."
            )
        return Response(
            active.artifacts.read(row["sha256"]),
            media_type="application/zip",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-SHA256": row["sha256"],
                "Content-Disposition": (
                    f'attachment; filename="{row["kind"] or RESEARCH_OUTPUT}-{row["id"]}.zip"'
                ),
            },
        )

    app.include_router(router)
