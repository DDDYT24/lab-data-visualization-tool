"""Project-scoped local workflow reuse and immutable research output routes."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import Field, TypeAdapter, ValidationError

from . import saved_work
from .refusals import PreparationError, readable
from .research_contract import ResearchModel
from .research_output_store import output_row, output_rows
from .research_outputs import (
    RESEARCH_OUTPUT,
    OutputNotes,
    freeze_output,
    preview_output,
    previewed_output,
    save_bundle,
)
from .research_preparation import parse_sources
from .research_reuse import (
    NewTable,
    apply_template,
    names_for,
    preview_template,
    save_template,
    template_from_board,
    template_view,
)
from .research_template_store import template_rows, template_text
from .research_tiff import tiff_resolution
from .research_work import ProjectRows, Work, research_access
from .table_labels import refuse_labels
from .table_rules import LIMITS
from .workflow_template import AnyTemplate

router = APIRouter(
    prefix="/api/v1/projects/{project_id}/research", dependencies=[Depends(research_access)]
)
UPLOADS = File(..., alias="file")
MAPPING_FORM = Form("{}")
TABLES_FORM = Form(None)
REVISION_FORM = Form(None, alias="expectedRevision")
DATA_FORM = Form(False, alias="labelsAreData")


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


@router.get("/templates")
def templates(project_id: str, work: Work) -> dict[str, Any]:
    """The project's templates, newest first, and how many only a later version can read."""
    listed, later = readable(
        template_rows(work.available(), project_id),
        lambda row: template_view(row["id"], row["spec_json"], row["created_at"]),
    )
    return {"templates": listed, "later": later}


@router.post("/templates")
def create(
    project_id: str, body: TemplateRequest, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    with work.turn():
        active = work.available()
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


TemplateBytes = Annotated[bytes, Depends(template_bytes)]


@router.post("/templates/import")
def import_template(
    project_id: str, body: TemplateBytes, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    try:
        spec = TEMPLATE_FILE.validate_json(body)
    except (ValidationError, ValueError) as error:
        raise PreparationError(
            "template-file", "This file is not a template this version can read."
        ) from error
    saved = save_template(work.available(), project_id, spec)
    repository.mark_changed(project_id)
    return saved


@router.get("/templates/{template_id}")
def read(project_id: str, template_id: str, work: Work) -> dict[str, Any]:
    return saved_work.template_file(template_text(work.available(), project_id, template_id))


@router.post("/templates/{template_id}/preview")
def preview(
    project_id: str,
    template_id: str,
    work: Work,
    files: list[UploadFile] = UPLOADS,
    mapping: str = MAPPING_FORM,
    tables: str | None = TABLES_FORM,
    expected_revision: str | None = REVISION_FORM,
    labels_are_data: bool = DATA_FORM,
) -> dict[str, Any]:
    """Draw a template from new data.

    `tables` gives each of the template's tables its file and column names. Without it, one
    file and one `mapping` fill them all.
    """
    with work.turn():
        active = work.available()
        spec = saved_work.template(template_text(active, project_id, template_id))
        try:
            if tables is None:
                fields = FieldMapping.model_validate({"fields": json.loads(mapping)}).fields
                choices = [
                    TableChoice(
                        file=0, fields={k: v for k, v in fields.items() if k in table.columns}
                    )
                    for table in spec.sources
                ]
                unknown = set(fields) - {name for table in spec.sources for name in table.columns}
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
        # One file is one table, also where it fills several.
        filled = {choice.file: at for at, choice in reversed(list(enumerate(choices)))}
        raws = [
            parse_sources(project_id, [file], names=names_for(spec.sources[filled[index]]))
            for index, file in enumerate(payloads)
        ]
        for raw in raws:
            if not labels_are_data:
                refuse_labels(raw, None)
        return preview_template(
            active,
            project_id,
            spec,
            [NewTable(raws[choice.file], choice.fields) for choice in choices],
            expected_revision,
        )


@router.post("/templates/{template_id}/columns")
def template_columns(
    project_id: str,
    template_id: str,
    work: Work,
    file: UploadFile,
    table: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """What the columns of a new file are called as one of the template's tables."""
    with work.turn():
        spec = saved_work.template(template_text(work.available(), project_id, template_id))
        if table >= len(spec.sources):
            raise PreparationError("template-mapping", "The template has no such table.")
        payload = file.file.read(LIMITS["singleFileBytes"] + 1)
        raw = parse_sources(
            project_id,
            [(file.filename or "replacement.csv", payload)],
            names=names_for(spec.sources[table]),
        )
        return {"columns": [name for name in raw["columns"] if not name.startswith("__labviz_")]}


@router.post("/template-apply")
def apply(
    project_id: str, body: ApplyTemplate, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    with work.turn():
        applied = apply_template(work.available(), project_id, body.token, body.expected_revision)
        repository.mark_changed(project_id)
        return applied


@router.post("/outputs/preview")
def output_preview(
    project_id: str, body: OutputRequest, work: Work, dpi: str = "600"
) -> dict[str, Any]:
    resolution = tiff_resolution(dpi)
    with work.place():
        tiff = work.figure_tiff(project_id, body.board_id, resolution)
        # Without the turn, here and below: it reads only what is saved for good.
        return preview_output(
            work.available(), project_id, body.board_id, resolution, tiff, work.apart
        )


@router.post("/outputs")
def freeze(
    project_id: str, body: FreezeRequest, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    if not body.reviewed_included_data:
        raise PreparationError("output-review", "Review included data and identifiers first.")
    with work.place():
        store = work.available()
        tiff = work.figure_tiff(project_id, *previewed_output(store, project_id, body.token))
        output = freeze_output(store, project_id, body.token, body.notes, tiff, work.apart)
        repository.mark_changed(project_id)
        return output


@router.post("/outputs/bundle")
def bundle(
    project_id: str, body: BundleRequest, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    if not body.reviewed_included_data:
        raise PreparationError("output-review", "Review included data and identifiers first.")
    with work.place():
        output = save_bundle(work.available(), project_id, body.board_id)
        repository.mark_changed(project_id)
        return output


@router.get("/outputs")
def outputs(project_id: str, work: Work) -> dict[str, Any]:
    return {
        "outputs": [
            {
                "id": r["id"],
                "kind": r["kind"] or RESEARCH_OUTPUT,
                "boardId": r["board_id"],
                "sha256": r["sha256"],
                "createdAt": r["created_at"],
            }
            for r in output_rows(work.available(), project_id)
        ]
    }


@router.get("/outputs/{output_id}/download")
def download(project_id: str, output_id: str, work: Work) -> Response:
    active = work.available()
    row = output_row(active, project_id, output_id)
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
