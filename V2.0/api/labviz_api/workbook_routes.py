"""A newer version of a linked workbook, and a figure drawn again on the data taken over."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import ValidationError

from .figure_redraw import redraw_figure
from .figure_spec import AnyFigure
from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_work import ProjectRows, Work, research_access
from .table_rules import LIMITS
from .workbook_changes import WorkbookRequest, compare_workbook

router = APIRouter(
    prefix="/api/v1/projects/{project_id}/research", dependencies=[Depends(research_access)]
)
# One for each: a shared one would give both parts the name of the last. The request is a file
# too, because a form field holds at most 1 MiB and a grid can be larger.
FILE, REQUEST, FILES = File(), File(), File(default=None)


class RedrawRequest(ResearchModel):
    figure: AnyFigure
    revision_id: str


def content(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    if len(files) > LIMITS["filesPerImport"]:
        raise PreparationError("file-count-limit", "Choose at most five files.")
    return [
        (file.filename or "data.csv", file.file.read(LIMITS["singleFileBytes"] + 1))
        for file in files
    ]


@router.post("/workbook/compare")
def compare(
    project_id: str,
    work: Work,
    file: UploadFile = FILE,
    request: UploadFile = REQUEST,
    files: list[UploadFile] | None = FILES,
) -> dict[str, Any]:
    """What this version of the workbook changes in the data sent along; nothing is stored."""
    body = request.file.read(LIMITS["singleFileBytes"] + 1)
    if len(body) > LIMITS["singleFileBytes"]:
        raise PreparationError("aggregate-byte-limit", "The table exceeds 50 MiB.")
    try:
        asked = WorkbookRequest.model_validate_json(body)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise PreparationError(
            "invalid-research-plan", str(error), detail=f"{where}: {first['msg']}"
        ) from error
    with work.turn():
        [(name, payload)] = content([file])
        return compare_workbook(
            work.available(), project_id, asked, name, payload, content(files or [])
        )


@router.post("/figure-redraws")
def redraw(
    project_id: str, body: RedrawRequest, repository: ProjectRows, work: Work
) -> dict[str, Any]:
    """The figure on the applied data, not saved; its new charts are."""
    with work.turn():
        answer = redraw_figure(work.available(), project_id, body.figure, body.revision_id)
        if answer["charts"]:
            repository.mark_changed(project_id)
        return answer
