"""A newer version of a linked workbook, and a figure drawn again on the data taken over."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import APIRouter, Cookie, Depends, FastAPI, File, UploadFile
from pydantic import ValidationError

from .figure_redraw import redraw_figure
from .figure_spec import AnyFigure
from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_preparation import LIMITS
from .research_store import ResearchStore
from .workbook_changes import WorkbookRequest, compare_workbook


class RedrawRequest(ResearchModel):
    figure: AnyFigure
    revision_id: str


def register_workbook_routes(
    app: FastAPI,
    available: Callable[[], ResearchStore],
    user_dep: Any,
    repository_dep: Any,
    require_access: Callable[..., Any],
    guest_cookie: str,
    slots: Any,
    execution: Any,
) -> None:
    def access(
        project_id: str,
        user: Any = user_dep,
        guest_token: str | None = Cookie(default=None, alias=guest_cookie),
        repository: Any = repository_dep,
    ) -> Any:
        require_access(repository, project_id, user, guest_token, ready=True)
        available()
        return repository

    router = APIRouter(prefix="/api/v1/projects/{project_id}/research")
    access_dep = Depends(access)
    # One for each: a shared one would give both parts the name of the last.
    file_dep, request_dep, files_dep = File(), File(), File(default=None)

    @contextmanager
    def work() -> Iterator[None]:
        if not slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            with execution:
                yield
        finally:
            slots.release()

    def content(files: list[UploadFile]) -> list[tuple[str, bytes]]:
        if len(files) > LIMITS["filesPerImport"]:
            raise PreparationError("file-count-limit", "Choose at most five files.")
        return [
            (file.filename or "data.csv", file.file.read(LIMITS["singleFileBytes"] + 1))
            for file in files
        ]

    @router.post("/workbook/compare", dependencies=[access_dep])
    def compare(
        project_id: str,
        file: UploadFile = file_dep,
        # A file, because a form field holds at most 1 MiB and a grid can be larger.
        request: UploadFile = request_dep,
        files: list[UploadFile] | None = files_dep,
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
        with work():
            [(name, payload)] = content([file])
            return compare_workbook(
                available(), project_id, asked, name, payload, content(files or [])
            )

    @router.post("/figure-redraws")
    def redraw(
        project_id: str, body: RedrawRequest, repository: Any = access_dep
    ) -> dict[str, Any]:
        """The figure on the applied data, not saved; its new charts are."""
        with work():
            answer = redraw_figure(available(), project_id, body.figure, body.revision_id)
            if answer["charts"]:
                repository.mark_changed(project_id)
            return answer

    app.include_router(router)
