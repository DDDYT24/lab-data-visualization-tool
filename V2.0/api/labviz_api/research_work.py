"""What the research routes share: the local store, two places, and one turn to calculate in."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, cast

from fastapi import Depends, Request

from .cancellation import WorkTurn
from .export_process import ExportProcess
from .http_access import GuestCookie, OptionalUser, project_store, require_project_access
from .refusals import PreparationError
from .research_chart_draft import ChartDrafts
from .research_figure_board import board_sources, read_board
from .research_figure_render import render_board
from .research_figure_work import FigureWork
from .research_store import ResearchStore


class ResearchWork:
    """`store` is None with PostgreSQL, which has no research data: every use of it is refused."""

    def __init__(self, store: ResearchStore | None) -> None:
        self.store = store
        self.slots = threading.BoundedSemaphore(2)
        self.execution = WorkTurn()
        #: Files are opened as projects one after another, beside the two places.
        self.openings = threading.Lock()
        self.exports = ExportProcess()
        self.chart_drafts = ChartDrafts(store, self.execution) if store else None
        self.figures = (
            FigureWork(store, self.slots, self.execution, self.exports) if store else None
        )

    def available(self) -> ResearchStore:
        return _local(self.store)

    def available_drafts(self) -> ChartDrafts:
        return _local(self.chart_drafts)

    def available_figures(self) -> FigureWork:
        return _local(self.figures)

    @contextmanager
    def place(self) -> Iterator[None]:
        """One of two: one runs and one waits, and who comes third is asked to come again."""
        if not self.slots.acquire(blocking=False):
            raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
        try:
            yield
        finally:
            self.slots.release()

    def figure_tiff(self, project_id: str, board_id: str, dpi: int) -> bytes:
        """Of a saved figure, drawn in the export process. The caller holds a place, no turn."""
        store = self.available()
        with self.execution:
            panels, spec, layers = board_sources(
                store, project_id, read_board(store, project_id, board_id)
            )
        artifacts, _ = self.exports.run(
            None, render_board, panels, spec, layers=layers, tiff_dpi=dpi
        )
        return artifacts["tiff"]

    def apart[**P, T](self, function: Callable[P, T], *args: P.args, **options: P.kwargs) -> T:
        """Call a function in the export process."""
        return self.exports.run(None, function, *args, **options)

    @contextmanager
    def turn(self) -> Iterator[None]:
        with self.place(), self.execution:
            yield


def _local[T](part: T | None) -> T:
    if part is None:
        raise PreparationError(
            "research-local-only",
            "Research preparation is currently available in the local SQLite profile.",
        )
    return part


def research_work(request: Request) -> ResearchWork:
    return cast(ResearchWork, request.app.state.research)


Work = Annotated[ResearchWork, Depends(research_work)]
#: The project store with what only the local one has (`mark_changed`).
ProjectRows = Annotated[Any, Depends(project_store)]


def research_access(
    project_id: str,
    user: OptionalUser,
    repository: ProjectRows,
    work: Work,
    guest_token: GuestCookie = None,
) -> None:
    """For routers where every route needs a ready project and the local store."""
    require_project_access(repository, project_id, user, guest_token, ready=True)
    work.available()
