"""Renders of a figure that is still being edited: the newest wins and nothing is stored."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

from .cancellation import Cancelled, CancelToken
from .figure_spec import FigureBoardSpec, FigureSpec, chart_ids, layer_ids
from .research_figure_render import KnownPlans, render_board
from .research_figure_sources import source
from .research_store import ResearchStore

# As many observations as the saved figure's selection keeps in memory.
MAX_KEPT_OBSERVATIONS = 200_000
# Seconds between looks at whether a waiting draft was overtaken.
WAIT = 0.1


class FigureDrafts:
    """Draws one editor's draft at a time, without a board, a job or a place in the job queue."""

    def __init__(self, store: ResearchStore, execution: Any) -> None:
        self.store, self.execution = store, execution
        self.lock = Lock()
        self.active: dict[tuple[str, str], tuple[int, CancelToken]] = {}
        # The charts of the last draft with their plans: results never change, and the next
        # draft is of the same charts.
        self.kept: tuple[str, dict[str, dict[str, Any]], KnownPlans] | None = None
        self.forgotten = 0

    def render(
        self, project_id: str, session: str, sequence: int, spec: FigureBoardSpec | FigureSpec
    ) -> dict[str, Any]:
        """The draft's image and its elements' boxes, or `superseded` once a newer draft came."""
        superseded = {"sequence": sequence, "superseded": True}
        key = (project_id, session)
        mine = (sequence, CancelToken())
        with self.lock:
            current = self.active.get(key)
            if current is not None:
                if current[0] > sequence:
                    return superseded
                current[1].cancel()
            self.active[key] = mine
        try:
            with self._turn(mine[1]):
                stacks = layer_ids(spec)
                loaded, plans = self._sources(
                    project_id, [item for stack in stacks for item in stack]
                )
                artifacts, scene = render_board(
                    [loaded[item] for item in chart_ids(spec)],
                    spec,
                    layers=[[loaded[item] for item in stack] for stack in stacks],
                    cancellation=mine[1],
                    draft=True,
                    known_plans=plans,
                )
        except Cancelled:
            return superseded
        finally:
            with self.lock:
                if self.active.get(key) is mine:
                    del self.active[key]
        return {
            "sequence": sequence,
            "superseded": False,
            "image": base64.b64encode(artifacts["png"]).decode("ascii"),
            **scene,
        }

    @contextmanager
    def _turn(self, token: CancelToken) -> Iterator[None]:
        """Wait for the research work before this draft, but give the thread back once overtaken:
        someone who keeps editing during a long export would otherwise take every one."""
        while not self.execution.acquire(timeout=WAIT):
            token.check()
        try:
            token.check()
            yield
        finally:
            self.execution.release()

    def _sources(
        self, project_id: str, identifiers: list[str]
    ) -> tuple[dict[str, dict[str, Any]], KnownPlans]:
        with self.lock:
            last, forgotten = self.kept, self.forgotten
            self.kept = None
        kept, plans = (last[1], last[2]) if last is not None and last[0] == project_id else ({}, {})
        with self.store.connect() as connection:
            loaded = {
                item: kept[item] if item in kept else source(connection, project_id, item)
                for item in dict.fromkeys(identifiers)
            }
        results = {
            item["scientific"]["resultSha256"] for item in loaded.values() if "scientific" in item
        }
        plans = {result: plan for result, plan in plans.items() if result in results}
        if sum(len(item["rows"]) for item in loaded.values()) <= MAX_KEPT_OBSERVATIONS:
            with self.lock:
                # The project may have been deleted while its charts were read.
                if self.forgotten == forgotten:
                    self.kept = (project_id, loaded, plans)
        return loaded, plans

    def forget(self) -> None:
        """Free the charts of the last draft."""
        with self.lock:
            self.kept = None
            self.forgotten += 1
