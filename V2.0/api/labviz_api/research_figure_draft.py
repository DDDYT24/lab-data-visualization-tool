"""Renders of a figure that is still being edited: the newest wins and nothing is stored."""

from __future__ import annotations

import base64
from threading import Lock
from typing import Any

from .cancellation import Cancelled, CancelToken
from .figure_spec import FigureBoardSpec, FigureSpec, layer_ids
from .research_figure_render import render_board
from .research_figure_sources import source
from .research_store import ResearchStore

# As many observations as the saved figure's selection keeps in memory.
MAX_KEPT_OBSERVATIONS = 200_000


class FigureDrafts:
    """Draws one editor's draft at a time, without a board, a job or a place in the job queue."""

    def __init__(self, store: ResearchStore, execution: Any) -> None:
        self.store, self.execution = store, execution
        self.lock = Lock()
        self.active: dict[tuple[str, str], tuple[int, CancelToken]] = {}
        # The charts of the last draft: their results never change, and the next draft is of them.
        self.kept: tuple[str, dict[str, dict[str, Any]]] | None = None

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
            with self.execution:
                mine[1].check()
                stacks = layer_ids(spec)
                loaded = self._sources(project_id, [item for stack in stacks for item in stack])
                layers = [[loaded[item] for item in stack] for stack in stacks]
                artifacts, scene = render_board(
                    [stack[0] for stack in layers],
                    spec,
                    layers=layers,
                    cancellation=mine[1],
                    draft=True,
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

    def _sources(self, project_id: str, identifiers: list[str]) -> dict[str, dict[str, Any]]:
        kept = self.kept[1] if self.kept is not None and self.kept[0] == project_id else {}
        self.kept = None
        with self.store.connect() as connection:
            loaded = {
                item: kept[item] if item in kept else source(connection, project_id, item)
                for item in dict.fromkeys(identifiers)
            }
        if sum(len(item["rows"]) for item in loaded.values()) <= MAX_KEPT_OBSERVATIONS:
            self.kept = (project_id, loaded)
        return loaded

    def forget(self) -> None:
        """Free the charts of the last draft."""
        self.kept = None
