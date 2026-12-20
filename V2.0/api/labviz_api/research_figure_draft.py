"""Renders of a figure that is still being edited: the newest wins and nothing is stored."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any, cast

from .cancellation import Cancelled, CancelToken
from .figure_spec import FigureBoardSpec, FigureSpec, as_figure, chart_ids, layer_ids
from .refusals import PreparationError
from .research_figure_moves import FigureMove, Movable, PartKey, clamped
from .research_figure_render import KnownPlans, figure_inches, render_board
from .research_figure_sources import source
from .research_store import ResearchStore

# As many observations as the saved figure's selection keeps in memory.
MAX_KEPT_OBSERVATIONS = 200_000
# Seconds between looks at whether a waiting draft was overtaken.
WAIT = 0.1
# A part that is drawn further than this from where it was dropped is placed again: moving it may
# change the layout, as when a panel no longer keeps room for its legend.
DROP_TOLERANCE_INCHES = 0.2 / 25.4
DROP_DRAWS = 3
Spec = FigureBoardSpec | FigureSpec


def part_of(parts: dict[PartKey, Movable], key: PartKey) -> Movable:
    if (part := parts.get(key)) is None:
        raise PreparationError("figure-part-gone", "This part is no longer on the figure.")
    return part


class FigureDrafts:
    """Draws one editor's draft at a time, without a board, a job or a place in the job queue."""

    def __init__(self, store: ResearchStore, execution: Any) -> None:
        self.store, self.execution = store, execution
        self.lock = Lock()
        self.active: dict[tuple[str, str], tuple[int, CancelToken]] = {}
        # The charts of the last draft with their plans: results never change, and the next
        # draft is of the same charts.
        self.kept: tuple[str, dict[str, dict[str, Any]], KnownPlans] | None = None
        # The last draft with its movable parts: what is dropped was taken from that image.
        self.last: tuple[str, str, dict[PartKey, Movable]] | None = None
        self.forgotten = 0

    def render(
        self, project_id: str, session: str, sequence: int, draft: Spec | FigureMove
    ) -> dict[str, Any]:
        """The draft's image and its elements' boxes, or `superseded` once a newer draft came.

        After a move, the draft is drawn with the part where it was dropped, and `change` holds
        the field that puts it there."""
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
                view = (
                    self._moved(project_id, draft, mine[1])
                    if isinstance(draft, FigureMove)
                    else self._drawn(project_id, draft, mine[1])[0]
                )
        except Cancelled:
            return superseded
        finally:
            with self.lock:
                if self.active.get(key) is mine:
                    del self.active[key]
        return {"sequence": sequence, "superseded": False, **view}

    def _drawn(
        self, project_id: str, spec: Spec, token: CancelToken
    ) -> tuple[dict[str, Any], dict[PartKey, Movable]]:
        stacks = layer_ids(spec)
        loaded, plans, forgotten = self._sources(
            project_id, [item for stack in stacks for item in stack]
        )
        artifacts, scene = render_board(
            [loaded[item] for item in chart_ids(spec)],
            spec,
            layers=[[loaded[item] for item in stack] for stack in stacks],
            cancellation=token,
            draft=True,
            known_plans=plans,
        )
        with self.lock:
            parts = scene.pop("parts")
            if self.forgotten == forgotten:
                self.last = (project_id, spec.model_dump_json(), parts)
        return {"image": base64.b64encode(artifacts["png"]).decode("ascii"), **scene}, parts

    def _moved(self, project_id: str, move: FigureMove, token: CancelToken) -> dict[str, Any]:
        with self.lock:
            last = self.last
        if last is not None and last[:2] == (project_id, move.figure.model_dump_json()):
            parts = last[2]
        else:
            _, parts = self._drawn(project_id, move.figure, token)
        figure = as_figure(move.figure)
        part = part_of(parts, move.part)
        size = figure_inches(figure)
        step = clamped(part, move.by)
        target = part.at[0] + step[0], part.at[1] + step[1]
        for _ in range(DROP_DRAWS):
            figure, change = part.change(figure, *step)
            view, parts = self._drawn(project_id, figure, token)
            before, part = part, part_of(parts, move.part)
            left = target[0] - part.at[0], target[1] - part.at[1]
            if all(
                abs(rest) * inches <= DROP_TOLERANCE_INCHES
                for rest, inches in zip(left, size, strict=True)
            ):
                break
            # Margins that follow a column's width take back a share of what its edge is moved.
            kept = [
                (now - was) / by if by and move.kind.endswith("Edge") else 1.0
                for now, was, by in zip(part.at, before.at, step, strict=True)
            ]
            step = cast(
                tuple[float, float],
                tuple(
                    rest / share if 0.2 < share < 5 else rest
                    for rest, share in zip(left, kept, strict=True)
                ),
            )
        return {**view, "change": change}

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
    ) -> tuple[dict[str, dict[str, Any]], KnownPlans, int]:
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
        return loaded, plans, forgotten

    def forget(self) -> None:
        """Free the charts of the last draft."""
        with self.lock:
            self.kept = self.last = None
            self.forgotten += 1
