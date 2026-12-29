"""What the figure routes keep between requests: one open figure, its last check, drafts, jobs."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from typing import Any

from pydantic_core import from_json

from .cancellation import WorkTurn
from .export_process import ExportProcess
from .preflight import PreflightReport
from .research_figure_board import SceneIndex
from .research_figure_draft import FigureDrafts
from .research_figure_jobs import FigureJobs
from .research_figure_store import artifact_row, is_drawn
from .research_preview import clear_previews, preview_png
from .research_store import ResearchStore

#: A larger figure is read again each time it is looked at.
MAX_KEPT_OBSERVATIONS = 200_000

OpenScene = tuple[str, str, dict[str, Any], SceneIndex]
#: Project, figure, width and resolution that a check was made for.
CheckKey = tuple[str, str, float | None, int]


class FigureWork:
    """One immutable board per application, at most `MAX_KEPT_OBSERVATIONS`.

    Access and existence checks always precede reuse. No export bytes are retained.
    """

    def __init__(
        self,
        store: ResearchStore,
        slots: threading.BoundedSemaphore,
        execution: WorkTurn,
        exports: ExportProcess,
    ) -> None:
        self.store = store
        self.execution = execution
        self.drafts = FigureDrafts(store, execution)
        self.jobs = FigureJobs(
            store, slots, execution, exports, self.publish, self.evict, self.warm
        )
        self._scene: OpenScene | None = None
        self._check: tuple[CheckKey, PreflightReport] | None = None
        self._check_lock = threading.Lock()
        self._check_generation = 0

    def remember(self, project_id: str, board_id: str, scene: dict[str, Any]) -> None:
        self._scene = None
        distinct = (
            sum(len(rows) for rows in scene.get("rowSets", {}).values())
            if "rowSets" in scene
            else len(scene["rows"])
        )
        if distinct <= MAX_KEPT_OBSERVATIONS:
            self._scene = (project_id, board_id, scene, SceneIndex.build(scene))

    def publish(
        self, project_id: str, board_id: str, scene: dict[str, Any], index: SceneIndex | None
    ) -> None:
        self._scene = (project_id, board_id, scene, index) if index is not None else None

    def evict(self) -> None:
        # A scene is a tree without cycles: it goes with its last name.
        self.drafts.forget()
        self._scene = None

    def warm(self, project_id: str, board_id: str, payload: bytes) -> None:
        preview_png(project_id, board_id, payload, 1400)
        # Deletion can precede the start of this optional work as well as occur
        # during resizing. Never leave a late warm-up cached for a deleted board.
        if not is_drawn(self.store, project_id, board_id):
            clear_previews(project_id)

    def clear_project(self, project_id: str) -> None:
        if self._scene is not None and self._scene[0] == project_id:
            self._scene = None
        self.drafts.forget()
        with self._check_lock:
            self._check_generation += 1
            if self._check is not None and self._check[0][0] == project_id:
                self._check = None
        clear_previews(project_id)

    def look[T](
        self,
        project_id: str,
        board_id: str,
        view: Callable[[dict[str, Any], SceneIndex | None], T],
    ) -> T:
        """What `view` finds in a drawn figure.

        A scene too large to be kept has no index and is looked at within the turn, so that no
        two of them are in memory at once.
        """
        kept = self._open_scene(project_id, board_id)
        if kept is None:
            # Acyclic frozen JSON/index preparation shares the research execution lock.
            # One cold build at a time; do not run cyclic collection on every row allocation.
            with self.execution:
                kept = self._open_scene(project_id, board_id)
                if kept is None:
                    scene = self._load(project_id, board_id)
                    kept = self._open_scene(project_id, board_id)
                    if kept is None:
                        return view(scene, None)
        return view(kept[2], kept[3])

    def _open_scene(self, project_id: str, board_id: str) -> OpenScene | None:
        kept = self._scene
        return kept if kept is not None and kept[:2] == (project_id, board_id) else None

    def _load(self, project_id: str, board_id: str) -> dict[str, Any]:
        restore_gc = gc.isenabled()
        if restore_gc:
            gc.disable()
        try:
            row = artifact_row(self.store, project_id, board_id, "scene_json")
            scene: dict[str, Any] = from_json(row["scene_json"])
            self.remember(project_id, board_id, scene)
            return scene
        finally:
            if restore_gc:
                gc.enable()

    def check_generation(self) -> int:
        with self._check_lock:
            return self._check_generation

    def kept_check(self, key: CheckKey) -> PreflightReport | None:
        with self._check_lock:
            return self._check[1] if self._check is not None and self._check[0] == key else None

    def keep_check(self, key: CheckKey, report: PreflightReport, generation: int) -> None:
        with self._check_lock:
            # Deletion can finish while the immutable artifacts are being inspected.
            if generation == self._check_generation:
                self._check = (key, report)
