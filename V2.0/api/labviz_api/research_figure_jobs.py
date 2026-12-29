"""Durable layout revisions and a bounded, restartable local artifact queue."""

from __future__ import annotations

import gc
import json
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic_core import to_json

from . import saved_work
from .cancellation import Cancelled, CancelStatus, CancelToken, WorkTurn
from .export_process import ExportProcess
from .figure_spec import (
    FigureBoardSpec,
    FigureSpec,
    as_figure,
    chart_ids,
    layer_ids,
)
from .persistence_types import STORAGE_FULL_MESSAGE, storage_full
from .refusals import PreparationError
from .research_figure_board import SceneIndex, read_board
from .research_figure_render import check_figure, check_layers, check_shared, render_board
from .research_figure_sources import source
from .research_figure_store import (
    CANCELLED_ERROR,
    cancel_job,
    claim_job,
    fail_job,
    job_error_text,
    panel_headers,
    publish_job,
    queue_board,
    refusal_text,
    requeue_job,
    restart_jobs,
)
from .research_panel_headers import HEADER_ONLY, source_header
from .research_store import ResearchStore
from .saved_work import panel_header

LOGGER = logging.getLogger(__name__)


# Preparation errors that depend on the machine or the moment, not on the saved figure.
RETRYABLE_CODES = frozenset({"chart-cjk-font", "export-stopped", "research-busy"})


@contextmanager
def _no_scans() -> Iterator[None]:
    """Without automatic scans of large live snapshots while many small objects are made."""
    before = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if before:
            gc.enable()


def draw_files(
    sources: list[dict[str, Any]],
    spec: FigureBoardSpec | FigureSpec,
    layers: list[list[dict[str, Any]]],
    cancellation: CancelToken | None = None,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, float]]:
    """The files of a figure, its scene and what each file took; runs in the export process."""
    formats: dict[str, float] = {}
    with _no_scans():
        artifacts, scene = render_board(
            sources, spec, timings=formats, layers=layers, cancellation=cancellation
        )
    # The cycles of its small objects, once.
    gc.collect()
    return artifacts, scene, formats


class FigureJobs:
    """One source API process, one executing job, at most one waiting job.

    The source launcher owns the database/profile mutex. This is not a multi-host worker.
    Existing synchronous research requests share the same slots and, while a figure is read and
    published but not while it is drawn, the execution lock.
    """

    def __init__(
        self,
        store: ResearchStore,
        slots: Any,
        execution: WorkTurn,
        exports: ExportProcess,
        on_ready: Callable[[str, str, dict[str, Any], SceneIndex | None], None] | None = None,
        on_start: Callable[[], None] | None = None,
        on_preview: Callable[[str, str, bytes], None] | None = None,
    ) -> None:
        self.store, self.slots, self.execution = store, slots, execution
        self.exports = exports
        self.on_ready = on_ready
        self.on_start = on_start
        self.on_preview = on_preview
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.thread: threading.Thread | None = None
        self.stopping = False
        self.owned: dict[str, CancelToken] = {}
        # Failures a full disk kept out of the database; tried again until they are in it.
        self.unrecorded: dict[str, str] = {}

    def start(self) -> None:
        with self.lock:
            if self.thread is not None:
                return
            self.stopping = False
            for identifier in restart_jobs(self.store):
                if self.slots.acquire(blocking=False):
                    self.owned[identifier] = CancelToken()
            self.thread = threading.Thread(
                target=self._run, name="labviz-figure-build", daemon=True
            )
            self.thread.start()
            self.wake.set()

    def close(self) -> None:
        with self.lock:
            self.stopping = True
            thread = self.thread
            self.wake.set()
        if thread is not None:
            thread.join()
        with self.lock:
            for _ in self.owned:
                self.slots.release()
            self.owned.clear()
            self.thread = None

    @contextmanager
    def _place(self, identifier: str) -> Iterator[None]:
        """Hold one of the two places for a figure; what is done inside puts it in the queue."""
        # The caller holds self.lock through the commit and ownership registration.
        if not self.slots.acquire(blocking=False):
            raise PreparationError("research-busy", "One job is running and one is waiting.")
        try:
            yield
        except BaseException:
            self.slots.release()
            raise
        self.owned[identifier] = CancelToken()
        self.wake.set()

    def save(self, project_id: str, spec: FigureBoardSpec | FigureSpec) -> dict[str, Any]:
        charts, placed, stacks = chart_ids(spec), as_figure(spec).panels, layer_ids(spec)
        check_figure(as_figure(spec))
        self.start()
        identifier = uuid4().hex
        keys = list(dict.fromkeys(charts + [key for stack in stacks for key in stack]))
        with self.lock:
            with self._place(identifier):
                stored = panel_headers(self.store, project_id, keys)
                headers, new_headers = {}, {}
                for chart_id in keys:
                    if chart_id in stored:
                        headers[chart_id] = panel_header(stored[chart_id])
                    else:
                        # Older charts are upgraded once, without rewriting their frozen bytes.
                        headers[chart_id] = source_header(source(self.store, project_id, chart_id))
                        new_headers[chart_id] = headers[chart_id]
                check_layers([[headers[key] for key in stack] for stack in stacks])
                panels = []
                for index, chart_id in enumerate(charts):
                    header = headers[chart_id]
                    panels.append(
                        {
                            **{
                                key: value
                                for key, value in header.items()
                                if key not in HEADER_ONLY
                            },
                            "label": placed[index].label,
                            "chartId": chart_id,
                            "title": placed[index].title or header["title"],
                        }
                    )
                check_shared(spec, [headers[key] for key in charts])
                queue_board(
                    self.store,
                    project_id,
                    identifier,
                    spec.model_dump_json(),
                    panels,
                    charts=keys,
                    new_headers=new_headers,
                )
            # Success is returned only after the revision and the pending job commit together.
            return read_board(self.store, project_id, identifier)

    def retry(self, project_id: str, identifier: str) -> dict[str, Any]:
        self.start()
        with self.lock:
            with self._place(identifier):
                requeue_job(self.store, project_id, identifier)
            return read_board(self.store, project_id, identifier)

    def cancel(self, project_id: str, identifier: str) -> CancelStatus:
        with self.lock:
            state = cancel_job(self.store, project_id, identifier)
            if state not in {"queued", "running"}:
                return "not-cancellable"
            token = self.owned.get(identifier)
            if token is not None:
                token.cancel()
                if state == "queued":
                    del self.owned[identifier]
                    self.slots.release()
            return "cancelled" if state == "queued" else "cancelling"

    def _run(self) -> None:
        while True:
            self.wake.wait(0.5)
            self.wake.clear()
            with self.lock:
                if self.stopping:
                    return
                for unrecorded in tuple(self.unrecorded.items()):
                    self._record(*unrecorded)
                pending = tuple(self.owned.items())
            for identifier, token in pending:
                with self.lock:
                    if self.stopping:
                        return
                failure: str | None = None
                try:
                    self._build(identifier, token)
                except Cancelled:
                    failure = CANCELLED_ERROR
                except PreparationError as error:
                    # The figure cannot be drawn as saved (a note outside its axes, a log
                    # axis over zero): another attempt would fail the same way. A missing
                    # font or a busy service belongs to this installation and moment
                    # instead, so that failure stays retryable.
                    failure = str(error) if error.code in RETRYABLE_CODES else refusal_text(error)
                except Exception as failed:
                    try:
                        token.check()
                    except Cancelled:
                        failure = CANCELLED_ERROR
                    else:
                        LOGGER.exception("Figure generation failed for %s", identifier)
                        failure = (
                            job_error_text("storage-full", STORAGE_FULL_MESSAGE)
                            if storage_full(failed)
                            else "Generation failed; layout retained. Retry generation."
                        )
                finally:
                    self._complete(identifier, token, failure)

    def _complete(self, identifier: str, token: CancelToken, failure: str | None) -> None:
        with self.lock:
            if self.owned.get(identifier) is not token:
                return
            if failure is not None:
                self._record(identifier, failure)
            del self.owned[identifier]
            self.slots.release()

    def _record(self, identifier: str, failure: str) -> None:
        """Write why a figure was not drawn; `running` without a job would never end."""
        try:
            fail_job(self.store, identifier, failure)
            self.unrecorded.pop(identifier, None)
        except Exception:
            if identifier not in self.unrecorded:
                LOGGER.exception("Could not record figure generation failure for %s", identifier)
            self.unrecorded[identifier] = failure

    def _build(self, identifier: str, token: CancelToken) -> None:
        attempt = uuid4().hex
        started = perf_counter()
        with self.execution:
            row = claim_job(self.store, identifier, attempt, check=token.check)
            if row is None:
                return
            if self.on_start:
                self.on_start()
            token.check()
            spec = saved_work.figure(row["spec_json"])
            charts, stacks = chart_ids(spec), layer_ids(spec)
            with _no_scans():
                loaded = {
                    key: source(self.store, row["project_id"], key)
                    for key in dict.fromkeys(charts + [key for stack in stacks for key in stack])
                }
            token.check()
            panels = json.loads(row["panels_json"])
            for panel in panels:
                if loaded[panel["chartId"]]["resultSha256"] != panel["resultSha256"]:
                    raise PreparationError(
                        "figure-source-changed", "The frozen source fingerprint changed."
                    )
        load_end = perf_counter()
        # Drawn without a SQLite connection, a write transaction or the turn: edits go on.
        artifacts, scene, formats = self.exports.run(
            token,
            draw_files,
            [loaded[key] for key in charts],
            spec,
            [[loaded[key] for key in stack] for stack in stacks],
        )
        render_end = perf_counter()
        del loaded
        self._publish(
            row,
            identifier,
            attempt,
            token,
            (artifacts, scene, panels),
            {
                **formats,
                "load": (load_end - started) * 1000,
                "render": (render_end - load_end) * 1000,
            },
        )

    def _publish(
        self,
        row: Any,
        identifier: str,
        attempt: str,
        token: CancelToken,
        drawn: tuple[dict[str, bytes], dict[str, Any], list[dict[str, Any]]],
        spent: dict[str, float],
    ) -> None:
        artifacts, scene, panels = drawn
        started = perf_counter()
        scene["panelMetadata"] = panels
        with self.execution:
            taken = perf_counter()
            scene_json = to_json(scene, ensure_ascii=False, round_trip=True).decode("utf-8")
            serialized = perf_counter()
            # Prepare the bounded interaction cache before publication, without a writer lock.
            # First inspection reuses these exact rows instead of decoding the large JSON again.
            distinct = sum(len(rows) for rows in scene["rowSets"].values())
            with _no_scans():
                index = SceneIndex.build(scene) if self.on_ready and distinct <= 200_000 else None
        indexed = perf_counter()
        token.check()
        commit_started = indexed

        def timings() -> dict[str, float]:
            return {
                **spent,
                "index": (indexed - serialized) * 1000,
                "serialization": (serialized - taken) * 1000,
                "serializeAndWriteBeforeCommit": (serialized - taken + perf_counter() - indexed)
                * 1000,
            }

        def install_scene() -> None:
            # Install the already-built cache before commit makes ready visible.
            # Inspect checks the committed artifact row first; failed commits cannot
            # expose this cache. This avoids a first-read race with post-commit publication.
            nonlocal commit_started
            if self.on_ready:
                self.on_ready(row["project_id"], identifier, scene, index)
            commit_started = perf_counter()

        if not publish_job(
            self.store,
            identifier,
            attempt,
            artifacts,
            scene_json,
            timings=timings,
            before_commit=install_scene,
        ):
            return
        LOGGER.info(
            "Figure artifacts committed: commit=%.2fms total=%.2fms",
            (perf_counter() - commit_started) * 1000,
            spent["load"] + spent["render"] + (perf_counter() - started) * 1000,
        )
        preview_payload = artifacts["png"] if self.on_preview else None
        del artifacts, scene_json
        scene = {}  # Named by install_scene, so it cannot be deleted.
        # Optional screen work follows the atomic publication of all three
        # immutable exports. A failed preview never invalidates a ready board.
        if self.on_preview and preview_payload is not None:
            try:
                self.on_preview(row["project_id"], identifier, preview_payload)
            except Exception:
                LOGGER.debug("Screen preview warm-up failed; retry on demand", exc_info=True)
