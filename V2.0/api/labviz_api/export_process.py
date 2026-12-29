"""Draws the files of an export in a process of its own, so that the service can go on answering.

Drawing is Python: in one process it and an edit wait for each other at every step. The process
holds no store and publishes nothing: it is sent plain data and sends the files back.
"""

from __future__ import annotations

import os
import pickle
import signal
import threading
import traceback
from collections.abc import Callable
from multiprocessing import get_context
from multiprocessing.context import SpawnProcess
from typing import Any

from .cancellation import WAIT, CancelToken
from .refusals import PreparationError

#: One end of a pipe; Windows and Linux have a class each.
type Pipe = Any
#: Seconds without an export after which the process and its memory are given back.
IDLE = 300.0
#: The time a cancelled export may still run on.
LOOK = 0.05


def _draw(pipe: Pipe) -> None:
    """The process itself: one drawing after another until the service closes the pipe."""
    # Ctrl+C in a terminal goes to both; the service then ends this process in its own order.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Drawing gains nothing from more threads, and each reserves memory from the start.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    # The slow part of the first drawing, done before anyone waits for it.
    from . import research_figure_render  # noqa: F401

    while True:
        try:
            function, args, options = pickle.loads(pipe.recv_bytes())
        except EOFError:
            return
        answer: tuple[bool, Any]
        try:
            answer = True, function(*args, **options)
        except Exception as error:
            error.add_note("In the export process:\n" + traceback.format_exc())
            answer = False, error
        try:
            payload = pickle.dumps(answer)
        except Exception as error:
            # Errors of other libraries cannot always be sent; their words can.
            payload = pickle.dumps((False, RuntimeError(f"{answer[1]!r}, not sent: {error!r}")))
        try:
            pipe.send_bytes(payload)
        except OSError:
            return


class ExportProcess:
    """One process, started when an export is likely and ended when none came for a while."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: tuple[SpawnProcess, Pipe] | None = None
        self._rest: threading.Timer | None = None

    def warm(self) -> None:
        """Start the process ahead of the export that probably follows; nobody waits for it."""
        if self._lock.acquire(blocking=False):
            try:
                self._pipe()
                self._rest_later()
            finally:
                self._lock.release()

    def run[**P, T](
        self,
        cancellation: CancelToken | None,
        function: Callable[P, T],
        *args: P.args,
        **options: P.kwargs,
    ) -> T:
        """What `function` returns or raises there. A cancelled one ends with its process."""
        work = pickle.dumps((function, args, options))
        while not self._lock.acquire(timeout=WAIT):
            if cancellation is not None:
                cancellation.check()
        try:
            done, answer = self._ask(work, cancellation)
            self._rest_later()
        except BaseException:
            self._end()
            raise
        finally:
            self._lock.release()
        if not done:
            raise answer
        result: T = answer
        return result

    def close(self) -> None:
        with self._lock:
            self._end()

    def _ask(self, work: bytes, cancellation: CancelToken | None) -> tuple[bool, Any]:
        # Someone may have ended the process, or the system for want of memory: once more, then.
        for _ in range(2):
            try:
                pipe = self._pipe()
                pipe.send_bytes(work)
                while not pipe.poll(LOOK):
                    if cancellation is not None:
                        cancellation.check()
                answer: tuple[bool, Any] = pickle.loads(pipe.recv_bytes())
                return answer
            except (EOFError, OSError):
                self._end()
        raise PreparationError(
            "export-stopped", "The process that draws the files ended before they were finished."
        )

    def _pipe(self) -> Pipe:
        """The way to the running process, which is started if there is none."""
        if self._rest is not None:
            self._rest.cancel()
            self._rest = None
        if self._running is None:
            spawn = get_context("spawn")
            here, there = spawn.Pipe()
            process = spawn.Process(target=_draw, args=(there,), name="labviz-export", daemon=True)
            process.start()
            # Held open here as well, it would hide that the process has ended.
            there.close()
            self._running = process, here
        return self._running[1]

    def _rest_later(self) -> None:
        self._rest = threading.Timer(IDLE, self._rest_now)
        self._rest.daemon = True
        self._rest.start()

    def _rest_now(self) -> None:
        # Busy again: that export sets the time anew.
        if self._lock.acquire(blocking=False):
            try:
                self._end()
            finally:
                self._lock.release()

    def _end(self) -> None:
        if self._rest is not None:
            self._rest.cancel()
            self._rest = None
        if self._running is not None:
            process, pipe = self._running
            self._running = None
            pipe.close()
            process.kill()
            process.join()
            process.close()
