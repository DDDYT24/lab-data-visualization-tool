"""Draws the files of an export in a process of its own, so that the service can go on answering.

Drawing is Python: in one process it and an edit wait for each other at every step. The process
holds no store and publishes nothing: it is sent plain data and sends the files back.
"""

from __future__ import annotations

import logging
import os
import pickle
import signal
import threading
import traceback
from collections.abc import Callable
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.context import SpawnProcess
from typing import Any

from .cancellation import WAIT, CancelToken
from .error_origin import origin
from .refusals import PreparationError

LOGGER = logging.getLogger(__name__)

#: One end of a pipe; Windows and Linux have a class each.
type Pipe = Any
#: Seconds without an export after which the process and its memory are given back.
IDLE = 300.0
#: What the process sends once, when it can draw.
READY = b"ready"
#: The time a cancelled export may still run on.
LOOK = 0.05


def _draw(pipe: Pipe) -> None:
    """The process itself: one drawing after another until the service closes the pipe."""
    # Ctrl+C in a terminal goes to both; the service then ends this process in its own order.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Drawing gains nothing from more threads, and each reserves memory from the start.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    # The slow part of the first drawing, done before anyone waits for it: libraries and fonts.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from . import research_figure_render  # noqa: F401

    figure = Figure()
    figure.subplots().set_title("0")
    canvas: Any = FigureCanvasAgg(figure)
    canvas.draw()
    del figure, canvas
    pipe.send_bytes(READY)
    while True:
        try:
            function, args, options = pickle.loads(pipe.recv_bytes())
        except EOFError:
            return
        answer: tuple[bool, Any]
        try:
            answer = True, function(*args, **options)
        except Exception as error:
            answer = False, _sendable(error)
        try:
            pipe.send_bytes(pickle.dumps(answer))
        except OSError:
            return
        # Not kept until the next drawing: a large figure is hundreds of megabytes.
        del function, args, options, answer


def _sendable(error: Exception) -> Exception:
    """The error with where it arose, which its traceback would tell only here."""
    error.add_note("In the export process:\n" + traceback.format_exc())
    place = origin(error)
    try:
        pickle.loads(pickle.dumps(error))
    except Exception:
        # Errors of other libraries cannot always be sent; their words can.
        error = RuntimeError(repr(error))
    error.__dict__["origin"] = place
    return error


class ExportProcess:
    """One process, started when an export is likely and ended when none came for a while."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: tuple[SpawnProcess, Pipe] | None = None
        self._ready = False
        self._rest: threading.Timer | None = None

    def warm(self) -> None:
        """Start the process ahead of the export that probably follows; nobody waits for it."""
        if self._lock.acquire(blocking=False):
            try:
                self._start()
                self._rest_later()
            except Exception:
                # Such as too little memory. What was asked for is done; an export will say so.
                LOGGER.warning("The export process could not be started", exc_info=True)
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
            try:
                raise answer
            finally:
                # The error leads to this frame: without a circle both go at once.
                del answer, work
        result: T = answer
        return result

    def close(self) -> None:
        with self._lock:
            self._end()

    def _ask(self, work: bytes, cancellation: CancelToken | None) -> tuple[bool, Any]:
        # Someone may have ended the process, or the system for want of memory: once more, then.
        for _ in range(2):
            try:
                self._start()
                # Sent only to a process that reads: nothing can end a send that is not read.
                if not self._ready:
                    self._receive(cancellation)
                    self._ready = True
                assert self._running is not None
                self._running[1].send_bytes(work)
                answer: tuple[bool, Any] = pickle.loads(self._receive(cancellation))
                return answer
            except (EOFError, OSError):
                LOGGER.warning("The export process ended or could not start", exc_info=True)
                self._end()
        raise PreparationError(
            "export-stopped", "The process that draws the files ended before they were finished."
        )

    def _receive(self, cancellation: CancelToken | None) -> bytes:
        assert self._running is not None
        process, pipe = self._running
        # The process too: one that ends while it starts leaves the pipe open on Windows.
        while not (ready := wait([pipe, process.sentinel], LOOK)):
            if cancellation is not None:
                cancellation.check()
        if pipe not in ready and not pipe.poll():
            raise EOFError
        payload: bytes = pipe.recv_bytes()
        return payload

    def _start(self) -> None:
        """Start the process unless it runs."""
        if self._rest is not None:
            self._rest.cancel()
            self._rest = None
        if self._running is None:
            spawn = get_context("spawn")
            here, there = spawn.Pipe()
            process = spawn.Process(target=_draw, args=(there,), name="labviz-export", daemon=True)
            process.start()
            there.close()
            self._running, self._ready = (process, here), False

    def _rest_later(self) -> None:
        self._rest = threading.Timer(IDLE, self._rest_now)
        self._rest.daemon = True
        try:
            self._rest.start()
        except RuntimeError:
            # No thread to be had: the process stays until the next export, which is no reason
            # to lose this one.
            self._rest = None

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
