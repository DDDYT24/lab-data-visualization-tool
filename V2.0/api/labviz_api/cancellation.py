"""Cooperative cancellation, and process-local tracking of synchronous exports and of drafts."""

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import monotonic
from typing import Any, Literal, TypedDict

OPERATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"

CancelStatus = Literal["cancelled", "cancelling", "not-cancellable"]


class CancelResponse(TypedDict):
    status: CancelStatus


class Cancelled(Exception):
    """A checkpoint observed an accepted cancellation."""


class OperationInUse(Exception):
    """An export already used this operation ID."""


class CancelToken:
    def __init__(self) -> None:
        self._lock = Lock()
        self._cancelled = False
        self._finished = False

    def cancel(self) -> bool:
        with self._lock:
            if self._finished:
                return False
            self._cancelled = True
            return True

    def check(self) -> None:
        with self._lock:
            if self._cancelled:
                raise Cancelled

    def finish(self) -> None:
        """Claim publication, after which cancellation cannot win."""
        with self._lock:
            if self._cancelled:
                raise Cancelled
            self._finished = True


_running: ContextVar[CancelToken | None] = ContextVar("running", default=None)


@contextmanager
def stopped_by(token: CancelToken | None) -> Iterator[None]:
    """Let `token` stop the calculation inside at its next checkpoint."""
    before = _running.set(token)
    try:
        yield
    finally:
        _running.reset(before)


def checkpoint() -> None:
    """Called between the steps of a long calculation, which knows nothing of who asked for it."""
    if (token := _running.get()) is not None:
        token.check()


#: Seconds that other work has to be over before idle work begins, so that it does not slip in
#: between the parts of an export or two edits.
QUIET = 0.2


class WorkTurn:
    """The one turn all research work shares. What nobody waits for takes it only while it is free,
    and ends at its next checkpoint once anything else asks for it."""

    def __init__(self) -> None:
        self._lock = Lock()
        #: Held for a moment, never while waiting: what other work sees of idle work, and idle work
        #: of other work, is then never half of a change.
        self._state = Lock()
        self._idle: CancelToken | None = None
        #: How much other work waits for the turn. Idle work does not begin before it.
        self._waiting = 0
        self._worked = -QUIET

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        with self._state:
            self._waiting += 1
            if self._idle is not None:
                self._idle.cancel()
        try:
            return self._lock.acquire(blocking, timeout)
        finally:
            with self._state:
                self._waiting -= 1

    def acquire_idle(self, token: CancelToken) -> bool:
        with self._state:
            if self._waiting or monotonic() - self._worked < QUIET:
                return False
            if not self._lock.acquire(blocking=False):
                return False
            self._idle = token
            return True

    def release(self) -> None:
        with self._state:
            if self._idle is None:
                self._worked = monotonic()
            self._idle = None
            self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


#: Seconds between looks at whether a waiting draft was overtaken.
WAIT = 0.1
#: Editors whose last sequence number is remembered; far more than are open at once.
MAX_SESSIONS = 256


class LatestDrafts:
    """The drafts of each open editor, one at a time: the newest wins and an older one stops."""

    def __init__(self, execution: Any) -> None:
        self.execution = execution
        self.lock = Lock()
        self.active: dict[tuple[str, str], tuple[int, CancelToken]] = {}
        # The lowest sequence number of each editor that is still answered.
        self._first: OrderedDict[tuple[str, str], int] = OrderedDict()

    def _answer_from(self, key: tuple[str, str], sequence: int) -> None:
        self._first[key] = max(sequence, self._first.get(key, 0))
        self._first.move_to_end(key)
        if len(self._first) > MAX_SESSIONS:
            self._first.popitem(last=False)

    @contextmanager
    def turn(
        self, project_id: str, session: str, sequence: int, *, idle: bool = False
    ) -> Iterator[CancelToken]:
        """The turn of one draft among all research work, taken without a place in the job queue.

        Raises `Cancelled` once a newer draft came: before the turn, at a checkpoint or at its end.
        An `idle` one is cancelled too when other work has the turn or asks for it.
        """
        key, token = (project_id, session), CancelToken()
        mine = (sequence, token)
        with self.lock:
            if sequence < self._first.get(key, 0):
                raise Cancelled
            self._answer_from(key, sequence)
            if (older := self.active.get(key)) is not None:
                older[1].cancel()
            self.active[key] = mine
        try:
            # Give the thread back once overtaken: someone who keeps editing during a long export
            # would otherwise take every one.
            if idle:
                if not self.execution.acquire_idle(token):
                    raise Cancelled
            else:
                while not self.execution.acquire(timeout=WAIT):
                    token.check()
            try:
                token.check()
                yield token
            except Exception:
                # Why an overtaken draft was refused is no news either.
                token.check()
                raise
            finally:
                self.execution.release()
            token.finish()
        finally:
            with self.lock:
                if self.active.get(key) is mine:
                    del self.active[key]

    def cancel(self, project_id: str, session: str, sequence: int) -> CancelStatus:
        """End the editor's drafts up to `sequence`, those still on their way included."""
        key = (project_id, session)
        with self.lock:
            self._answer_from(key, sequence + 1)
            current = self.active.get(key)
            if current is None or current[0] > sequence:
                return "cancelled"
            return "cancelling" if current[1].cancel() else "not-cancellable"


class ExportOperations:
    """Remember early cancellations and completed IDs for one minute."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._active: dict[tuple[str, str], CancelToken] = {}
        self._recent: dict[tuple[str, str], tuple[bool, float]] = {}

    def _expire(self, now: float) -> None:
        self._recent = {key: value for key, value in self._recent.items() if value[1] > now}

    @contextmanager
    def track(self, project_id: str, operation_id: str | None) -> Iterator[CancelToken | None]:
        if operation_id is None:
            yield None
            return
        key = (project_id, operation_id)
        with self._lock:
            self._expire(monotonic())
            previous = self._recent.get(key)
            if previous and previous[0]:
                raise Cancelled
            if previous or key in self._active:
                raise OperationInUse
            token = self._active[key] = CancelToken()
        cancelled = False
        try:
            yield token
        finally:
            with self._lock:
                try:
                    token.finish()
                except Cancelled:
                    cancelled = True
                    raise
                finally:
                    del self._active[key]
                    self._recent[key] = (cancelled, monotonic() + 60)

    def cancel(self, project_id: str, operation_id: str) -> CancelStatus:
        key = (project_id, operation_id)
        with self._lock:
            now = monotonic()
            self._expire(now)
            token = self._active.get(key)
            if token is not None:
                return "cancelling" if token.cancel() else "not-cancellable"
            previous = self._recent.get(key)
            if previous is not None:
                return "cancelled" if previous[0] else "not-cancellable"
            self._recent[key] = (True, now + 60)
            return "cancelled"
