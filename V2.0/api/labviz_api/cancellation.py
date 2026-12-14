"""Cooperative cancellation and process-local tracking for synchronous exports."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from time import monotonic
from typing import Literal, TypedDict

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
