"""The last failures of the service, as a problem report may show them.

An entry holds a code, a time and a place in the program: the template of a route, or a file of
this package with a line. It never holds a message, an address or an argument, because those can
carry the names and values of a user. What does not have the form of a code or a place is left out.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .installed_profile import atomic_json

LIMIT = 30
MAX_BODY = 65536
PACKAGE = Path(__file__).resolve().parent
CODE = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+){0,9}")
PLACE = re.compile(
    r"(?:[A-Z]{3,7} (?:/[a-z0-9-]+|/\{[a-z_]+\})+)?(?: ?[A-Za-z]{1,60} in [a-z0-9_/]+\.py:\d+)?"
)


def system() -> str:
    if sys.platform == "win32":
        build = sys.getwindowsversion().build
        return f"Windows {11 if build >= 22000 else 10} ({build})"
    return sys.platform


def origin(error: BaseException) -> str:
    """The kind of an error and the last line of this package it passed."""
    found = ""
    step = error.__traceback__
    while step is not None:
        path = Path(step.tb_frame.f_code.co_filename)
        if path.is_relative_to(PACKAGE):
            found = f" in {path.relative_to(PACKAGE).as_posix()}:{step.tb_lineno}"
        step = step.tb_next
    return type(error).__name__ + found if found else ""


def wellformed(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and entry.keys() == {"time", "code", "status", "place", "count"}
        and isinstance(entry["code"], str)
        and CODE.fullmatch(entry["code"]) is not None
        and isinstance(entry["place"], str)
        and PLACE.fullmatch(entry["place"]) is not None
        and all(type(entry[key]) is int for key in ("status", "count"))
        and isinstance(entry["time"], str)
        and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", entry["time"]) is not None
    )


class ProblemLog(logging.Handler):
    """Also a handler of the log of this package: work in the background fails into that."""

    def __init__(self, path: Path | None) -> None:
        super().__init__(logging.WARNING)
        self.path = path
        self.guard = threading.Lock()
        self.entries: list[dict[str, Any]] = []
        if path is not None:
            # The desktop program ends this service whenever it sleeps.
            with suppress(OSError, ValueError):
                stored = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(stored, list):
                    self.entries = [entry for entry in stored if wellformed(entry)][-LIMIT:]

    def note(self, code: Any, place: str, status: int = 0) -> None:
        entry = {
            "time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "code": code if isinstance(code, str) and CODE.fullmatch(code) else "unnamed",
            "status": status,
            "place": place if PLACE.fullmatch(place) else "",
            "count": 1,
        }
        with self.guard:
            last = self.entries[-1] if self.entries else {}
            if all(last.get(key) == entry[key] for key in ("code", "status", "place")):
                entry["count"] = last["count"] + 1
                self.entries.pop()
            self.entries = [*self.entries, entry][-LIMIT:]
            if self.path is not None:
                # A full disk is one of the problems; it must not cause another.
                with suppress(OSError, ValueError):
                    atomic_json(self.path, self.entries)

    def emit(self, record: logging.LogRecord) -> None:
        code = getattr(record, "problem", None)
        if code is not None:
            self.note(code, "")
        elif record.exc_info and record.exc_info[1]:
            self.note("unexpected-error", origin(record.exc_info[1]))

    def listed(self) -> list[dict[str, Any]]:
        with self.guard:
            return list(self.entries)


class ProblemRecorder:
    """Notes every refusal and failure of a request on its way out."""

    def __init__(self, app: ASGIApp, log: ProblemLog) -> None:
        self.app, self.log = app, log

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status, body = 0, bytearray()

        async def watched(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif status >= 400 and len(body) < MAX_BODY:
                body.extend(message.get("body", b""))
            await send(message)

        def route() -> str:
            template = getattr(scope.get("route"), "path", None)
            return f"{scope['method']} {template}" if template else ""

        try:
            await self.app(scope, receive, watched)
        except Exception as error:
            self.log.note("unexpected-error", f"{route()} {origin(error)}".strip(), 500)
            raise
        if status >= 400:
            code = None
            with suppress(ValueError):
                answer = json.loads(body)
                code = answer.get("code") if isinstance(answer, dict) else None
            self.log.note(code, route(), status)
