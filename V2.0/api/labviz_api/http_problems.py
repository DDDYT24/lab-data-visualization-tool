"""How an error becomes an answer: a status, a code, and a sentence."""

from __future__ import annotations

import sqlite3

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .auth import AuthError
from .http_access import ApiProblem
from .persistence.exceptions import (
    PersistenceConflict,
    PersistenceError,
    PersistenceNotFound,
    PersistenceUnavailable,
)
from .persistence_types import STORAGE_FULL_MESSAGE, storage_full
from .refusals import PreparationError


def add_problem_handlers(app: FastAPI) -> None:
    @app.exception_handler(PreparationError)
    async def research_error(_request: Request, error: PreparationError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content=error.body())

    @app.exception_handler(ApiProblem)
    async def api_problem_handler(_request: Request, exc: ApiProblem) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message}
            | ({"params": exc.params} if exc.params else {}),
        )

    @app.exception_handler(AuthError)
    async def auth_error_handler(_request: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": str(exc)},
        )

    @app.exception_handler(PersistenceError)
    async def persistence_error_handler(_request: Request, exc: PersistenceError) -> JSONResponse:
        if storage_full(exc):
            return await storage_full_handler(_request, exc)
        if isinstance(exc, PersistenceNotFound):
            status_code = 404
        elif isinstance(exc, PersistenceConflict):
            status_code = 409
        elif isinstance(exc, PersistenceUnavailable):
            status_code = 503
        else:
            status_code = 500
        return JSONResponse(
            status_code=status_code,
            content={"code": exc.code, "message": str(exc)},
        )

    # A full disk stops any write: of the database, of a file, or of an upload being received,
    # which FastAPI wraps. Nothing of the write is kept, and it can be asked for again.
    @app.exception_handler(OSError)
    @app.exception_handler(sqlite3.Error)
    async def storage_full_handler(_request: Request, exc: Exception) -> JSONResponse:
        if not storage_full(exc):
            raise exc
        return JSONResponse(
            status_code=507, content={"code": "storage-full", "message": STORAGE_FULL_MESSAGE}
        )

    @app.exception_handler(HTTPException)
    async def http_exception_or_full_storage(request: Request, exc: HTTPException) -> Response:
        if storage_full(exc):
            return await storage_full_handler(request, exc)
        return await http_exception_handler(request, exc)

    @app.exception_handler(UnicodeEncodeError)
    async def half_character_handler(_request: Request, exc: UnicodeEncodeError) -> JSONResponse:
        # JSON can carry half of a character outside the basic plane, as a cut emoji leaves in a
        # spreadsheet cell. No text that holds one can be stored or drawn.
        if exc.reason != "surrogates not allowed":
            raise exc
        return JSONResponse(
            status_code=422,
            content={"code": "invalid-text", "message": "The text holds half of a character."},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else None
        refused = first.get("ctx", {}).get("error") if first else None
        if isinstance(refused, PreparationError):
            return JSONResponse(status_code=refused.status, content=refused.body())
        message = (
            first.get("msg", "The request is invalid.") if first else "The request is invalid."
        )
        return JSONResponse(
            status_code=422,
            content={"code": "validation-error", "message": message},
        )
