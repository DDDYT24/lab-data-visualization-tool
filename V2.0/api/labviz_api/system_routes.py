"""Whether the program is up, the session of the desktop, and what a problem report says."""

from __future__ import annotations

import os
import secrets
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response

from .http_access import API_PREFIX, LOCAL_COOKIE, ApiProblem, CurrentSettings, project_store
from .installed_profile import APP_ID
from .models import HealthResponse
from .persistence.contracts import StoreUpkeep
from .problem_log import system

router = APIRouter()
Store = Annotated[StoreUpkeep, Depends(project_store)]


@router.get("/health", response_model=HealthResponse)
@router.get(f"{API_PREFIX}/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@router.get(f"{API_PREFIX}/ready", response_model=HealthResponse)
def readiness(repository: Store) -> HealthResponse:
    readiness_error = repository.readiness_error()
    if readiness_error == "database-unavailable":
        raise ApiProblem(503, "database-unavailable", "The database is not ready.")
    if readiness_error == "object-storage-unavailable":
        raise ApiProblem(
            503,
            "object-storage-unavailable",
            "The object storage provider is not ready.",
        )
    return HealthResponse()


@router.post(f"{API_PREFIX}/local/session")
def start_local_session(
    response: Response,
    settings: CurrentSettings,
    local_key: str | None = Header(default=None, alias="X-LabViz-Local-Key"),
) -> dict[str, bool]:
    key = settings.local_access_key
    if not key or not local_key or not secrets.compare_digest(local_key, key):
        raise ApiProblem(403, "local-access-denied", "The local launch credential is invalid.")
    response.set_cookie(
        key=LOCAL_COOKIE,
        value=key,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        path="/",
    )
    return {"ready": True}


@router.get(f"{API_PREFIX}/local/instance")
def installed_instance(
    request: Request,
    settings: CurrentSettings,
    local_key: str | None = Header(default=None, alias="X-LabViz-Local-Key"),
) -> dict[str, Any]:
    installed = request.app.state.installed
    if (
        not installed
        or not local_key
        or not secrets.compare_digest(local_key, settings.local_access_key or "")
    ):
        raise ApiProblem(403, "local-access-denied", "The local launch credential is invalid.")
    return {"appId": APP_ID, "profileId": installed.identifier, "pid": os.getpid()}


@router.get(f"{API_PREFIX}/diagnostics")
def diagnostics(request: Request, settings: CurrentSettings) -> dict[str, Any]:
    """What a problem report says of this computer and of the last failures."""
    if settings.persistence_backend != "sqlite":
        # A shared server would tell one user of the failures of others.
        raise ApiProblem(501, "research-local-only", "Only a local LabViz lists its failures.")
    return {"system": system(), "problems": request.app.state.problems.listed()}
