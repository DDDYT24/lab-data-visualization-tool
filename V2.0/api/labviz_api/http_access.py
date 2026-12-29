"""Who may ask for what: the cookies of a browser, its user, and the projects that are theirs.

What a route depends on lies in the state of the program, where `create_app` puts it.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Annotated, Any, cast

from fastapi import Cookie, Depends, Header, Request, Response

from .auth import AuthRepository, AuthService
from .config import Settings
from .installed_profile import cookie_suffix
from .local_projects.rows import TABLE_MODE
from .models import SourceFile
from .persistence.contracts import ProjectReader, ProjectStore
from .refusals import PreparationError

# Cookies are shared across ports on the same host. Source development must
# not replace a running V2.2 session; ordinary deployments retain their names.
COOKIE_SUFFIX = cookie_suffix()
SESSION_COOKIE = f"labviz_session{COOKIE_SUFFIX}"
GUEST_COOKIE = f"labviz_guest{COOKIE_SUFFIX}"
LOCAL_COOKIE = f"labviz_local_session{COOKIE_SUFFIX}"
LOCAL_USER_ID = "local-profile"
API_PREFIX = "/api/v1"


class ApiProblem(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        params: dict[str, str | int] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.params = params


def project_store(request: Request) -> ProjectStore:
    return cast(ProjectStore, request.app.state.project_store)


def current_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def auth_service(request: Request) -> AuthService:
    return cast(AuthService, request.app.state.auth_service)


def auth_repository(request: Request) -> AuthRepository:
    return cast(AuthRepository, request.app.state.auth_repository)


CurrentSettings = Annotated[Settings, Depends(current_settings)]
Auth = Annotated[AuthService, Depends(auth_service)]
AuthStore = Annotated[AuthRepository, Depends(auth_repository)]
GuestCookie = Annotated[str | None, Cookie(alias=GUEST_COOKIE)]
IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key")]


def optional_user(
    settings: CurrentSettings,
    auth: Auth,
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE),
    local_token: str | None = Cookie(default=None, alias=LOCAL_COOKIE),
) -> dict[str, str] | None:
    if settings.local_access_key:
        if local_token and secrets.compare_digest(local_token, settings.local_access_key):
            return {"id": LOCAL_USER_ID, "email": "labviz-local@example.com"}
        return None
    return auth.get_user(session_token)


OptionalUser = Annotated[dict[str, str] | None, Depends(optional_user)]


def required_user(user: OptionalUser) -> dict[str, str]:
    if user is None:
        raise ApiProblem(401, "authentication-required", "Sign in to save and share projects.")
    return user


RequiredUser = Annotated[dict[str, str], Depends(required_user)]


def guest_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_guest_token(existing: str | None) -> str:
    if existing and len(existing) >= 40:
        return existing
    return secrets.token_urlsafe(32)


def set_guest_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        key=GUEST_COOKIE,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def require_project(repository: ProjectReader, project_id: str) -> dict[str, Any]:
    project = repository.get_project(project_id)
    if project is None:
        raise ApiProblem(404, "project-not-found", "This project does not exist or has expired.")
    return project


def without_file(project: dict[str, Any]) -> bool:
    return SourceFile.model_validate_json(project["source_json"]).kind != "file"


def require_ready_project(repository: ProjectReader, project_id: str) -> dict[str, Any]:
    project = require_project(repository, project_id)
    job = repository.get_job_for_project(project_id)
    if job and job["stage"] == "failed":
        raise ApiProblem(
            422,
            job["error_code"] or "processing-failed",
            job["message"],
            job["error_params"],
        )
    ready = project.get("ready")
    if without_file(project):
        # Nothing is imported: the project is ready once the table it was created with is saved.
        ready = job is not None and job["stage"] == "ready"
    elif ready is None:
        ready = bool(
            project["preview_json"]
            and project["quality_json"]
            and project.get("dataset_version_id")
        )
    if not ready:
        raise ApiProblem(409, "processing-not-ready", "The uploaded file is still being processed.")
    return project


def require_project_access(
    repository: ProjectReader,
    project_id: str,
    user: dict[str, str] | None,
    guest_token: str | None,
    *,
    ready: bool = False,
) -> dict[str, Any]:
    project = (
        require_ready_project(repository, project_id)
        if ready
        else require_project(repository, project_id)
    )
    if project["storage_mode"] == "local":
        if user is None or user["id"] != project["owner_user_id"]:
            raise ApiProblem(403, "project-access-denied", "This local project is unavailable.")
        return project
    if project["storage_mode"] not in {"saved-cloud", TABLE_MODE}:
        stored_digest = project.get("guest_token_digest")
        if (
            not guest_token
            or not stored_digest
            or not secrets.compare_digest(stored_digest, guest_digest(guest_token))
        ):
            raise ApiProblem(
                403,
                "project-access-denied",
                "This temporary project belongs to another browser session.",
            )
        return project
    if user is None:
        raise ApiProblem(401, "authentication-required", "Sign in to open this saved project.")
    if project["owner_user_id"] != user["id"]:
        raise ApiProblem(403, "project-access-denied", "This project belongs to another user.")
    return project


def require_imported_project(
    repository: ProjectReader,
    project_id: str,
    user: dict[str, str] | None,
    guest_token: str | None,
) -> dict[str, Any]:
    """The project, for what reads its imported file: the quick plot and all that belongs to it."""
    project = require_project_access(repository, project_id, user, guest_token, ready=True)
    if without_file(project):
        raise PreparationError("project-without-file", "This project has no imported file.")
    return project
