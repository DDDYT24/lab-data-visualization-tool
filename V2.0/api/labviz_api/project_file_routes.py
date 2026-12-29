"""A project saved as one file, and such a file opened as a new project."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Annotated, Any
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Response, UploadFile

from .http_access import (
    API_PREFIX,
    CurrentSettings,
    GuestCookie,
    IdempotencyKey,
    OptionalUser,
    project_store,
)
from .models import ProjectSession, SourceFile
from .persistence.contracts import NewProjects
from .project_file import (
    SUFFIX,
    Differences,
    LeftOut,
    left_out,
    open_project,
    read_project,
    write_project,
)
from .reproduction_bundle import MAX_FILE
from .research_work import Work, research_access
from .table_project_routes import start_project

router = APIRouter()
Store = Annotated[NewProjects, Depends(project_store)]
UPLOAD = File()
#: So many charts are named in the notice; the rest are counted.
NAMED = 5


@router.get(
    f"{API_PREFIX}/projects/{{project_id}}/file",
    dependencies=[Depends(research_access)],
    response_class=Response,
)
def save_project_file(project_id: str, work: Work) -> Response:
    with work.place():
        title, payload = write_project(work.available(), project_id)
    name = "".join(" " if sign in '\\/:*?"<>|' or sign < " " else sign for sign in title).strip()
    return Response(
        payload,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": (
                f"attachment; filename=\"project{SUFFIX}\"; filename*=UTF-8''"
                f"{quote(name[:120] or 'project')}{SUFFIX}"
            ),
        },
    )


@router.get(
    f"{API_PREFIX}/projects/{{project_id}}/file/left-out",
    dependencies=[Depends(research_access)],
)
def project_file_left_out(project_id: str, work: Work) -> LeftOut:
    """What the file of a project would not hold."""
    return left_out(work.available(), project_id)


@router.post(f"{API_PREFIX}/projects/file", response_model=ProjectSession, status_code=201)
def open_project_file(
    background_tasks: BackgroundTasks,
    response: Response,
    user: OptionalUser,
    repository: Store,
    work: Work,
    settings: CurrentSettings,
    file: UploadFile = UPLOAD,
    idempotency_key: IdempotencyKey = None,
    guest_cookie: GuestCookie = None,
) -> ProjectSession:
    """A new project from a file. Its job tells when it is ready, and what is not as in the file."""
    store = work.available()
    payload = file.file.read(MAX_FILE + 1)
    read = read_project(payload)
    project_id = uuid4().hex

    def build(progress: Callable[[float], None]) -> tuple[str, dict[str, str | int]] | None:
        with work.opening(lambda: progress(0)):
            return notice(
                open_project(
                    store,
                    project_id,
                    read,
                    progress,
                    work.execution,
                    work.apart,
                )
            )

    return start_project(
        repository,
        settings,
        response,
        user,
        guest_cookie,
        idempotency_key,
        project_id=project_id,
        title=" ".join(read.contents.title.replace("\0", "").splitlines()).strip()[:200].strip()
        or "LabViz",
        source=SourceFile(
            name=(file.filename or f"project{SUFFIX}")[-255:],
            kind="table",
            size=len(payload),
            media_type="application/octet-stream",
        ),
        request=hashlib.sha256(payload).hexdigest(),
        build=build,
        background_tasks=background_tasks,
    )


def notice(found: Differences) -> tuple[str, dict[str, Any]] | None:
    if not (found.changed or found.missing):
        return None
    return "project-file-differs", {
        "changed": len(found.changed),
        "changedNames": ", ".join(found.changed[:NAMED]),
        "missing": len(found.missing),
        "missingNames": ", ".join(found.missing[:NAMED]),
    }
