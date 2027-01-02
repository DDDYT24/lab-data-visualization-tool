"""Projects without an imported file: a typed table, and the examples."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .config import Settings
from .http_access import (
    API_PREFIX,
    LOCAL_USER_ID,
    CurrentSettings,
    GuestCookie,
    IdempotencyKey,
    OptionalUser,
    guest_digest,
    new_guest_token,
    project_store,
    require_project,
    set_guest_cookie,
)
from .http_answers import model_json, project_session
from .local_projects.rows import error_text
from .models import ExampleProjectList, ProjectSession, SourceFile
from .persistence.contracts import NewProjects
from .persistence.sqlite import SqliteProjectStore
from .refusals import PreparationError
from .research_tables import read_pasted
from .research_work import Work
from .table_projects import (
    EXAMPLE_SOURCE,
    TABLE_SOURCE,
    UNTITLED,
    NewExampleProject,
    NewTableProject,
    build_example,
    example_title,
    list_examples,
    save_table,
    table_source,
    title_of,
)

LOGGER = logging.getLogger(__name__)
router = APIRouter()
Store = Annotated[NewProjects, Depends(project_store)]


def start_project(
    repository: NewProjects,
    settings: Settings,
    response: Response,
    user: dict[str, str] | None,
    guest_cookie: str | None,
    idempotency_key: str | None,
    *,
    project_id: str,
    title: str,
    source: SourceFile,
    request: BaseModel | str,
    build: Callable[[Callable[[float], None]], tuple[str, dict[str, str | int]] | None],
    background_tasks: BackgroundTasks | None = None,
) -> ProjectSession:
    """Create a project without an imported file and fill it. A failure leaves no project.

    What `build` gives back is a notice: a code with its values, kept by the finished job.

    With `background_tasks` it is filled after the answer, and its job tells how far it is.
    """
    guest_token = new_guest_token(guest_cookie)
    set_guest_cookie(response, guest_token, settings)
    document = request if isinstance(request, str) else request.model_dump_json()
    digest = hashlib.sha256(document.encode()).hexdigest()
    creation = repository.create_project(
        project_id=project_id,
        job_id=uuid4().hex,
        title=title,
        source=model_json(source),
        source_sha256=digest,
        guest_token_digest=guest_digest(guest_token),
        owner_user_id=user["id"] if user else None,
        idempotency_key=idempotency_key,
        request_sha256=digest,
    )

    def progress(percent: float) -> None:
        repository.update_job(
            creation.job_id, stage="profiling", progress=percent, message="Drawing the charts."
        )

    def fill() -> None:
        code, params = build(progress) or (None, None)
        job_id, message = creation.job_id, "Your table is ready."
        if settings.local_access_key:
            assert isinstance(repository, SqliteProjectStore)
            repository.save_local_project(
                project_id, LOCAL_USER_ID, ready=(job_id, message, error_text(code, params))
            )
        else:
            repository.update_job(
                job_id,
                stage="ready",
                progress=100,
                message=message,
                error_code=code,
                error_params=params,
            )

    def fill_later() -> None:
        # What is not finished stays temporary: no list shows it, and it expires.
        try:
            fill()
        except PreparationError as error:
            LOGGER.warning("A project was refused: %s", error.code, extra={"problem": error.code})
            failed(error.code, str(error))
        except Exception:
            LOGGER.exception("Project %s could not be filled", project_id)
            code = "project-failed"
            failed(code, "LabViz could not make this project.")

    def failed(code: str, message: str) -> None:
        repository.update_job(
            creation.job_id, stage="failed", progress=100, message=message, error_code=code
        )

    if creation.replayed:
        pass
    elif background_tasks is not None:
        background_tasks.add_task(fill_later)
    else:
        try:
            fill()
        except Exception:
            repository.delete_project(
                project_id,
                owner_user_id=user["id"] if user else "",
                guest_token_digest=guest_digest(guest_token),
            )
            raise
    return project_session(repository, require_project(repository, creation.project_id))


@router.post(
    f"{API_PREFIX}/projects/table",
    response_model=ProjectSession,
    status_code=201,
    responses={422: {"description": "The table cannot be read; nothing is created."}},
)
def create_table_project(
    body: NewTableProject,
    response: Response,
    user: OptionalUser,
    repository: Store,
    research: Work,
    settings: CurrentSettings,
    idempotency_key: IdempotencyKey = None,
    guest_cookie: GuestCookie = None,
) -> ProjectSession | JSONResponse:
    """A project that holds the given table, or an empty one to type into."""
    store = research.available()
    project_id = uuid4().hex
    read = read_pasted(body.table, project_id) if body.table else None
    if read and read["refusal"]:
        return JSONResponse(status_code=422, content=read["refusal"])

    def build(_progress: Callable[[float], None]) -> None:
        if read:
            with research.turn():
                batch = (body.batch_label or "").strip() or None
                save_table(store, project_id, table_source(read), batch)

    return start_project(
        repository,
        settings,
        response,
        user,
        guest_cookie,
        idempotency_key,
        project_id=project_id,
        title=body.title.strip()
        or (read and body.table and title_of(read["cells"][0], body.table.table_type))
        or getattr(UNTITLED, body.locale),
        source=SourceFile(
            name=body.file_name or getattr(TABLE_SOURCE, body.locale),
            kind="table",
            size=0,
            media_type="text/tab-separated-values",
        ),
        request=body,
        build=build,
    )


@router.get(f"{API_PREFIX}/examples", response_model=ExampleProjectList)
def list_example_projects() -> ExampleProjectList:
    return ExampleProjectList(examples=list_examples())


@router.post(
    f"{API_PREFIX}/examples/{{slug}}/projects",
    response_model=ProjectSession,
    status_code=201,
)
def create_example_project(
    slug: str,
    body: NewExampleProject,
    background_tasks: BackgroundTasks,
    response: Response,
    user: OptionalUser,
    repository: Store,
    research: Work,
    settings: CurrentSettings,
    idempotency_key: IdempotencyKey = None,
    guest_cookie: GuestCookie = None,
) -> ProjectSession:
    """A project with an example's tables, charts and figure. Its job tells when it is ready."""
    store = research.available()
    figures = research.available_figures()
    title = example_title(slug, body.locale)
    project_id = uuid4().hex

    def build(progress: Callable[[float], None]) -> None:
        # One of the two places for the whole example, but the lock for one chart at a time:
        # a table pasted in another window is saved between two of them.
        with research.place():
            figure = build_example(
                store,
                project_id,
                slug,
                body.locale,
                figures.evict,
                progress,
                research.execution,
            )
        if figure is not None:
            figures.jobs.save(project_id, figure)

    return start_project(
        repository,
        settings,
        response,
        user,
        guest_cookie,
        idempotency_key,
        project_id=project_id,
        title=title,
        source=SourceFile(
            name=getattr(EXAMPLE_SOURCE, body.locale),
            kind="example",
            size=0,
            media_type="text/tab-separated-values",
        ),
        request=f"{slug}:{body.locale}",
        build=build,
        background_tasks=background_tasks,
    )
