"""What the program does beside answering: starting, looking after its data, and closing."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .artifacts import local_artifact_store
from .config import Settings
from .daily_backup import DailyBackup
from .installed_profile import InstalledProfile, ProfileLock
from .local_schema import give_back_space
from .persistence.contracts import StoreUpkeep
from .persistence_types import storage_full
from .problem_log import ProblemLog

LOGGER = logging.getLogger(__name__)


def upkeep(
    settings: Settings,
    store: StoreUpkeep,
    database: Path,
    installed: InstalledProfile | None,
    installed_guard: ProfileLock | None,
    problems: ProblemLog,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The life of the program around its answers, for FastAPI to run."""
    daily_backup = DailyBackup(installed) if installed else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        if settings.persistence_backend == "postgresql":
            # PostgreSQL maintenance is owned by the independently leased worker CLI.
            # FastAPI replicas must not race an unfenced lifespan cleanup loop.
            yield
            return
        package_log = logging.getLogger(__package__)
        package_log.addHandler(problems)
        # Nobody else works on an installed profile, whose lock is held here: what a kill left
        # as running is over, and would keep the desktop program from sleeping and closing.
        if installed is not None:
            local_artifact_store(installed.data / "labviz.db").remove_unfinished()
        try:
            store.recover_stale_jobs(*([0] if installed is not None else []))
        except sqlite3.Error as exc:
            # The projects open on a full disk too.
            if not storage_full(exc):
                raise
        figures = app.state.research.figures

        def start_figures() -> None:
            try:
                if figures is not None:
                    figures.jobs.start()
            except sqlite3.Error as exc:
                if not storage_full(exc):
                    raise

        await asyncio.to_thread(start_figures)

        def operation() -> Any:
            activity = getattr(app.state, "desktop_activity", None)
            return activity.operation() if activity is not None else nullcontext(True)

        async def give_back() -> None:
            # One operation for each step, so that the program can close or sleep in between.
            more = True
            while more:
                with operation() as admitted:
                    more = admitted and await asyncio.to_thread(give_back_space, database)
                await asyncio.sleep(0.1)

        async def maintain_temporary_data() -> None:
            while True:
                await asyncio.sleep(60)
                try:
                    with operation() as admitted:
                        if admitted:
                            await asyncio.to_thread(store.cleanup_expired)
                            await asyncio.to_thread(store.recover_stale_jobs)
                            await asyncio.to_thread(start_figures)
                    await give_back()
                except Exception:
                    LOGGER.exception("Local maintenance failed this cycle")
                if daily_backup is not None:
                    # Apart from the steps above: what stops them may be the damage it tells of.
                    # No operation: the program may close meanwhile, and the copy then stops.
                    await asyncio.to_thread(daily_backup.run)

        maintenance = asyncio.create_task(maintain_temporary_data())
        try:
            yield
        finally:
            if daily_backup is not None:
                await asyncio.to_thread(daily_backup.close)
            maintenance.cancel()
            with suppress(asyncio.CancelledError):
                await maintenance
            if figures is not None:
                await asyncio.to_thread(figures.jobs.close)
            await asyncio.to_thread(app.state.research.exports.close)
            package_log.removeHandler(problems)
            if installed_guard is not None:
                installed_guard.close()

    return lifespan
