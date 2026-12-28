"""When the daily copy of an installed profile is made, and what kept it from being made."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import suppress
from pathlib import Path

from .artifacts import FILES_IN_USE, REFERENCES
from .daily_copies import (
    DatabaseDamagedError,
    FolderMissingError,
    chosen_folder,
    is_due,
    make_copy,
    own_folder,
    problem_of,
    tell_problem,
)
from .installed_profile import InstalledProfile
from .persistence_types import storage_full

LOGGER = logging.getLogger(__name__)
#: After a failure, so that a full or absent disk is not asked every minute.
RETRY_SECONDS = 60 * 60


class DailyBackup:
    def __init__(self, profile: InstalledProfile) -> None:
        self.profile = profile
        self._failed: tuple[Path | None, float] | None = None
        self._logged: str | None = None
        self._stop = threading.Event()

    def run(self) -> None:
        """Make the copy of the day when it is due. A failure is kept to be shown, not raised."""
        if self._stop.is_set():
            return
        try:
            self._run()
        except OSError:
            LOGGER.exception("The state of the daily copies could not be read")

    def _run(self) -> None:
        chosen = chosen_folder(self.profile)
        # Another folder is tried at once.
        if self._failed and self._failed[0] == chosen and time.monotonic() < self._failed[1]:
            return
        folder = chosen or own_folder(self.profile)
        problem = None
        try:
            if chosen and not chosen.is_dir():
                raise FolderMissingError(str(chosen))
            if is_due(folder):
                with FILES_IN_USE:
                    make_copy(
                        self.profile.data,
                        folder,
                        identity={
                            "profileId": self.profile.identifier,
                            "dataEpoch": self.profile.epoch(),
                        },
                        references=REFERENCES,
                        stopped=self._stop.is_set,
                    )
            self._failed = None
        except Exception as error:
            # A folder that is missing costs nothing to look for each minute.
            wait = 0 if isinstance(error, FolderMissingError) else RETRY_SECONDS
            self._failed = (chosen, time.monotonic() + wait)
            problem = (
                "database-damaged"
                if isinstance(error, DatabaseDamagedError)
                else "folder-missing"
                if isinstance(error, FolderMissingError)
                else "storage-full"
                if storage_full(error)
                else "backup-failed"
            )
            if problem != self._logged:
                LOGGER.exception("The daily copy was not made")
        self._logged = problem
        # For the desktop, which shows it. On a full disk it may not be written either.
        with suppress(OSError):
            if problem != problem_of(self.profile):
                tell_problem(self.profile, problem)

    def close(self) -> None:
        """Ask a copy in progress to stop, and wait until it has."""
        self._stop.set()
        with FILES_IN_USE:
            pass
