"""When the daily copy of an installed profile is made, and what kept it from being made."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from .artifacts import FILES_IN_USE, REFERENCES
from .daily_copies import DatabaseDamagedError, is_due, make_copy
from .installed_profile import InstalledProfile
from .persistence_types import storage_full

LOGGER = logging.getLogger(__name__)
#: After a failure, so that a full or absent disk is not asked every minute.
RETRY_SECONDS = 60 * 60


class DailyBackup:
    def __init__(self, profile: InstalledProfile) -> None:
        self.profile = profile
        self.problem: str | None = None
        self._again_at = 0.0
        self._stop = threading.Event()

    @property
    def folder(self) -> Path:
        return self.profile.root / "daily"

    def run(self) -> None:
        """Make the copy of the day when it is due. A failure is kept to be shown, not raised."""
        if self._stop.is_set() or time.monotonic() < self._again_at:
            return
        try:
            if is_due(self.folder):
                with FILES_IN_USE:
                    make_copy(
                        self.profile.data,
                        self.folder,
                        identity={
                            "profileId": self.profile.identifier,
                            "dataEpoch": self.profile.epoch(),
                        },
                        references=REFERENCES,
                        stopped=self._stop.is_set,
                    )
            self.problem = None
        except Exception as error:
            self._again_at = time.monotonic() + RETRY_SECONDS
            self.problem = (
                "database-damaged"
                if isinstance(error, DatabaseDamagedError)
                else "storage-full"
                if storage_full(error)
                else "backup-failed"
            )
            LOGGER.exception("The daily copy was not made")

    def close(self) -> None:
        """Ask a copy in progress to stop, and wait until it has."""
        self._stop.set()
        with FILES_IN_USE:
            pass
