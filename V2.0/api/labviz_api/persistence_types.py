"""Small value objects shared by both reference and migrated persistence paths."""

from __future__ import annotations

import errno
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectCreation:
    """The authoritative project/job identity returned by an upload attempt."""

    project_id: str
    job_id: str
    replayed: bool


#: What a write is told beside the code `storage-full`, for which the browser has the words.
#: Left free for what else the program writes at the same time.
SPARE_BYTES = 50_000_000
STORAGE_FULL_MESSAGE = "There is no room left on the disk. Free some space and try again."


def require_room(folder: Path, needed: int) -> None:
    """Refuse a large write before it starts, with the error a full disk gives in the middle."""
    if shutil.disk_usage(folder).free < needed + SPARE_BYTES:
        raise OSError(errno.ENOSPC, STORAGE_FULL_MESSAGE, str(folder))


def storage_full(error: BaseException | None) -> bool:
    """Whether an error, or what led to it, is that the disk has no room left."""
    seen: set[int] = set()
    # A chain can lead back to an error already in it.
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and (
            error.errno in (errno.ENOSPC, errno.EDQUOT)
            # Windows: ERROR_HANDLE_DISK_FULL has no errno of its own.
            or getattr(error, "winerror", None) == 39
        ):
            return True
        if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False
