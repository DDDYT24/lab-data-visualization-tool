"""All that the desktop runtime may use of this package: the data of an installed profile.

Setup and the window's process run it without the packages of the service, so it and what it
imports need the standard library only. `desktop/tests/test_one_door.py` holds both rules and the
list of files that Setup carries.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .daily_copies import (
    DatabaseDamagedError,
    IncompleteCopyError,
    check_opens,
    choose_folder,
    chosen_folder,
    copies_of,
    own_folder,
    problem_of,
    tell_problem,
)
from .installed_lifecycle import (
    copy_data,
    go_back_to_copy,
    readonly_source_guard,
    recover_profile,
    replace_active,
    restore_new,
    verify_installed,
)
from .installed_profile import APP_ID, DATA_EPOCH, InstalledProfile, unlinked
from .source_data import safe_files

__all__ = [
    "APP_ID",
    "DATA_EPOCH",
    "InstalledProfile",
    "backed_up",
    "go_back_to_copy",
    "DatabaseDamagedError",
    "IncompleteCopyError",
    "check_opens",
    "choose_folder",
    "chosen_folder",
    "copies_of",
    "own_folder",
    "problem_of",
    "tell_problem",
    "recover_profile",
    "replace_active",
    "restore_new",
    "safe_files",
    "unlinked",
    "verify_installed",
]


@contextmanager
def backed_up(profile: InstalledProfile, destination: Path) -> Iterator[None]:
    """Copy and check the data of a stopped profile; nobody writes to it until the block ends."""
    with profile.lock(), readonly_source_guard(profile.data):
        copy_data(profile, destination)
        yield
