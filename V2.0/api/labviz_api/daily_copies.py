"""A copy of the saved work once a day, the last seven of them, made while the program is used.

    objects/<two>/<digest>       files, shared by all copies, so what did not change lies there once
    copies/<number>/labviz.db    the database as it was
    copies/<number>/copy.json    what the copy holds; written last, it makes the folder a copy

Numbers go up, so a clock that is set back does not change which copy is the newest. The desktop
goes back to a copy without the packages of the service: standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from .installed_profile import DATA_EPOCH, InstalledProfile, atomic_json, unlinked
from .persistence_types import require_room
from .source_data import check_database, file_sha

FORMAT = "labviz-daily-copy-v1"
#: In the folder of the profile: where the copies go, and what kept the last one from being made.
CHOSEN = "daily-folder.json"
PROBLEM = "daily-problem.json"
KEPT = 7
DAY = 24 * 60 * 60


class DatabaseDamagedError(Exception):
    """The database fails SQLite's own check. No copy of it is kept; the older ones are."""


class FolderMissingError(Exception):
    """The folder chosen for the copies is not there, such as a disk that is not connected."""


def _told(path: Path, key: str) -> str | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    value = value.get(key) if isinstance(value, dict) else None
    return value if isinstance(value, str) else None


def chosen_folder(profile: InstalledProfile) -> Path | None:
    """The folder the user chose for the copies; None for the one inside the profile."""
    chosen = _told(profile.root / CHOSEN, "folder")
    return Path(chosen) if chosen else None


def own_folder(profile: InstalledProfile) -> Path:
    return profile.root / "daily"


def choose_folder(profile: InstalledProfile, parent: Path | None) -> None:
    """Keep the next copies below another folder, in one of their own that nobody else uses."""
    if parent is None:
        (profile.root / CHOSEN).unlink(missing_ok=True)
        return
    parent = unlinked(parent)
    if not parent.is_dir() or parent.is_relative_to(profile.root):
        raise ValueError("Choose a folder outside the data of LabViz.")
    folder = parent / "LabViz copies" / profile.identifier
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(profile.root / CHOSEN, {"folder": str(folder)})


def problem_of(profile: InstalledProfile) -> str | None:
    return _told(profile.root / PROBLEM, "problem")


def tell_problem(profile: InstalledProfile, problem: str | None) -> None:
    if problem is None:
        (profile.root / PROBLEM).unlink(missing_ok=True)
    else:
        atomic_json(profile.root / PROBLEM, {"problem": problem})


def copies_of(profile: InstalledProfile) -> list[dict[str, Any]]:
    """The copies of a profile, newest first; those of the chosen folder before the others."""
    chosen = chosen_folder(profile)
    folders = [("chosen", chosen)] if chosen else []
    return [
        {**copy, "id": f"{place}-{copy['number']}", "folder": folder}
        for place, folder in [*folders, ("own", own_folder(profile))]
        for copy in list_copies(folder)
        if copy["profileId"] == profile.identifier and copy["dataEpoch"] <= DATA_EPOCH
    ]


def check_opens(database: Path) -> None:
    """Raise DatabaseDamagedError when the content is damaged, not when it cannot be read now."""
    try:
        check_database(database)
    except sqlite3.OperationalError:
        raise  # A full disk or a busy file says nothing about the content.
    except (sqlite3.DatabaseError, ValueError) as error:
        raise DatabaseDamagedError(str(error)) from error


def list_copies(folder: Path) -> list[dict[str, Any]]:
    """The copies in a folder, newest first."""
    found = []
    for path in sorted((folder / "copies").glob("[0-9]*"), reverse=True):
        try:
            record = json.loads((path / "copy.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            continue  # Cut off while it was written or deleted.
        if isinstance(record, dict) and record.get("format") == FORMAT:
            found.append({**record, "number": int(path.name)})
    return found


def is_due(folder: Path, now: float | None = None) -> bool:
    """Whether the newest copy is a day away, also when the clock was set back since."""
    newest = next(iter(list_copies(folder)), None)
    return newest is None or abs((now or time.time()) - newest["checkedUtcSeconds"]) >= DAY


def make_copy(
    data: Path,
    folder: Path,
    *,
    identity: dict[str, Any],
    references: Iterable[tuple[str, str]],
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any] | None:
    """Copy the database and the files it names; None when the program is closing.

    Others may read and write meanwhile, but nothing may delete files until this returns.
    """
    unlinked(folder)
    (folder / "objects").mkdir(parents=True, exist_ok=True)
    (folder / "copies").mkdir(exist_ok=True)
    _remove_unfinished(folder)
    copies = list_copies(folder)
    number = 1 + max((int(path.name) for path in (folder / "copies").glob("[0-9]*")), default=0)
    target = folder / "copies" / f"{number:08d}"
    target.mkdir()
    try:
        _copy_database(data / "labviz.db", target / "labviz.db")
        named = _named(target / "labviz.db", references)
        missing = _copy_objects(data / "objects", folder / "objects", named, stopped)
        if missing is None:
            shutil.rmtree(target)
            return None
        now = time.time()
        record = {
            "format": FORMAT,
            **identity,
            "createdUtcSeconds": now,
            "checkedUtcSeconds": now,
            "databaseSha256": file_sha(target / "labviz.db"),
            "objects": named,
            "missing": missing,
        }
        if copies and copies[0]["databaseSha256"] == record["databaseSha256"]:
            # Nothing was changed since: the seven copies stay seven different states.
            shutil.rmtree(target)
            number = copies[0]["number"]
            record["createdUtcSeconds"] = copies[0]["createdUtcSeconds"]
        atomic_json(folder / "copies" / f"{number:08d}" / "copy.json", record)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    _prune(folder)
    return {**record, "number": number}


def unpack_copy(folder: Path, record: dict[str, Any], destination: Path) -> None:
    """The database and the files of a copy, laid out as the data of a profile."""
    database = folder / "copies" / f"{record['number']:08d}" / "labviz.db"
    present = [
        (digest, path)
        for digest in record["objects"]
        if (path := _object(folder / "objects", digest)).is_file()
    ]
    needed = database.stat().st_size + sum(path.stat().st_size for _, path in present)
    # Once here, and once more where the exchange prepares it.
    require_room(destination.parent, 2 * needed)
    destination.mkdir()
    shutil.copy2(database, destination / "labviz.db")
    if file_sha(destination / "labviz.db") != record["databaseSha256"]:
        raise ValueError("This copy is damaged.")
    for digest, path in present:
        target = destination / "objects/artifacts" / digest[:2] / digest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _copy_database(source: Path, target: Path) -> None:
    with closing(sqlite3.connect(source, timeout=30)) as connection:
        pages = connection.execute("PRAGMA page_count").fetchone()[0]
        size = connection.execute("PRAGMA page_size").fetchone()[0]
        require_room(target.parent, pages * size)
        try:
            with closing(sqlite3.connect(target)) as copy:
                # In one step: a reader holds no writer up, while a copy in several steps begins
                # anew whenever somebody writes in between.
                connection.backup(copy)
                copy.execute("PRAGMA journal_mode = DELETE")
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError as error:
            raise DatabaseDamagedError(str(error)) from error
        check_opens(target)


def _named(database: Path, references: Iterable[tuple[str, str]]) -> list[str]:
    with closing(sqlite3.connect(database)) as connection:
        return sorted(
            {
                digest
                for table, column in references
                for (digest,) in connection.execute(
                    f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL"
                )
            }
        )


def _object(objects: Path, digest: str) -> Path:
    return objects / digest[:2] / digest


def _copy_objects(
    source: Path, objects: Path, named: list[str], stopped: Callable[[], bool]
) -> list[str] | None:
    """The digests whose file is nowhere whole; None when stopped before the end."""
    wanted = []
    for digest in named:
        if stopped():
            return None
        kept, own = _object(objects, digest), source / "artifacts" / digest[:2] / digest
        # Hashed each day: a file that the disk of the copies damaged is copied again.
        if not _is_whole(kept, digest):
            wanted.append((digest, own))
        elif not own.is_file():
            # Lost from the saved work, which nobody can have wanted: the copy gives it back.
            own.parent.mkdir(parents=True, exist_ok=True)
            unfinished = own.with_name(f".labviz-upload-{digest}")
            shutil.copy2(kept, unfinished)
            os.replace(unfinished, own)
    present = [(digest, path) for digest, path in wanted if path.is_file()]
    require_room(objects, sum(path.stat().st_size for _, path in present))
    missing = {digest for digest, _ in wanted}
    for digest, path in present:
        if stopped():
            return None
        target = _object(objects, digest)
        target.parent.mkdir(exist_ok=True)
        unfinished = target.with_suffix(".new")
        with path.open("rb") as incoming, unfinished.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if _is_whole(unfinished, digest):
            os.replace(unfinished, target)
            missing.discard(digest)
        else:
            unfinished.unlink()
    return sorted(missing)


def _is_whole(path: Path, digest: str) -> bool:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest
    except FileNotFoundError:
        return False


def _remove_unfinished(folder: Path) -> None:
    for path in (folder / "copies").glob("[0-9]*"):
        if not (path / "copy.json").is_file():
            shutil.rmtree(unlinked(path))
    for path in (folder / "objects").glob("*/*.new"):
        path.unlink()


def _prune(folder: Path) -> None:
    """Keep the last seven whole copies, and newer ones that miss a file."""
    copies = list_copies(folder)
    whole = [copy["number"] for copy in copies if not copy["missing"]][:KEPT]
    oldest = whole[-1] if whole else 0
    kept = [
        copy
        for place, copy in enumerate(copies)
        if copy["number"] in whole or (copy["number"] > oldest and place < KEPT)
    ]
    numbers = {copy["number"] for copy in kept}
    for copy in copies:
        if copy["number"] not in numbers:
            path = folder / "copies" / f"{copy['number']:08d}"
            (path / "copy.json").unlink()
            shutil.rmtree(path)
    needed = {digest for copy in kept for digest in copy["objects"]}
    for path in (folder / "objects").glob("*/*"):
        if path.name not in needed:
            path.unlink()
