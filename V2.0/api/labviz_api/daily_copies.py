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
import re
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from .installed_profile import DATA_EPOCH, InstalledProfile, atomic_json, unlinked
from .persistence_types import require_room, storage_full
from .source_data import check_database

FORMAT = "labviz-daily-copy-v1"
#: In the folder of the profile: where the copies go, and what kept the last one from being made.
CHOSEN = "daily-folder.json"
PROBLEM = "daily-problem.json"
KEPT = 7
#: Pages of the database between two looks at whether the program is closing.
STEP_PAGES = 1000
NUMBER = re.compile(r"[0-9]{8}")
DIGEST = re.compile(r"[0-9a-f]{64}")
#: The name the object store gives to what it has not finished; a start removes those.
UNFINISHED = ".labviz-upload-"
DAY = 24 * 60 * 60


class DatabaseDamagedError(Exception):
    """The database fails SQLite's own check. No copy of it is kept; the older ones are."""


class IncompleteCopyError(Exception):
    """Files of the copy are nowhere whole. Asked once more before it takes the place of work."""

    code = "copy-incomplete"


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


def check_opens(database: Path, stopped: Callable[[], bool] = lambda: False) -> None:
    """Raise DatabaseDamagedError when the content is damaged or the disk cannot give it back."""
    try:
        check_database(database, stopped)
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode & 0xFF == sqlite3.SQLITE_IOERR:
            raise DatabaseDamagedError(str(error)) from error
        raise  # A busy or locked file says nothing about the content.
    except (sqlite3.DatabaseError, ValueError) as error:
        raise DatabaseDamagedError(str(error)) from error


def _folders(folder: Path) -> list[Path]:
    """The folders of copies, newest first. Whatever else lies there is not ours."""
    found = (path for path in (folder / "copies").glob("*") if NUMBER.fullmatch(path.name))
    return sorted(found, reverse=True)


def _record(path: Path) -> dict[str, Any] | None:
    """What a copy says of itself; None when that cannot be trusted.

    The folder may be one that others write to, and the names in it become paths.
    """
    try:
        record = json.loads((path / "copy.json").read_text(encoding="utf-8"))
        times = (record["createdUtcSeconds"], record["checkedUtcSeconds"])
        digests = (record["databaseSha256"], *record["objects"], *record["missing"])
        if (
            record["format"] == FORMAT
            and isinstance(record["profileId"], str)
            and type(record["dataEpoch"]) is int
            and all(type(value) in (int, float) and 0 <= value < 1e11 for value in times)
            and all(isinstance(value, str) and DIGEST.fullmatch(value) for value in digests)
        ):
            return {**record, "number": int(path.name)}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def list_copies(folder: Path) -> list[dict[str, Any]]:
    """The copies in a folder, newest first."""
    return [record for path in _folders(folder) if (record := _record(path))]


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
    number = 1 + max((int(path.name) for path in _folders(folder)), default=0)
    target = folder / "copies" / f"{number:08d}"
    target.mkdir()
    try:
        _copy_database(data / "labviz.db", target / "labviz.db", stopped)
        named = _named(target / "labviz.db", references)
        missing = _copy_objects(data / "objects", folder / "objects", named, stopped)
        now = time.time()
        record = {
            "format": FORMAT,
            **identity,
            "createdUtcSeconds": now,
            "checkedUtcSeconds": now,
            "databaseSha256": _digest(target / "labviz.db", stopped),
            "objects": named,
            "missing": missing,
        }
        if copies and copies[0]["databaseSha256"] == record["databaseSha256"]:
            # Nothing was changed since: the seven copies stay seven different states.
            shutil.rmtree(target)
            number = copies[0]["number"]
            record["createdUtcSeconds"] = copies[0]["createdUtcSeconds"]
        atomic_json(folder / "copies" / f"{number:08d}" / "copy.json", record)
    except BaseException as error:
        shutil.rmtree(target, ignore_errors=True)
        if isinstance(error, Exception) and stopped():
            return None
        raise
    _prune(folder)
    return {**record, "number": number}


def unpack_copy(
    folder: Path, record: dict[str, Any], destination: Path, present: Path
) -> list[str]:
    """Lay a copy out as the data of a profile; the digests whose file is nowhere whole.

    A file that is lost or damaged in the copy is taken from the present objects.
    """
    database = folder / "copies" / f"{record['number']:08d}" / "labviz.db"
    places = {
        digest: (_object(folder / "objects", digest), _object(present / "artifacts", digest))
        for digest in record["objects"]
    }
    needed = database.stat().st_size + sum(max(map(_size, both)) for both in places.values())
    # Once here, and once more where the exchange prepares it.
    require_room(destination.parent, 2 * needed)
    (destination / "objects").mkdir(parents=True)
    if not _write_whole(database, destination / "labviz.db", record["databaseSha256"]):
        raise ValueError("This copy is damaged.")
    lost = []
    for digest, both in places.items():
        target = _object(destination / "objects/artifacts", digest)
        if not any(_write_whole(path, target, digest) for path in both):
            lost.append(digest)
    return lost


def _halt(stopped: Callable[[], bool]) -> None:
    if stopped():
        raise InterruptedError("The program is closing.")


def _copy_database(source: Path, target: Path, stopped: Callable[[], bool]) -> None:
    _halt(stopped)
    try:
        # Never made anew when it is gone.
        address = source.resolve().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(address, uri=True, timeout=30)) as connection:
            # One state of the database for all steps: writers go on, and the copy does not
            # begin anew when they do.
            connection.execute("BEGIN")
            connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            size = connection.execute("PRAGMA page_size").fetchone()[0]
            require_room(target.parent, pages * size)
            with closing(sqlite3.connect(target)) as copy:
                connection.backup(copy, pages=STEP_PAGES, progress=lambda *_: _halt(stopped))
                copy.execute("PRAGMA journal_mode = DELETE")
        check_opens(target, stopped)
    except (sqlite3.Error, DatabaseDamagedError) as error:
        _halt(stopped)
        if storage_full(error):
            raise
        # The disk of the copies can be the damaged one.
        check_opens(source, stopped)
        raise OSError("The copy of the database could not be read back.") from error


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
) -> list[str]:
    """Copy what is not there yet; the digests whose file is nowhere whole."""
    wanted = {}
    for digest in named:
        _halt(stopped)
        kept, own = _object(objects, digest), _object(source / "artifacts", digest)
        # Read each day: a file that the disk of the copies damaged is copied again.
        if not _is_whole(kept, digest):
            wanted[digest] = own
        elif _size(own) < 0:
            # Lost from the saved work, which nobody can have wanted: the copy gives it back.
            _write_whole(kept, own, digest)
    require_room(objects, sum(max(0, _size(path)) for path in wanted.values()))
    missing = []
    for digest, own in wanted.items():
        _halt(stopped)
        if not _write_whole(own, _object(objects, digest), digest):
            missing.append(digest)
    return missing


class _UnreadableError(Exception):
    """A file that is not there or that its disk does not give back."""


def _blocks(path: Path) -> Iterator[bytes]:
    try:
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                yield block
    except OSError as error:
        raise _UnreadableError(str(path)) from error


def _digest(path: Path, stopped: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    for block in _blocks(path):
        _halt(stopped)
        digest.update(block)
    return digest.hexdigest()


def _is_whole(path: Path, digest: str) -> bool:
    try:
        return _digest(path, lambda: False) == digest
    except _UnreadableError:
        return False


def _size(path: Path) -> int:
    """The size of a file; -1 when there is none that can be read."""
    try:
        return path.stat().st_size
    except OSError:
        return -1


def _write_whole(source: Path, target: Path, digest: str) -> bool:
    """Write a file whose content is right. Only what the target's disk refuses is raised."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Shorter than the digest: Windows ends a path at 260 characters.
    unfinished = target.with_name(UNFINISHED + digest[:8])
    read = hashlib.sha256()
    try:
        with unfinished.open("wb") as outgoing:
            for block in _blocks(source):
                read.update(block)
                outgoing.write(block)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if read.hexdigest() != digest:
            return False
        os.replace(unfinished, target)
        return True
    except _UnreadableError:
        return False
    finally:
        unfinished.unlink(missing_ok=True)


def _remove_unfinished(folder: Path) -> None:
    for path in _folders(folder):
        if not (path / "copy.json").exists():
            shutil.rmtree(unlinked(path))
    for path in (folder / "objects").glob(f"*/{UNFINISHED}*"):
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
    # A copy whose record cannot be read, such as one of a later version, goes in its turn.
    readable = {copy["number"] for copy in copies}
    unknown = {
        number
        for path in _folders(folder)
        if (number := int(path.name)) not in readable and (len(whole) < KEPT or number > oldest)
    }
    numbers = {copy["number"] for copy in kept} | unknown
    for path in _folders(folder):
        if int(path.name) not in numbers:
            (path / "copy.json").unlink()
            shutil.rmtree(path)
    if unknown:
        return  # Nobody knows which files it names.
    needed = {digest for copy in kept for digest in copy["objects"]}
    for path in (folder / "objects").glob("*/*"):
        if DIGEST.fullmatch(path.name) and path.name not in needed:
            path.unlink()
