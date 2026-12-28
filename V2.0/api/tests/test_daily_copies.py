"""The copy of the day: what it holds, what it costs, and that no failure takes an older one."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from labviz_api import daily_copies as daily
from labviz_api.artifacts import (
    FILES_IN_USE,
    REFERENCES,
    local_artifact_store,
    remember,
    sweep,
)
from labviz_api.local_schema import connect, prepare_local_database
from labviz_api.persistence_types import storage_full
from scripts.saved_work import FIXTURE, unpack

WHO = {"profileId": "p" * 32, "dataEpoch": 5}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Saved work of this version whose every file is there."""
    folder = tmp_path / "data"
    unpack(folder, FIXTURE.parent / "stores/v2.7.0.zip")
    prepare_local_database(folder / "labviz.db")
    store = local_artifact_store(folder / "labviz.db")
    with connect(folder / "labviz.db") as connection:
        for table, column in REFERENCES:
            for (digest,) in connection.execute(f"SELECT DISTINCT {column} FROM {table}"):
                if digest and not store.exists(digest):
                    # The recorded profiles hold no pictures.
                    new = remember(connection, store, digest.encode(), media_type="image/png")
                    connection.execute(
                        f"UPDATE {table} SET {column}=? WHERE {column}=?", (new, digest)
                    )
    return folder


def copy(data: Path, folder: Path, **more: Any) -> Any:
    return daily.make_copy(data, folder, identity=WHO, references=REFERENCES, **more)


def change(data: Path, title: str) -> None:
    with connect(data / "labviz.db") as connection:
        connection.execute("UPDATE projects SET title=?", (title,))


def files(folder: Path) -> dict[str, int]:
    return {
        path.name: path.stat().st_mtime_ns for path in folder.glob("objects/*/*") if path.is_file()
    }


def test_a_copy_holds_the_database_and_every_file_it_names(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "daily"
    assert daily.is_due(folder)
    record = copy(data, folder)
    assert not daily.is_due(folder)
    assert record["missing"] == [] and len(record["objects"]) > 5
    assert set(files(folder)) == set(record["objects"])
    with (
        closing(sqlite3.connect(data / "labviz.db")) as here,
        closing(sqlite3.connect(folder / "copies/00000001/labviz.db")) as there,
    ):
        assert list(here.iterdump()) == list(there.iterdump())
    assert record["profileId"] == WHO["profileId"] and record["dataEpoch"] == 5


def test_what_did_not_change_is_not_stored_again_and_seven_are_kept(
    data: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "daily"
    copy(data, folder)
    before = files(folder)
    same = copy(data, folder)
    assert (same["number"], len(daily.list_copies(folder))) == (1, 1)
    for day in range(9):
        change(data, f"Day {day}")
        copy(data, folder)
    assert files(folder) == before
    assert [found["number"] for found in daily.list_copies(folder)] == [10, 9, 8, 7, 6, 5, 4]
    assert len(list((folder / "copies").iterdir())) == daily.KEPT


def test_files_only_an_old_copy_named_go_with_it(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "daily"
    first = copy(data, folder)
    with connect(data / "labviz.db") as connection:
        connection.execute("DELETE FROM projects")
    sweep(data / "labviz.db", local_artifact_store(data / "labviz.db"))
    for day in range(daily.KEPT):
        with connect(data / "labviz.db") as connection:
            connection.execute(f"PRAGMA user_version = {day + 1}")
        assert set(first["objects"]) <= set(files(folder))
        copy(data, folder)
    assert files(folder) == {}


def test_a_lost_file_is_told_and_pushes_no_whole_copy_out(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "daily"
    record = copy(data, folder)
    lost, damaged = record["objects"][:2]
    objects = data / "objects/artifacts"
    (objects / lost[:2] / lost).unlink()
    (objects / damaged[:2] / damaged).write_bytes(b"damaged")
    change(data, "Later")
    # The copies still have both, and the lost one is put back.
    assert copy(data, folder)["missing"] == []
    assert hashlib.sha256((objects / lost[:2] / lost).read_bytes()).hexdigest() == lost
    (objects / lost[:2] / lost).unlink()

    shutil.rmtree(folder / "objects")
    for day in range(9):
        change(data, f"Day {day}")
        latest = copy(data, folder)
        assert latest["missing"] == sorted([lost, damaged])
    numbers = [found["number"] for found in daily.list_copies(folder)]
    assert numbers[-2:] == [2, 1] and len(numbers) <= 2 * daily.KEPT


def test_a_damaged_database_makes_no_copy_and_leaves_the_others(data: Path, tmp_path: Path) -> None:
    folder = tmp_path / "daily"
    copy(data, folder)
    with closing(sqlite3.connect(data / "labviz.db")) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("PRAGMA journal_mode = DELETE")
    with (data / "labviz.db").open("r+b") as stream:
        stream.seek(4096 * 3)
        stream.write(os.urandom(4096 * 20))
    with pytest.raises(daily.DatabaseDamagedError):
        copy(data, folder)
    assert [found["number"] for found in daily.list_copies(folder)] == [1]
    assert [path.name for path in (folder / "copies").iterdir()] == ["00000001"]


def test_a_full_disk_is_asked_before_and_leaves_nothing_half_written(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "daily"
    copy(data, folder)
    kept = files(folder)
    change(data, "Later")
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(9, 8, 1))
        with pytest.raises(OSError) as refused:
            copy(data, folder)
        assert storage_full(refused.value)

    def full(_: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    shutil.rmtree(folder / "objects")
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        with pytest.raises(OSError):
            copy(data, folder)
    assert [path.name for path in (folder / "copies").iterdir()] == ["00000001"]
    assert copy(data, folder)["missing"] == []
    assert set(files(folder)) == set(kept)


def test_a_copy_cut_off_at_any_file_is_no_copy_and_the_next_one_is_whole(
    data: Path, tmp_path: Path
) -> None:
    total = len(copy(data, tmp_path / "whole")["objects"])
    for allowed in range(0, 2 * total, 3):
        folder = tmp_path / str(allowed)
        left = iter(range(allowed))
        assert copy(data, folder, stopped=lambda left=left: next(left, None) is None) is None
        assert daily.list_copies(folder) == [] and daily.is_due(folder)
        # A kill leaves its folder and a file that is half written.
        (folder / "copies/00000001").mkdir()
        (folder / "copies/00000001/labviz.db").write_bytes(b"half")
        (folder / "objects/ab").mkdir(exist_ok=True)
        (folder / "objects/ab/half.new").write_bytes(b"half")
        assert copy(data, folder)["missing"] == []
        assert not list(folder.glob("objects/*/*.new"))


def test_a_clock_that_is_set_back_neither_stops_the_copies_nor_changes_their_order(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "daily"
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    copy(data, folder)
    now -= 3600
    assert not daily.is_due(folder)
    now -= 400 * daily.DAY
    assert daily.is_due(folder)
    change(data, "In the past")
    assert copy(data, folder)["number"] == 2
    assert not daily.is_due(folder)
    assert [found["number"] for found in daily.list_copies(folder)] == [2, 1]


def test_nothing_is_swept_while_the_files_are_copied(data: Path, tmp_path: Path) -> None:
    store = local_artifact_store(data / "labviz.db")
    folder = tmp_path / "daily"
    deleted: list[int] = []

    def delete_the_project_first() -> bool:
        if not deleted:
            with connect(data / "labviz.db") as connection:
                connection.execute("DELETE FROM projects")
            deleted.append(sweep(data / "labviz.db", store))
        return False

    with FILES_IN_USE:
        record = copy(data, folder, stopped=delete_the_project_first)
    assert deleted == [0] and record["missing"] == []
    assert sweep(data / "labviz.db", store) >= len(record["objects"])
