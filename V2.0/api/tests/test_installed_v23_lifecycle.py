from __future__ import annotations

import asyncio
import errno
import http.client
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Thread
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from labviz_api.artifacts import local_artifact_store, remember
from labviz_api.config import Settings
from labviz_api.daily_backup import DailyBackup
from labviz_api.daily_copies import (
    DatabaseDamagedError,
    IncompleteCopyError,
    check_opens,
    choose_folder,
    copies_of,
    list_copies,
    make_copy,
    problem_of,
)
from labviz_api.installed_lifecycle import (
    backup_profile,
    go_back_to_copy,
    import_legacy,
    recover_profile,
    remove_profile,
    replace_active,
    restore_independent,
    verify_installed,
)
from labviz_api.installed_profile import DATA_EPOCH, InstalledProfile, cookie_suffix
from labviz_api.installed_server import local_server
from labviz_api.local_schema import connect
from labviz_api.main import create_app
from labviz_api.source_data import file_sha


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> InstalledProfile:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return InstalledProfile.open(tmp_path / "LabVizV23", create=True)


def data_at(profile: InstalledProfile) -> None:
    profile.data.mkdir()
    (profile.data / "objects").mkdir()
    (profile.data / "objects/frozen.svg").write_bytes(b"<svg>frozen scientific output</svg>")
    (profile.data / "objects/manifest.json").write_bytes(
        b"preserve object with reserved-looking name"
    )
    with closing(sqlite3.connect(profile.data / "labviz.db")) as db, db:
        db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, owner TEXT)")
        db.execute("INSERT INTO projects VALUES ('stable-id', 'unchanged-owner')")
        db.execute("CREATE TABLE research_results (revision TEXT, value REAL)")
        db.execute("INSERT INTO research_results VALUES ('frozen-revision', 1.25)")
    profile.set_epoch(1)


def rows(path: Path) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(path / "labviz.db")) as db:
        return db.execute("SELECT * FROM projects ORDER BY id").fetchall()


def test_profile_identity_cookie_isolation_and_foreign_roots(
    profile: InstalledProfile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = InstalledProfile.open(tmp_path / "LabVizV23Profiles" / uuid4().hex, create=True)
    assert profile.cookie_suffix != other.cookie_suffix
    monkeypatch.delenv("LABVIZ_INSTALL_LINE", raising=False)
    monkeypatch.setenv("LABVIZ_DEVELOPMENT_LINE", "2.3")
    assert cookie_suffix() == "_v23"
    monkeypatch.setenv("LABVIZ_INSTALL_LINE", "2.3")
    monkeypatch.setenv("LABVIZ_PROFILE_ROOT", str(profile.root))
    monkeypatch.setenv("LABVIZ_PROFILE_ID", profile.identifier)
    assert cookie_suffix() == profile.cookie_suffix
    monkeypatch.setenv("LABVIZ_PROFILE_ID", other.identifier)
    with pytest.raises(ValueError, match="cookie identity"):
        cookie_suffix()
    for destination in (tmp_path / "LabViz", tmp_path, tmp_path / ".labviz/v23-development"):
        with pytest.raises(ValueError, match="owned"):
            InstalledProfile.open(destination, create=True)


def test_unknown_existing_root_is_not_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = tmp_path / "LabVizV23"
    target.mkdir()
    (target / "foreign.txt").write_text("untouched")
    with pytest.raises(ValueError, match="never adopted"):
        InstalledProfile.open(target, create=True)
    assert not (target / "profile.json").exists()
    assert (target / "foreign.txt").read_text() == "untouched"


def test_complete_backup_independent_restore_and_profile_lock(profile: InstalledProfile) -> None:
    data_at(profile)
    before = file_sha(profile.data / "labviz.db")
    with profile.lock(), pytest.raises(ValueError, match="Stop this installed profile"):
        backup_profile(profile)
    backup = backup_profile(profile)
    target = restore_independent(backup)
    assert target.identifier != profile.identifier
    assert target.cookie_suffix != profile.cookie_suffix
    assert rows(target.data) == rows(profile.data) == [("stable-id", "unchanged-owner")]
    assert file_sha(profile.data / "labviz.db") == before
    for name in ("frozen.svg", "manifest.json"):
        assert (target.data / "objects" / name).read_bytes() == (
            profile.data / "objects" / name
        ).read_bytes()
    with closing(sqlite3.connect(target.data / "labviz.db")) as db:
        assert db.execute("SELECT * FROM research_results").fetchall() == [
            ("frozen-revision", 1.25)
        ]


@pytest.mark.parametrize("damage", ["object", "epoch", "appid", "schema"])
def test_corrupt_or_foreign_backup_rejected(profile: InstalledProfile, damage: str) -> None:
    data_at(profile)
    backup = backup_profile(profile)
    manifest = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
    if damage == "object":
        (backup / "objects/frozen.svg").write_bytes(b"tampered")
    elif damage == "epoch":
        manifest["installed"]["dataEpoch"] = "1"
    elif damage == "appid":
        manifest["installed"]["appId"] = "foreign-app"
    else:
        manifest["installed"]["schemaSha256"] = "0" * 64
    (backup / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        restore_independent(backup)
    assert rows(profile.data) == [("stable-id", "unchanged-owner")]


def test_newer_schema_backup_is_valid_but_not_restored_by_old_runtime(
    profile: InstalledProfile,
) -> None:
    data_at(profile)
    newer = DATA_EPOCH + 1
    (profile.root / "data-schema.json").write_text(
        json.dumps({"profileId": profile.identifier, "dataEpoch": newer}), encoding="utf-8"
    )
    backup = backup_profile(profile)
    assert verify_installed(backup)["installed"]["dataEpoch"] == newer
    with pytest.raises(ValueError, match="compatible runtime"):
        restore_independent(backup)
    assert profile.epoch() == newer


def test_rollback_restores_an_epoch_one_snapshot_over_current_data(
    profile: InstalledProfile,
) -> None:
    # The snapshot the installer takes before upgrading a V2.3.0-rc.1 profile.
    data_at(profile)
    snapshot = backup_profile(profile)
    assert verify_installed(snapshot)["installed"]["dataEpoch"] == 1
    profile.set_epoch(DATA_EPOCH)
    replace_active(profile, snapshot)
    assert profile.epoch() == 1
    assert rows(profile.data) == [("stable-id", "unchanged-owner")]


def test_packaged_launchers_declare_the_runtime_data_epoch() -> None:
    packaging = Path(__file__).resolve().parents[2] / "packaging/windows-v23"
    identity = json.loads((packaging / "identity.json").read_text(encoding="utf-8"))
    common = (packaging / "bin/common.ps1").read_text(encoding="utf-8-sig")
    stage = (packaging / "stage_candidate.py").read_text(encoding="utf-8")
    desktop = (packaging.parents[2] / "desktop/runtime/maintenance.py").read_text(encoding="utf-8")
    assert identity["dataEpoch"] == DATA_EPOCH
    assert re.findall(r"^\$V23DataEpoch = (\d+)$", common, re.M) == [str(DATA_EPOCH)]
    assert re.findall(r'"dataEpoch": (\d+),', stage) == [str(DATA_EPOCH)] * 2
    assert re.findall(r"^DATA_EPOCH = (\d+)$", desktop, re.M) == [str(DATA_EPOCH)]


def test_rollback_retains_newer_data_and_recovers_interrupted_rename(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_at(profile)
    backup = backup_profile(profile)
    with closing(sqlite3.connect(profile.data / "labviz.db")) as db, db:
        db.execute("INSERT INTO projects VALUES ('newer-id', 'same-owner')")
    original = os.replace

    def interrupted(source: Path, destination: Path) -> None:
        if Path(source).name.startswith("restore-staging-"):
            raise OSError("injected crash between directory renames")
        original(source, destination)

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(OSError, match="injected crash"):
        replace_active(profile, backup)
    assert (profile.root / "restore-journal.json").exists()
    monkeypatch.setattr(os, "replace", original)
    recover_profile(profile)
    assert rows(profile.data) == [("stable-id", "unchanged-owner")]
    retained = next(profile.root.glob("data.retained-*"))
    assert rows(retained) == [("newer-id", "same-owner"), ("stable-id", "unchanged-owner")]
    assert not (profile.root / "restore-journal.json").exists()


def test_explicit_legacy_import_copies_without_ownership_or_source_changes(
    profile: InstalledProfile, tmp_path: Path
) -> None:
    legacy = tmp_path / "LabViz/data"
    legacy.mkdir(parents=True)
    (legacy / "objects").mkdir()
    (legacy / "objects/frozen.pdf").write_bytes(b"%PDF legacy frozen bytes")
    with closing(sqlite3.connect(legacy / "labviz-v2.db")) as db, db:
        db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, owner TEXT)")
        db.execute("INSERT INTO projects VALUES ('legacy-id', 'legacy-private-owner')")
    before = {str(p): file_sha(p) for p in legacy.rglob("*") if p.is_file()}
    import_legacy(profile, legacy)
    assert rows(profile.data) == [("legacy-id", "legacy-private-owner")]
    assert {str(p): file_sha(p) for p in legacy.rglob("*") if p.is_file()} == before
    assert (profile.data / "objects/frozen.pdf").read_bytes() == b"%PDF legacy frozen bytes"
    with pytest.raises(ValueError, match="never merges"):
        import_legacy(profile, legacy)


def test_explicit_removal_rejects_wrong_identity_and_keeps_other_profiles(
    profile: InstalledProfile, tmp_path: Path
) -> None:
    data_at(profile)
    other = restore_independent(backup_profile(profile))
    with pytest.raises(ValueError, match="exact profile ID"):
        remove_profile(profile, other.identifier)
    foreign = tmp_path / "LabViz"
    foreign.mkdir()
    (foreign / "keep").write_text("untouched")
    with pytest.raises(ValueError, match="owned"):
        remove_profile(InstalledProfile(foreign, profile.identifier), profile.identifier)
    remove_profile(profile, profile.identifier)
    assert not profile.root.exists()
    assert rows(other.data) == [("stable-id", "unchanged-owner")]
    assert (foreign / "keep").read_text() == "untouched"


def test_installed_api_cookie_authentication_tools_and_writer_lock(
    profile: InstalledProfile, tmp_path: Path
) -> None:
    from labviz_api.installed_profile import APP_ID

    program = tmp_path / "Programs/LabVizV23"
    (program / "bin").mkdir(parents=True)
    (program / "installation.json").write_text(json.dumps({"appId": APP_ID}), encoding="utf-8")
    (program / "bin/maintain-v23.ps1").write_text("# synthetic command location", encoding="utf-8")
    code = r"""
import os
from fastapi.testclient import TestClient
from labviz_api.installed_profile import environment_profile
from labviz_api.main import app, LOCAL_COOKIE
p=environment_profile()
assert LOCAL_COOKIE.endswith(p.cookie_suffix)
with TestClient(app) as c:
    assert c.get('/api/v1/local/source-data').status_code==403
    assert c.get('/api/v1/local/instance').status_code==403
    key=os.environ['LABVIZ_LOCAL_ACCESS_KEY']
    response=c.post('/api/v1/local/session',headers={'X-LabViz-Local-Key':key})
    assert response.status_code==200
    assert c.cookies.get(LOCAL_COOKIE)==key
    info=c.get('/api/v1/local/source-data').json()
    assert info['available'] and info['mode']=='installed'
    assert info['profileRoot']==str(p.root)
    assert info['tool'].endswith('maintain-v23.ps1')
    state=c.get('/api/v1/local/instance',headers={'X-LabViz-Local-Key':key}).json()
    assert state['profileId']==p.identifier and state['pid']==os.getpid()
    try: p.lock()
    except ValueError: pass
    else: raise AssertionError('Running API did not retain its writer lock')
    c.cookies.clear()
    c.cookies.set('labviz_local_session_v23',key)
    assert c.get('/api/v1/local/source-data').status_code==403
with p.lock(): pass
print('installed API identity, cookie isolation, tools, and lock release passed')
"""
    env = {
        **os.environ,
        "LABVIZ_INSTALL_LINE": "2.3",
        "LABVIZ_PROFILE_ROOT": str(profile.root),
        "LABVIZ_PROFILE_ID": profile.identifier,
        "LABVIZ_INSTALL_ROOT": str(program),
        "LABVIZ_DATABASE_PATH": str(profile.data / "labviz.db"),
        "LABVIZ_OBJECT_STORAGE_ROOT": str(profile.data / "objects"),
        "LABVIZ_LOCAL_ACCESS_KEY": "synthetic-installed-launch-key-" + "x" * 32,
        "LABVIZ_PERSISTENCE_BACKEND": "sqlite",
        "LABVIZ_OBJECT_STORAGE_BACKEND": "local",
        "LABVIZ_ENVIRONMENT": "development",
        "LABVIZ_AUTH_MODE": "console",
        "PYTHONIOENCODING": "utf-8",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_failed_migration_leaves_the_data_epoch_unchanged(
    profile: InstalledProfile, tmp_path: Path
) -> None:
    profile.data.mkdir()
    (profile.data / "objects").mkdir()
    (profile.data / "labviz.db").write_bytes(b"not a database, so preparation fails")
    profile.set_epoch(DATA_EPOCH - 1)
    env = {
        **os.environ,
        "LABVIZ_INSTALL_LINE": "2.3",
        "LABVIZ_PROFILE_ROOT": str(profile.root),
        "LABVIZ_PROFILE_ID": profile.identifier,
        "LABVIZ_DATABASE_PATH": str(profile.data / "labviz.db"),
        "LABVIZ_OBJECT_STORAGE_ROOT": str(profile.data / "objects"),
        "LABVIZ_LOCAL_ACCESS_KEY": "synthetic-installed-launch-key-" + "x" * 32,
        "LABVIZ_PERSISTENCE_BACKEND": "sqlite",
        "LABVIZ_OBJECT_STORAGE_BACKEND": "local",
        "LABVIZ_ENVIRONMENT": "development",
        "LABVIZ_AUTH_MODE": "console",
        "PYTHONIOENCODING": "utf-8",
    }
    result = subprocess.run(
        [sys.executable, "-c", "from labviz_api.main import create_app; create_app()"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert profile.epoch() == DATA_EPOCH - 1


def installed_app(profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setenv("LABVIZ_INSTALL_LINE", "2.3")
    monkeypatch.setenv("LABVIZ_PROFILE_ROOT", str(profile.root))
    monkeypatch.setenv("LABVIZ_PROFILE_ID", profile.identifier)
    return create_app(
        Settings(
            database_path=profile.data / "labviz.db",
            object_storage_root=profile.data / "objects",
            allowed_origins=("http://127.0.0.1:3001",),
            public_web_url="http://127.0.0.1:3001",
            local_access_key="k" * 43,
        )
    )


def test_what_a_kill_left_running_is_over_at_the_next_start(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(installed_app(profile, monkeypatch)) as client:
        client.post("/api/v1/local/session", headers={"X-LabViz-Local-Key": "k" * 43})
        files = {"file": ("a.csv", b"x,y\n1,2\n2,3\n", "text/csv")}
        job = client.post("/api/v1/projects", files=files).json()["job"]["id"]
    objects = profile.data / "objects"
    kept = {path for path in objects.rglob("*") if path.is_file()}
    for name in ("artifacts/.labviz-upload-a", ".labviz-meta-b"):
        (objects / name).parent.mkdir(exist_ok=True)
        (objects / name).write_bytes(b"half")
    with closing(sqlite3.connect(profile.data / "labviz.db")) as db, db:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        db.execute("UPDATE jobs SET stage='parsing', updated_at=? WHERE id=?", (now, job))
    with TestClient(installed_app(profile, monkeypatch)) as client:
        client.post("/api/v1/local/session", headers={"X-LabViz-Local-Key": "k" * 43})
        assert client.get(f"/api/v1/jobs/{job}").json()["stage"] == "failed"
    assert {path for path in objects.rglob("*") if path.is_file()} == kept


def test_the_running_program_makes_the_copy_of_the_day(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleep = asyncio.sleep

    async def soon(seconds: float, *rest: Any) -> None:
        await sleep(min(seconds, 0.02), *rest)

    monkeypatch.setattr(asyncio, "sleep", soon)
    with TestClient(installed_app(profile, monkeypatch)):
        until = time.monotonic() + 20
        while not list_copies(profile.root / "daily") and time.monotonic() < until:
            time.sleep(0.02)
    (copy,) = list_copies(profile.root / "daily")
    assert (copy["profileId"], copy["dataEpoch"]) == (profile.identifier, DATA_EPOCH)


def test_going_back_to_a_copy_brings_its_work_and_keeps_what_it_replaces(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask(client: TestClient, method: str, path: str, **more: Any) -> Any:
        answer = client.request(method, f"/api/v1/projects{path}", **more)
        assert answer.status_code < 300, answer.text
        return answer

    @contextmanager
    def opened() -> Iterator[TestClient]:
        with TestClient(installed_app(profile, monkeypatch)) as client:
            client.post("/api/v1/local/session", headers={"X-LabViz-Local-Key": "k" * 43})
            yield client

    cells = [["A", "B"], ["1", "4"], ["2", "5"], ["3", "7"]]
    with opened() as client:
        project = ask(client, "POST", "/table", json={"table": None}).json()["projectId"]
        body = {"tableType": "column", "unit": "mV", "cells": cells}
        table = ask(client, "POST", f"/{project}/research/table", json=body).json()["table"]
        token = ask(
            client,
            "POST",
            f"/{project}/research/preview",
            data={"plan": json.dumps(table["plan"])},
            files={"files": (table["name"], table["text"], "text/tab-separated-values")},
        ).json()["token"]
        ask(client, "POST", f"/{project}/research/apply", json={"token": token})
        revision = ask(client, "GET", f"/{project}/research").json()["revisionId"]
        chart = ask(
            client,
            "POST",
            f"/{project}/research/charts",
            json={"revisionId": revision, "spec": {}},
        ).json()["id"]
        before = {
            kind: ask(client, "GET", f"/{project}/research/charts/{chart}/artifact/{kind}").content
            for kind in ("svg", "png", "pdf")
        }
    DailyBackup(profile).run()
    with opened() as client:
        ask(client, "DELETE", f"/{project}")
        assert client.get(f"/api/v1/projects/{project}/research").status_code == 404

    (copy,) = copies_of(profile)
    retained = go_back_to_copy(profile, copy["id"])

    with opened() as client:
        for kind, content in before.items():
            path = f"/{project}/research/charts/{chart}/artifact/{kind}"
            assert ask(client, "GET", path).content == content
    assert (retained / "labviz.db").is_file()
    assert not list(profile.root.glob("copy-staging-*"))
    with pytest.raises(ValueError, match="not there"):
        go_back_to_copy(profile, "own-2")


def test_going_back_works_from_a_damaged_database_and_leaves_no_half_exchange(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(installed_app(profile, monkeypatch)):
        pass
    DailyBackup(profile).run()
    check_opens(profile.data / "labviz.db")
    (profile.data / "labviz.db").write_bytes(b"not a database" * 1000)
    with pytest.raises(DatabaseDamagedError):
        check_opens(profile.data / "labviz.db")
    for name in ("copy-staging-", "restore-staging-"):
        (profile.root / (name + uuid4().hex)).mkdir()

    retained = go_back_to_copy(profile, "own-1")

    check_opens(profile.data / "labviz.db")
    assert (retained / "labviz.db").read_bytes().startswith(b"not a database")
    recover_profile(profile)
    assert not list(profile.root.glob("*-staging-*"))


def test_going_back_checks_each_file_and_asks_once_more_when_some_are_lost(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(installed_app(profile, monkeypatch)):
        pass
    database = profile.data / "labviz.db"
    store = local_artifact_store(database)
    with connect(database) as connection:
        digests = [
            remember(connection, store, name, media_type="image/png")
            for name in (b"damaged in the copies", b"lost in the copies", b"whole")
        ]
    make_copy(
        profile.data,
        profile.root / "daily",
        identity={"profileId": profile.identifier, "dataEpoch": DATA_EPOCH},
        references=[("local_artifacts", "sha256")],
    )
    damaged, lost, _ = (profile.root / "daily/objects" / name[:2] / name for name in digests)
    damaged.write_bytes(b"other bytes")
    lost.unlink()
    objects = profile.data / "objects/artifacts"

    go_back_to_copy(profile, "own-1")
    # The present work had both.
    assert all(file_sha(objects / name[:2] / name) == name for name in digests)

    (objects / lost.name[:2] / lost.name).unlink()
    (profile.data / "kept.txt").write_text("the work of now")
    with pytest.raises(IncompleteCopyError):
        go_back_to_copy(profile, "own-1")
    assert (profile.data / "kept.txt").exists()
    go_back_to_copy(profile, "own-1", incomplete=True)
    assert not (objects / lost.name[:2] / lost.name).exists()
    assert file_sha(objects / damaged.name[:2] / damaged.name) == damaged.name


def test_an_exchange_that_is_refused_is_not_made_up_for_at_the_next_start(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(installed_app(profile, monkeypatch)):
        pass
    DailyBackup(profile).run()
    (profile.data / "kept.txt").write_text("the work of now")
    rename = os.replace

    def held(source: Path, destination: Path) -> None:
        if Path(source) == profile.data:
            raise PermissionError("held by another program")
        rename(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", held)
        patch.setattr(time, "sleep", lambda _: None)
        with pytest.raises(PermissionError):
            go_back_to_copy(profile, "own-1")
    recover_profile(profile)
    assert (profile.data / "kept.txt").exists()
    assert not list(profile.root.glob("*-staging-*"))


def test_the_copy_of_the_day_is_made_when_the_clean_up_fails(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleep = asyncio.sleep

    async def soon(seconds: float, *rest: Any) -> None:
        await sleep(min(seconds, 0.02), *rest)

    def fails(_: Any) -> None:
        raise sqlite3.DatabaseError("database disk image is malformed")

    app = installed_app(profile, monkeypatch)
    monkeypatch.setattr(asyncio, "sleep", soon)
    monkeypatch.setattr(type(app.state.project_store), "cleanup_expired", fails)
    with TestClient(app):
        until = time.monotonic() + 20
        while not copies_of(profile) and time.monotonic() < until:
            time.sleep(0.02)
    assert copies_of(profile)


def test_the_copies_go_to_the_chosen_folder_and_a_missing_one_is_told(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installed_app(profile, monkeypatch)
    backup = DailyBackup(profile)
    backup.run()
    disk = tmp_path / "disk"
    disk.mkdir()
    (disk / "mine.txt").write_text("mine")
    with pytest.raises(ValueError, match="outside"):
        choose_folder(profile, profile.root / "logs")
    choose_folder(profile, disk)
    backup.run()
    assert [copy["id"] for copy in copies_of(profile)] == ["chosen-1", "own-1"]

    disk.rename(tmp_path / "away")
    backup.run()
    assert problem_of(profile) == "folder-missing"
    assert [copy["id"] for copy in copies_of(profile)] == ["own-1"]
    assert not disk.exists()

    choose_folder(profile, None)
    backup.run()
    assert problem_of(profile) is None
    assert (tmp_path / "away/mine.txt").read_text() == "mine"


def test_a_copy_that_fails_is_told_and_not_tried_every_minute(
    profile: InstalledProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed_app(profile, monkeypatch)
    tried: list[int] = []

    def full(*_: Any, **__: Any) -> None:
        tried.append(1)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("labviz_api.daily_backup.make_copy", full)
    backup = DailyBackup(profile)
    backup.run()
    backup.run()
    assert (problem_of(profile), len(tried)) == ("storage-full", 1)
    backup.close()


def test_a_first_start_that_was_cut_off_is_no_unknown_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tmp_path / "LabVizV23"
    root.mkdir()
    (root / f"profile.json.new-{uuid4().hex}").write_bytes(b"{")
    profile = InstalledProfile.open(root, create=True)
    # Killed while the database was made: it is there, and the epoch has to be too.
    with (
        monkeypatch.context() as cut,
        pytest.raises(RuntimeError, match="killed"),
    ):
        cut.setattr("labviz_api.local_schema._migrate", killed)
        installed_app(profile, monkeypatch)
    assert (profile.data / "labviz.db").exists()
    assert profile.epoch() == DATA_EPOCH
    with TestClient(installed_app(profile, monkeypatch)) as client:
        assert client.get("/api/v1/health").status_code == 200


def killed(database_path: Path) -> None:
    database_path.touch()
    raise RuntimeError("killed")


def test_a_foreign_folder_with_a_file_is_still_not_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tmp_path / "LabVizV23"
    root.mkdir()
    (root / "notes.txt").write_bytes(b"mine")
    with pytest.raises(ValueError, match="never adopted"):
        InstalledProfile.open(root, create=True)


def test_the_connection_outlives_a_slow_reader() -> None:
    app = FastAPI()
    app.get("/")(lambda: "answer")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = local_server(app, port)
    thread = Thread(target=server.run)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as connection:
            connection.request("GET", "/")
            assert connection.getresponse().read() == b'"answer"'
            held = connection.sock
            time.sleep(7)  # Uvicorn closes a connection 5 s after its answer unless told otherwise.
            connection.request("GET", "/")
            assert connection.getresponse().read() == b'"answer"'
            assert connection.sock is held
    finally:
        server.should_exit = True
        thread.join(30)
    assert not thread.is_alive()
