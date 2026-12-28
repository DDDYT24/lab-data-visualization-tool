"""Revision 0112: every large text of an older profile, packed, bit for bit the same."""

from __future__ import annotations

import errno
import json
import os
import random
import shutil
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from local_profiles import form, packed_text, states_of_a_killed_upgrade
from test_research_api import settings, unlock

from labviz_api import local_schema
from labviz_api.artifacts import (
    MEDIA_TYPES,
    REFERENCES,
    REGISTRY_TABLE,
    local_artifact_store,
    pack,
)
from labviz_api.local_schema import (
    CURRENT_REVISION,
    local_schema_revision,
    prepare_local_database,
)
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_chart_store import chart_row, chart_rows
from labviz_api.research_figure_store import source_rows
from labviz_api.research_store import ResearchStore
from scripts.saved_work import FIXTURE, unpack

#: Profiles as released versions left them.
STORES = [FIXTURE / "store.zip", *sorted((FIXTURE.parent / "stores").glob("v*.zip"))]
TEXTS = {
    "research_prepared": ("revision_id", "prepared_json"),
    "research_charts": ("id", "result_json"),
    "research_figure_sources": ("id", "result_json"),
}
BEFORE = "0111_second_factor_and_x"


def ask(database: Path, sql: str, *values: Any) -> list[Any]:
    with closing(sqlite3.connect(database)) as connection, connection:
        return connection.execute(sql, values).fetchall()


def texts(database: Path) -> dict[tuple[str, str], str]:
    return {
        (table, identifier): text
        for table, (key, column) in TEXTS.items()
        for identifier, text in ask(database, f"SELECT {key},{column} FROM {table}")
    }


def unpacked(database: Path) -> dict[tuple[str, str], str]:
    return {
        (table, identifier): packed_text(database, table, identifier)
        for table, (key, _) in TEXTS.items()
        for (identifier,) in ask(database, f"SELECT {key} FROM {table}")
    }


@pytest.mark.parametrize("source", STORES, ids=lambda path: path.stem)
def test_every_text_is_the_same_after_unpacking(source: Path, tmp_path: Path) -> None:
    unpack(tmp_path, source)
    database = tmp_path / "labviz.db"
    before = texts(database)
    assert len(before) >= 5

    assert prepare_local_database(database) == CURRENT_REVISION

    assert unpacked(database) == before
    for table in ("research_charts", "research_figure_sources"):
        for identifier, digest in ask(database, f"SELECT id,result_sha256 FROM {table}"):
            assert digest == json.loads(before[table, identifier])["resultSha256"]
    for identifier, spec in ask(database, "SELECT id,spec_json FROM research_charts"):
        assert json.loads(spec) == json.loads(before["research_charts", identifier])["spec"]
    told = "SELECT id,revision_id,kind,title FROM research_figure_sources"
    for identifier, *listed in ask(database, told):
        result = json.loads(before["research_figure_sources", identifier])
        assert listed == [result[key] for key in ("revisionId", "kind", "title")]
    named = {
        digest
        for table, column in REFERENCES
        for (digest,) in ask(database, f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL")
    }
    kinds = dict(ask(database, f"SELECT sha256,media_type FROM {REGISTRY_TABLE}"))
    assert named <= set(kinds)
    # These profiles were recorded without their pictures; everything else is there.
    store = local_artifact_store(database)
    gone = {kinds[digest] for digest in named if not store.exists(digest)}
    assert gone <= {MEDIA_TYPES[kind] for kind in ("svg", "png", "pdf")}
    tables = {name for (name,) in ask(database, "SELECT name FROM sqlite_master")}
    assert not {name for name in tables if name.startswith("research_observations")}
    assert not tables & {
        "research_lineage",
        "research_samples",
        "research_steps",
        "research_analyses",
    }
    assert ask(database, "PRAGMA auto_vacuum") == [(2,)]  # INCREMENTAL


def test_a_chart_without_a_header_or_with_a_damaged_result_holds_nothing_up(tmp_path: Path) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    bare, damaged = (row[0] for row in ask(database, "SELECT id FROM research_charts ORDER BY id"))
    (project,) = ask(database, "SELECT project_id FROM research_charts WHERE id=?", damaged)[0]
    spec = json.loads(texts(database)["research_charts", damaged])["spec"]
    ask(database, "DELETE FROM research_panel_headers WHERE id=?", bare)
    ask(database, "UPDATE research_charts SET result_json='cut of' WHERE id=?", damaged)
    before = texts(database)

    prepare_local_database(database)

    assert unpacked(database) == before
    # The header still says what the damaged chart was.
    rows = {row["id"]: row for row in chart_rows(ResearchStore(database), project)}
    assert json.loads(rows[damaged]["spec_json"]) == spec
    for identifier, listed in ask(database, "SELECT id,spec_json FROM research_charts"):
        assert listed, identifier


def test_an_upgrade_killed_at_any_step_starts_again_and_loses_nothing(tmp_path: Path) -> None:
    source = tmp_path / "source"
    unpack(source, FIXTURE.parent / "stores/v2.7.0.zip")
    shutil.copytree(source / "objects", tmp_path / "objects before")
    before = texts(source / "labviz.db")

    states = states_of_a_killed_upgrade(source / "labviz.db")

    reached = []
    for index, (statement, files) in enumerate(states):
        folder = tmp_path / str(index)
        folder.mkdir()
        for name, payload in files.items():
            (folder / name).write_bytes(payload)
        database = folder / "labviz.db"
        reached.append(local_schema_revision(database))
        old = reached[-1] == BEFORE
        shutil.copytree(
            tmp_path / "objects before" if old else source / "objects", folder / "objects"
        )
        if old:
            assert texts(database) == before, statement
        assert prepare_local_database(database) == CURRENT_REVISION, statement
        assert unpacked(database) == before, statement
        assert form(database) == form(source / "labviz.db"), statement
    # One transaction: a kill leaves the old form or the new one, nothing between.
    assert set(reached) == {BEFORE, CURRENT_REVISION}


def test_a_full_disk_leaves_the_old_profile_and_the_next_start_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    before = texts(database)
    flush, written = os.fsync, []

    def flushed(descriptor: int) -> None:
        written.append(descriptor)
        if len(written) == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        flush(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", flushed)
        with pytest.raises(OSError, match="No space left"):
            prepare_local_database(database)
    assert local_schema_revision(database) == BEFORE
    assert texts(database) == before

    assert prepare_local_database(database) == CURRENT_REVISION
    assert unpacked(database) == before


def test_a_text_that_is_not_utf8_any_more_holds_no_upgrade_up(tmp_path: Path) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    (chart,) = ask(database, "SELECT id FROM research_charts ORDER BY id")[0]
    cut = b'{"title":"\xff\xfe'
    ask(database, "UPDATE research_charts SET result_json=CAST(? AS TEXT) WHERE id=?", cut, chart)

    assert prepare_local_database(database) == CURRENT_REVISION

    (digest,) = ask(database, "SELECT packed_sha256 FROM research_charts WHERE id=?", chart)[0]
    assert zlib.decompress(local_artifact_store(database).read(digest)) == cut
    with pytest.raises(PreparationError) as refused:
        ResearchStore(database).text(digest)
    assert refused.value.code == "saved-data-damaged"


def test_without_room_to_compact_the_program_works_and_the_next_start_compacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    before = texts(database)

    def full(_: Path) -> None:
        error = sqlite3.OperationalError("database or disk is full")
        error.sqlite_errorcode = sqlite3.SQLITE_FULL
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(local_schema, "_compact", full)
        assert prepare_local_database(database) == CURRENT_REVISION
    assert ask(database, "PRAGMA auto_vacuum") == [(0,)]
    assert unpacked(database) == before
    size = database.stat().st_size

    prepare_local_database(database)
    assert ask(database, "PRAGMA auto_vacuum") == [(2,)]
    assert database.stat().st_size < size
    assert unpacked(database) == before


@pytest.mark.parametrize("damage", ["lost", "cut short", "changed"])
def test_a_damaged_snapshot_is_computed_again_and_its_file_repaired(
    damage: str, tmp_path: Path
) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    store = ResearchStore(database)
    with store.connect() as connection:
        revision, project = connection.execute(
            "SELECT r.id,r.project_id FROM research_revisions r "
            "JOIN research_prepared p ON p.revision_id=r.id ORDER BY r.id"
        ).fetchone()
        before = json.loads(store.prepared(connection, project, revision))
        digest = connection.execute(
            "SELECT packed_sha256 FROM research_prepared WHERE revision_id=?", (revision,)
        ).fetchone()[0]
    (path,) = (tmp_path / "objects").rglob(f"*{digest}")
    payload = path.read_bytes()
    if damage == "lost":
        path.unlink()
    elif damage == "cut short":
        path.write_bytes(payload[:-9])
    else:
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))

    with store.connect() as connection:
        again = store.prepared(connection, project, revision)
        assert json.loads(again)["rows"] == before["rows"]
        assert store.kept(connection, project, revision) == again


def test_saving_the_same_bytes_repairs_a_damaged_file(tmp_path: Path) -> None:
    store = local_artifact_store(tmp_path / "labviz.db")
    digest = store.put(pack("the same text"), media_type=MEDIA_TYPES["packed"]).sha256
    (path,) = (tmp_path / "objects").rglob(f"*{digest}")
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))

    assert store.put(pack("the same text"), media_type=MEDIA_TYPES["packed"]).sha256 == digest
    assert store.read_text(digest) == "the same text"


def test_a_chart_deleted_while_it_is_read_is_gone_and_not_damaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    store = ResearchStore(database)
    chart, project = ask(database, "SELECT id,project_id FROM research_charts ORDER BY id")[0]

    def lost(digest: str) -> str:
        raise FileNotFoundError(digest)

    monkeypatch.setattr(type(store.artifacts), "read_text", lambda _, digest: lost(digest))
    with pytest.raises(PreparationError) as damaged:
        chart_row(store, project, chart)
    assert damaged.value.code == "saved-data-damaged"

    def deleted(digest: str) -> str:
        ask(database, "DELETE FROM research_charts WHERE id=?", chart)
        return lost(digest)

    monkeypatch.setattr(type(store.artifacts), "read_text", lambda _, digest: deleted(digest))
    with pytest.raises(PreparationError) as gone:
        chart_row(store, project, chart)
    assert gone.value.code == "chart-not-found"


def test_a_further_edit_of_5000_values_with_its_chart_takes_at_most_4_mb(tmp_path: Path) -> None:
    values = random.Random(1)
    cells = [[f"G{group}" for group in range(5)]] + [
        [f"{values.gauss(10 + group, 2):.3f}" for group in range(5)] for _ in range(1000)
    ]
    sizes, revision = [], None
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        project = client.post("/api/v1/projects/table", json={"table": None}).json()["projectId"]
        research = f"/api/v1/projects/{project}/research"
        for edit in range(3):
            cells[1 + edit][0] = f"{values.gauss(10, 2):.3f}"
            table = client.post(
                f"{research}/table", json={"tableType": "column", "unit": "mV", "cells": cells}
            ).json()["table"]
            token = client.post(
                f"{research}/preview",
                data={"plan": json.dumps(table["plan"])}
                | ({"expectedRevision": revision} if revision else {}),
                files={"files": (table["name"], table["text"], "text/tab-separated-values")},
            ).json()["token"]
            client.post(f"{research}/apply", json={"token": token, "expectedRevision": revision})
            revision = client.get(research).json()["revisionId"]
            chart = client.post(f"{research}/charts", json={"revisionId": revision, "spec": {}})
            assert chart.status_code == 200
            # Pages a deletion freed are used again; they are no growth.
            pages, free, size = (
                ask(tmp_path / "test.db", f"PRAGMA {name}")[0][0]
                for name in ("page_count", "freelist_count", "page_size")
            )
            objects = sum(f.stat().st_size for f in tmp_path.rglob("objects/**/*") if f.is_file())
            sizes.append((pages - free) * size + objects)
    assert sizes[1] < sizes[2] <= sizes[1] + 4_000_000


def test_lists_open_no_packed_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unpack(tmp_path, FIXTURE.parent / "stores/v2.7.0.zip")
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    store = ResearchStore(database)
    monkeypatch.setattr(ResearchStore, "text", lambda *_: pytest.fail("A list opened a text."))
    projects = [row[0] for row in ask(database, "SELECT id FROM projects")]
    assert sum(len(chart_rows(store, project)) for project in projects) == 2
    assert sum(len(source_rows(store, project)) for project in projects) == 2
