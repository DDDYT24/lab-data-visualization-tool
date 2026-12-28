from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from local_profiles import upgrade_to

from labviz_api.artifacts import sweep
from labviz_api.local_schema import CURRENT_REVISION, prepare_local_database
from labviz_api.refusals import PreparationError
from labviz_api.repository import ProjectRepository
from labviz_api.research_dataset import decode_raw, encode_raw
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_store import ResearchStore, snapshot

TTL = 7_200
FIRST = b"sample,v,unit\nA,1.5,mg\nB,,mg\nC,3,mg\n"
SECOND = "sample,v,unit\nD,4,mg\nÉ,5.25,mg\n".encode()


def sources(*files: tuple[str, bytes]) -> dict[str, Any]:
    return parse_sources("p", list(files))


def plan(**extra: Any) -> PreparationPlan:
    return PreparationPlan.model_validate(
        {"mapping": {"sample": "sample", "value": "v", "unit": "unit"}, **extra}
    )


def observation_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A page gives factorB and xValue as null where the snapshot has none (not mapped)."""
    return [
        {**item, "factorB": item.get("factorB"), "xValue": item.get("xValue")} for item in items
    ]


def sample_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**item, "factorB": item.get("factorB")} for item in items]


def legacy_profile(database: Path) -> list[tuple[str, dict[str, Any], str]]:
    """Revisions written before 0103: sources and snapshot inline, a two-step undo chain."""
    upgrade_to(database)
    stacked = sources(("one.csv", FIRST), ("two.csv", SECOND))
    single = sources(("one.csv", FIRST))
    chain = [
        ("r1", stacked, snapshot(prepare(stacked, plan()))),
        ("r2", stacked, snapshot(prepare(stacked, plan(analysisUnit="sample")))),
        ("r3", single, snapshot(prepare(single, plan()))),
    ]
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO projects (id, title, source_json, storage_mode, updated_at) "
            "VALUES ('p', 'Kept', '{}', 'local', '2026-01-01T00:00:00Z')"
        )
        parent = None
        for revision_id, raw, prepared in chain:
            connection.execute(
                "INSERT INTO research_revisions (id, project_id, parent_id, raw_json, "
                "prepared_json, created_at) VALUES (?, 'p', ?, ?, ?, '2026-01-01T00:00:00Z')",
                (revision_id, parent, json.dumps(raw), prepared),
            )
            parent = revision_id
        connection.execute(
            "INSERT INTO research_heads (project_id, revision_id, future_json) "
            "VALUES ('p', 'r2', '[\"r3\"]')"
        )
    return chain


def test_parsed_sources_round_trip_through_parquet() -> None:
    raw = sources(("one.csv", FIRST), ("two.csv", SECOND))

    dataset = encode_raw(raw)

    assert decode_raw(dataset.payload, dataset.sha256, namespace="p", sources=raw["sources"]) == raw
    assert dataset.row_count == 5


def test_rows_whose_origins_cannot_be_recorded_are_refused() -> None:
    raw = sources(("one.csv", FIRST))
    raw["rows"][0]["origins"]["v"][0]["row"] = 99

    with pytest.raises(ValueError, match="origins"):
        encode_raw(raw)


def test_upgrading_moves_revisions_onto_shared_dataset_versions(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    chain = legacy_profile(database)

    assert prepare_local_database(database) == CURRENT_REVISION

    store = ResearchStore(database)
    with store.connect() as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(research_revisions)")}
        versions = dict(
            connection.execute("SELECT id, dataset_version_id FROM research_revisions").fetchall()
        )
        parents = dict(connection.execute("SELECT id, parent_id FROM research_revisions"))
        head = connection.execute("SELECT revision_id, future_json FROM research_heads").fetchone()
        for revision_id, raw, prepared in chain:
            assert store.raw(connection, "p", revision_id) == raw
            assert store.prepared(connection, "p", revision_id) == prepared
    assert {"raw_json", "prepared_json"}.isdisjoint(columns)
    # The two revisions of the stacked input share one version; the single file has its own.
    assert versions["r1"] == versions["r2"] != versions["r3"]
    assert parents == {"r1": None, "r2": "r1", "r3": "r2"}
    assert tuple(head) == ("r2", '["r3"]')


def test_a_missing_snapshot_is_rebuilt_from_the_sources_and_plan(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    chain = legacy_profile(database)
    prepare_local_database(database)
    store = ResearchStore(database)
    with store.connect() as connection:
        connection.execute("DELETE FROM research_prepared")

    current = store.current("p")

    assert current is not None
    assert json.loads(current["prepared_json"]) == json.loads(chain[1][2])
    with store.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM research_prepared").fetchone()[0] == 1


def test_applying_a_preview_of_the_same_sources_reuses_their_version(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    legacy_profile(database)
    prepare_local_database(database)
    store = ResearchStore(database)
    with store.connect() as connection:
        raw = store.raw(connection, "p", "r2")
        before = connection.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
    prepared = prepare(raw, plan(analysisUnit="observation"))

    token = store.stage("p", "r2", raw, prepared)
    applied = store.apply("p", token, "r2")
    store.move("p", applied, "undo")

    with store.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0] == before
        assert store.raw(connection, "p", applied) == raw
        assert json.loads(store.prepared(connection, "p", applied)) == prepared
        head = connection.execute("SELECT revision_id, future_json FROM research_heads").fetchone()
    assert tuple(head) == ("r2", json.dumps([applied]))


def test_data_saved_without_a_preview_are_stored_as_applied_ones(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    legacy_profile(database)
    prepare_local_database(database)
    store = ResearchStore(database)
    raw = sources(("new.csv", "sample,unit,v\nA,µM,1.5\nB,µM,\nC,µM,-0.0\n".encode()))
    prepared = prepare(raw, plan(analysisUnit="observation"))

    def stored(revision: str) -> list[Any]:
        with store.connect() as connection:
            return [
                tuple(connection.execute(query, (revision,)).fetchone())
                for query in (
                    "SELECT project_id,parent_id,dataset_version_id,plan_json "
                    "FROM research_revisions WHERE id=?",
                    "SELECT packed_sha256 FROM research_prepared WHERE revision_id=?",
                    "SELECT project_id,data_json FROM research_public_views WHERE id=?",
                )
            ] + [store.raw(connection, "p", revision)]

    applied = store.apply("p", store.stage("p", "r2", raw, prepared), "r2")
    store.move("p", applied, "undo")
    waiting = store.stage("p", "r2", raw, prepared)
    saved = store.save("p", "r2", raw, prepared)

    assert stored(saved) == stored(applied)
    assert store.head("p") == saved
    with store.connect() as connection:
        (future,) = connection.execute("SELECT future_json FROM research_heads").fetchone()
        assert json.loads(future) == []
        assert not connection.execute("SELECT 1 FROM research_drafts").fetchall()
        left = "SELECT 1 FROM research_public_views WHERE id=?"
        assert not connection.execute(left, (waiting,)).fetchall()
    with pytest.raises(PreparationError, match="revision changed"):
        store.save("p", "r2", raw, prepared)
    assert store.head("p") == saved


def test_a_preview_of_an_earlier_version_has_expired(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    legacy_profile(database)
    prepare_local_database(database)
    store = ResearchStore(database)
    with store.connect() as connection:
        raw = store.raw(connection, "p", "r2")
    prepared = prepare(raw, plan(analysisUnit="observation"))
    token = store.stage("p", "r2", raw, prepared)
    assert json.loads(store.staged("p", token)) == prepared
    with store.connect() as connection:
        connection.execute("UPDATE research_drafts SET prepared_json=?", (snapshot(prepared),))

    with pytest.raises(PreparationError, match="expired"):
        store.staged("p", token)
    with pytest.raises(PreparationError, match="Preview this plan again"):
        store.apply("p", token, "r2")
    assert store.head("p") == "r2"
    assert store.apply("p", store.stage("p", "r2", raw, prepared), "r2") == store.head("p")


def test_a_copied_project_keeps_its_research_history(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    chain = legacy_profile(database)
    prepare_local_database(database)
    repository = ProjectRepository(database, TTL)

    repository.duplicate_project(
        source_project_id="p", project_id="copy", job_id="job", owner_user_id="user"
    )
    assert repository.delete_project("p")
    repository.cleanup_expired()

    store = ResearchStore(database)
    current = store.current("copy")
    assert current is not None
    assert current["prepared_json"] == chain[1][2]
    with store.connect() as connection:
        assert store.raw(connection, "copy", current["id"]) == chain[1][1]


def snapshot_of(database: Path, revision_id: str) -> dict[str, Any]:
    store = ResearchStore(database)
    with store.connect() as connection:
        return dict(json.loads(store.prepared(connection, "p", revision_id)))


def test_a_page_is_read_out_of_the_snapshot(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    chain = legacy_profile(database)
    prepare_local_database(database)

    store = ResearchStore(database)
    for revision_id, _, prepared_json in chain:
        with store.connect() as connection:
            connection.execute("UPDATE research_heads SET revision_id=?", (revision_id,))
        prepared = json.loads(prepared_json)
        observations, samples = prepared["observations"], prepared["samples"]
        total = len(observations)
        page = store.page("p", revision_id, "observations", 0, 200)
        assert page == (observation_rows(observations), total)
        page = store.page("p", revision_id, "observations", 1, 2)
        assert page == (observation_rows(observations[1:3]), total)
        assert store.page("p", revision_id, "observations", total, 100) == ([], total)
        page = store.page("p", revision_id, "samples", 0, 200)
        assert page == (sample_rows(samples), len(samples))
    with pytest.raises(PreparationError, match="revision changed"):
        store.page("p", "r1", "observations", 0, 200)


def test_0104_wrote_every_revision_as_rows(tmp_path: Path) -> None:
    """They went with 0112; a profile from before 0104 still passes through both."""
    database = tmp_path / "labviz.db"
    chain = legacy_profile(database)
    upgrade_to(database, "0104_research_rows")
    raw = chain[0][1]
    second = raw["sources"][1]["id"]

    with ResearchStore(database).connect() as connection:
        traced = connection.execute(
            "SELECT o.observation_id, o.sample_label FROM research_lineage l "
            "JOIN research_observations o ON o.revision_id=l.revision_id "
            "AND o.ordinal=l.observation_ordinal "
            "WHERE l.revision_id='r1' AND l.source_id=? AND l.source_row=3",
            (second,),
        ).fetchall()
        missing = connection.execute(
            "SELECT sample_label FROM research_observations WHERE revision_id='r1' "
            "AND state='missing'"
        ).fetchall()
        counted = connection.execute(
            "SELECT revision_id, observation_count FROM research_analyses ORDER BY revision_id"
        ).fetchall()
    # Row 3 of two.csv is É; B has no reading in one.csv.
    assert [tuple(row) for row in traced] == [(raw["rows"][4]["id"], "É")]
    assert [row[0] for row in missing] == ["B"]
    assert [tuple(row) for row in counted] == [
        (revision, json.loads(prepared)["summary"]["observations"])
        for revision, _, prepared in chain
    ]


def test_applied_and_copied_revisions_share_one_snapshot(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    legacy_profile(database)
    prepare_local_database(database)
    store = ResearchStore(database)
    with store.connect() as connection:
        raw = store.raw(connection, "p", "r2")
    steps = [{"kind": "filter", "field": "sample", "values": ["A", "D"]}]
    prepared = prepare(raw, plan(steps=steps))
    applied = store.apply("p", store.stage("p", "r2", raw, prepared), "r2")
    repository = ProjectRepository(database, TTL)
    repository.duplicate_project(
        source_project_id="p", project_id="copy", job_id="job", owner_user_id="user"
    )
    copied = store.head("copy")
    assert copied is not None
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT packed_sha256 FROM research_prepared WHERE revision_id IN (?,?)",
            (applied, copied),
        ).fetchall()
    assert len(rows) == 2 and rows[0] == rows[1]

    # Deleting one leaves the file, because the other still names it.
    assert repository.delete_project("p")
    sweep(database, store.artifacts)
    page = store.page("copy", copied, "observations", 0, 200)
    assert page == (observation_rows(prepared["observations"]), 2)
    assert repository.delete_project("copy")
    sweep(database, store.artifacts)
    assert not store.artifacts.exists(rows[0]["packed_sha256"])


def test_factor_b_and_x_are_paged(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO projects (id, title, source_json, storage_mode, updated_at) "
            "VALUES ('p', 'Doses', '{}', 'saved-local', '2026-11-27T00:00:00Z')"
        )
    table = b"sample,group,treatment,dose,v\nA,WT,Drug,0.5,1\nB,KO,Vehicle,2,3\n"
    raw = sources(("dose.csv", table))
    mapping = {"sample": "sample", "group": "group", "factorB": "treatment", "x": "dose"}
    mapping["value"] = "v"
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    store = ResearchStore(database)
    revision = store.apply("p", store.stage("p", None, raw, prepared), None)

    observations, _ = store.page("p", revision, "observations", 0, 200)
    assert observations == prepared["observations"]
    assert [(item["factorB"], item["xValue"]) for item in observations] == [
        ("Drug", 0.5),
        ("Vehicle", 2.0),
    ]
    assert store.page("p", revision, "samples", 0, 200)[0] == prepared["samples"]
