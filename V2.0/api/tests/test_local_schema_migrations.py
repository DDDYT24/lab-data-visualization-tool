from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from local_profiles import form, upgrade_to

from labviz_api.local_schema import (
    BASELINE_REVISION,
    CURRENT_REVISION,
    MIGRATIONS_PATH,
    VERSION_TABLE,
    local_schema_revision,
    prepare_local_database,
    require_sqlite_url,
    sqlite_url,
)
from labviz_api.research_rows import TABLES

TTL = 7_200
BASELINE_TABLES = {
    "projects",
    "jobs",
    "decisions",
    "shares",
    "exports",
    "figure_snapshots",
    "research_revisions",
    "research_heads",
    "research_drafts",
    "research_figure_boards",
    "research_figure_artifacts",
    "research_figure_jobs",
    "research_charts",
    "research_templates",
    "research_outputs",
}


def tables(database_path: Path) -> set[str]:
    with sqlite3.connect(database_path) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {str(row[0]) for row in rows}


def head_revision() -> str:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_PATH))
    return ScriptDirectory.from_config(config).get_current_head() or ""


def test_the_local_chain_has_exactly_one_head_and_matches_the_build() -> None:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_PATH))

    assert len(ScriptDirectory.from_config(config).get_heads()) == 1
    # Adding a revision without updating CURRENT_REVISION would leave the startup fast
    # path believing an old profile is already current.
    assert head_revision() == CURRENT_REVISION


def test_a_current_profile_starts_without_importing_alembic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Desktop cold start must not pay for Alembic once the schema is already current."""
    database = tmp_path / "labviz.db"
    prepare_local_database(database)

    for module in ("alembic", "alembic.command", "alembic.config"):
        monkeypatch.setitem(sys.modules, module, None)

    assert prepare_local_database(database) == CURRENT_REVISION


def test_a_new_profile_installs_every_baseline_table_and_reaches_head(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"

    revision = prepare_local_database(database)

    assert revision == head_revision()
    assert tables(database) >= BASELINE_TABLES
    assert VERSION_TABLE in tables(database)


def without_revision(database: Path) -> None:
    """A profile as V2.2 left it: tables, and nothing that says which revision they have."""
    upgrade_to(database)
    with sqlite3.connect(database) as connection:
        connection.execute(f"DROP TABLE {VERSION_TABLE}")


def test_a_profile_that_predates_alembic_is_upgraded_without_losing_data(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    without_revision(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO projects (id, title, source_json, storage_mode, updated_at) "
            "VALUES ('keep-me', 'Existing', '{}', 'saved-local', '2026-01-01T00:00:00Z')"
        )
    assert local_schema_revision(database) is None
    assert VERSION_TABLE not in tables(database)

    revision = prepare_local_database(database)

    assert revision == head_revision()
    with sqlite3.connect(database) as connection:
        kept = connection.execute("SELECT title FROM projects WHERE id='keep-me'").fetchone()
    assert kept is not None and kept[0] == "Existing"


def test_a_new_profile_and_an_upgraded_one_are_made_of_the_same_statements(tmp_path: Path) -> None:
    new, upgraded = tmp_path / "new.db", tmp_path / "upgraded.db"
    prepare_local_database(new)
    without_revision(upgraded)
    prepare_local_database(upgraded)

    assert form(new) == form(upgraded)


#: What gives a table its form, or asks which form it has.
FORM_STATEMENT = re.compile(
    r"\b(?:CREATE\s+(?:TEMP\w*\s+)?(?:UNIQUE\s+)?(?:TABLE|INDEX|VIEW|TRIGGER)|ALTER\s+TABLE|"
    r"table_x?info)\b",
    re.IGNORECASE,
)


def form_statements(package: Path) -> list[str]:
    return [
        f"{path.relative_to(package).as_posix()}:{text.count(chr(10), 0, found.start()) + 1}"
        for path in sorted(package.rglob("*.py"))
        if "local_migrations" not in path.relative_to(package).parts
        for text in [path.read_text(encoding="utf-8")]
        for found in FORM_STATEMENT.finditer(text)
    ]


def test_only_the_migrations_create_alter_or_ask_for_the_form_of_a_table(tmp_path: Path) -> None:
    assert form_statements(MIGRATIONS_PATH.parent) == []

    planted = tmp_path / "store.py"
    for statement in (
        "CREATE TABLE IF NOT EXISTS a (id TEXT)",
        "create unique index a_id on a(id)",
        "ALTER TABLE a ADD COLUMN b TEXT",
        "PRAGMA table_info(a)",
        "CREATE\n    TABLE a (id TEXT)",
    ):
        planted.write_text(f'connection.execute("""{statement}""")\n', encoding="utf-8")
        assert form_statements(tmp_path) == ["store.py:1"], statement


def test_a_baseline_that_fails_midway_leaves_the_profile_as_it_was(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    with sqlite3.connect(database) as connection:
        # Before V2.2, with a name in the way of one of the last tables.
        connection.execute("CREATE TABLE decisions (project_id TEXT, action TEXT)")
        connection.execute("INSERT INTO decisions VALUES ('p', 'keep')")
        connection.execute("CREATE INDEX research_outputs ON decisions (action)")
    with pytest.raises(sqlite3.OperationalError, match="research_outputs"):
        prepare_local_database(database)
    assert tables(database) <= {"decisions", VERSION_TABLE}
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT * FROM decisions").fetchall() == [("p", "keep")]


def test_a_copied_project_takes_every_column_of_its_rows(tmp_path: Path) -> None:
    prepare_local_database(tmp_path / "labviz.db")
    with sqlite3.connect(tmp_path / "labviz.db") as connection:
        for table, columns in TABLES.items():
            present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            assert present == {"revision_id", *columns}, table


def test_preparing_twice_is_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"

    first = prepare_local_database(database)
    before = tables(database)
    second = prepare_local_database(database)

    assert first == second == head_revision()
    assert tables(database) == before


def test_an_upgrade_stopped_after_0109_altered_the_table_starts_again(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    # The column exists, but the run stopped before Alembic recorded 0109 or 0110.
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TABLE research_figure_panel_plans")
        connection.execute(f"UPDATE {VERSION_TABLE} SET version_num = '0108_pack_decision_rows'")

    assert prepare_local_database(database) == head_revision()
    assert "research_figure_panel_plans" in tables(database)


def test_an_upgrade_stopped_inside_0111_starts_again(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    prepare_local_database(database)
    # The columns exist, but the run stopped before the table and Alembic's version row.
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TABLE research_figure_panel_images")
        connection.execute(f"UPDATE {VERSION_TABLE} SET version_num = '0110_figure_panel_plans'")

    assert prepare_local_database(database) == head_revision()
    assert "research_figure_panel_images" in tables(database)


def test_0111_keeps_the_rows_written_before_it(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"
    upgrade_to(database, "0110_figure_panel_plans")
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO research_observations (revision_id, ordinal, observation_id, state, "
            "reported_text, role, group_label, value) "
            "VALUES ('r1', 0, 'o1', 'observed', '1.5', 'sample', 'WT', 1.5)"
        )
        connection.execute(
            "INSERT INTO research_samples (revision_id, ordinal, sample_id, label, group_label) "
            "VALUES ('r1', 0, 's1', 'a1', 'WT')"
        )

    assert prepare_local_database(database) == head_revision()
    with sqlite3.connect(database) as connection:
        observation = connection.execute(
            "SELECT group_label, value, factor_b_label, x_value FROM research_observations"
        ).fetchone()
        sample = connection.execute(
            "SELECT label, group_label, factor_b_label FROM research_samples"
        ).fetchone()
    assert observation == ("WT", 1.5, None, None)
    assert sample == ("a1", "WT", None)


def test_the_local_chain_is_separate_from_the_postgresql_chain(tmp_path: Path) -> None:
    database = tmp_path / "labviz.db"

    prepare_local_database(database)

    # The PostgreSQL chain owns "alembic_version"; a local profile must never claim it.
    assert "alembic_version" not in tables(database)
    assert BASELINE_REVISION.startswith("0100_")


def test_no_connection_survives_preparation(tmp_path: Path) -> None:
    """Windows keeps a moved or deleted database locked while any connection is open."""
    database = tmp_path / "labviz.db"
    prepare_local_database(database)

    moved = tmp_path / "moved.db"
    database.rename(moved)

    assert moved.is_file()
    assert not database.exists()


def test_a_sqlite_url_survives_spaces_and_non_ascii_paths(tmp_path: Path) -> None:
    directory = tmp_path / "科研 数据"
    directory.mkdir()
    database = directory / "labviz.db"

    assert sqlite_url(database).startswith("sqlite+pysqlite:///")
    revision = prepare_local_database(database)

    assert revision == head_revision()


def test_the_local_chain_refuses_a_non_sqlite_url() -> None:
    assert require_sqlite_url("sqlite+pysqlite:///x.db") == "sqlite+pysqlite:///x.db"
    with pytest.raises(RuntimeError):
        require_sqlite_url("postgresql+psycopg://user:pass@127.0.0.1/db")


def test_the_local_environment_uses_the_shared_guard_and_version_table() -> None:
    source = (MIGRATIONS_PATH / "env.py").read_text(encoding="utf-8")

    assert "from labviz_api.local_schema import VERSION_TABLE, require_sqlite_url" in source
    assert source.count("require_sqlite_url(database_url())") == 2
    assert "version_table=VERSION_TABLE" in source


def test_the_chain_ships_inside_the_package_every_installer_copies() -> None:
    """The container, Windows and desktop builds copy ``labviz_api`` but not its siblings.

    A chain beside the package left every packaged app unable to start: the first
    ``create_app()`` raised because Alembic could not find the scripts directory.
    """
    import labviz_api

    package = Path(labviz_api.__file__).resolve().parent
    assert MIGRATIONS_PATH.is_relative_to(package)
    assert (MIGRATIONS_PATH / "env.py").is_file()
    assert (MIGRATIONS_PATH / "versions" / f"{BASELINE_REVISION}.py").is_file()
