"""The local SQLite profile: how it is opened, and how it gets the form this build expects.

``local_migrations`` alone creates and alters tables. A new profile and one written before
Alembic start at ``0100_local_baseline``, every other one at the revision it carries.

A profile that is already current reads one row with ``sqlite3`` and returns, so ordinary
desktop startup never imports Alembic or builds a SQLAlchemy engine.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .persistence_types import require_room, storage_full

LOGGER = logging.getLogger(__name__)
#: Of 4 KB each.
KEPT_PAGES = 256
STEP_PAGES = 500
BASELINE_REVISION = "0100_local_baseline"
#: The chain head this build expects. ``test_local_schema_migrations`` keeps the two equal,
#: so a new revision cannot be added without updating the fast path that skips Alembic.
CURRENT_REVISION = "0112_packed_texts"
VERSION_TABLE = "alembic_version_local"
#: Kept inside the package so that every route that ships ``labviz_api`` (the container
#: image, the Windows installer and the desktop bundle) ships the migrations with it.
MIGRATIONS_PATH = Path(__file__).resolve().parent / "local_migrations"


def sqlite_url(database_path: Path) -> str:
    """Build a URL that survives spaces and non-ASCII characters in a Windows profile path."""
    return f"sqlite+pysqlite:///{database_path.resolve().as_posix()}"


def require_sqlite_url(url: str) -> str:
    """Keep the local chain off the PostgreSQL schema, which has its own revisions."""
    if not url.startswith("sqlite"):
        raise RuntimeError("The local migration chain only runs against SQLite.")
    return url


@contextmanager
def connect(database_path: Path) -> Iterator[sqlite3.Connection]:
    """One transaction on the profile, with the settings every reader and writer shares."""
    connection = sqlite3.connect(database_path, timeout=30)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        with connection:
            yield connection
    finally:
        connection.close()


def local_schema_revision(database_path: Path) -> str | None:
    """Return the stamped local revision, or None when the profile predates Alembic."""
    if not database_path.exists():
        return None
    with closing(sqlite3.connect(database_path)) as connection:
        present = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (VERSION_TABLE,),
        ).fetchone()
        if present is None:
            return None
        row = connection.execute(f"SELECT version_num FROM {VERSION_TABLE}").fetchone()
    return str(row[0]) if row else None


def _migrate(database_path: Path) -> None:
    """Upgrade to this build's revision. Alembic is imported only when used."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_PATH))
    config.attributes["database_url"] = sqlite_url(database_path)
    command.upgrade(config, "head")


def _compact(database_path: Path) -> None:
    # Migrations can drop large columns; SQLite keeps those pages until VACUUM, which
    # cannot run inside the migration's own transaction. In WAL mode the file itself only
    # shrinks once the rewritten pages are checkpointed back into it.
    with closing(sqlite3.connect(database_path, timeout=30, isolation_level=None)) as connection:
        # Set here because it takes a VACUUM; deleted pages can then be given back in steps.
        pages, empty, size = (
            connection.execute(f"PRAGMA {name}").fetchone()[0]
            for name in ("page_count", "freelist_count", "page_size")
        )
        # The new file is written beside the old one, and once more into the write-ahead log.
        require_room(database_path.parent, 2 * (pages - empty) * size)
        connection.execute("PRAGMA auto_vacuum = INCREMENTAL")
        connection.execute("VACUUM")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def give_back_space(database_path: Path) -> bool:
    """Give a few of the pages that deletions left empty back to the disk; whether more are left.

    One call holds other writers up for about 20 ms, also in a file of 1 GB. `KEPT_PAGES` stay,
    since the next edit would only ask for them again.
    """
    with closing(sqlite3.connect(database_path, timeout=30, isolation_level=None)) as connection:

        def free() -> int:
            return int(connection.execute("PRAGMA freelist_count").fetchone()[0]) - KEPT_PAGES

        if (before := free()) <= 0:
            return False
        # Each row that is fetched gives one page back.
        connection.execute(f"PRAGMA incremental_vacuum({min(before, STEP_PAGES)})").fetchall()
        # No step forward, as while `auto_vacuum` is not set yet: there is no use in going on.
        return 0 < free() < before


def _is_compact(database_path: Path) -> bool:
    with closing(sqlite3.connect(database_path)) as connection:
        return bool(connection.execute("PRAGMA auto_vacuum").fetchone()[0])


def prepare_local_database(database_path: Path) -> str | None:
    """Give a new or older profile the form of this build; a current one is only read.

    The upgrade is committed before the file is made smaller. Without room for that the program
    works all the same, and the next start tries again.
    """
    if local_schema_revision(database_path) != CURRENT_REVISION:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with connect(database_path):
            # A new or restored file has no write-ahead log yet. An upgrade cut off with a
            # rollback journal beside the file could not be backed up until the next start.
            pass
        # Measured: what is rewritten takes at most the size of the file once more.
        require_room(database_path.parent, database_path.stat().st_size)
        _migrate(database_path)
    if not _is_compact(database_path):
        try:
            _compact(database_path)
        except (sqlite3.Error, OSError) as error:
            if not storage_full(error):
                raise
            LOGGER.warning("No room to make the database smaller; the next start tries again.")
    return local_schema_revision(database_path)
