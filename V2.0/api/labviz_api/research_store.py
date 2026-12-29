"""Additive SQLite sidecars with preview/apply and optimistic revision control."""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args
from uuid import uuid4

from .artifacts import MEDIA_TYPES, REFERENCES, local_artifact_store, pack, remember
from .engine.levels import ordered_levels, table_levels
from .local_schema import connect
from .persistence_types import storage_full
from .refusals import PreparationError
from .research_dataset import encode_raw, freeze_raw, load_raw, version_sources
from .research_preparation import paired_table, prepare, table_groups
from .research_tables import is_chart_table
from .saved_work import content, table_plan
from .storage.base import ObjectIntegrityError
from .table_rules import ChartTableType

if TYPE_CHECKING:
    from .parquet import ParquetArtifact


LOGGER = logging.getLogger(__name__)
#: What a page says of a row whose role is not mapped; the snapshot has no such key.
ONLY_MAPPED: dict[str, dict[str, Any]] = {
    "observations": {"factorB": None, "xValue": None},
    "samples": {"factorB": None},
}
#: Before 2.9.5 a preview was plain text. One that waited while the program was changed has expired.
PACKED_DRAFT = "typeof(prepared_json)='blob'"


class ResearchStore:
    def __init__(self, database_path: Path) -> None:
        self.path = database_path
        self.artifacts = local_artifact_store(database_path)

    def connect(self) -> AbstractContextManager[sqlite3.Connection]:
        return connect(self.path)

    def current(self, project_id: str, *, prepared_only: bool = False) -> dict[str, Any] | None:
        columns = "r.id" if prepared_only else "r.*,h.future_json"
        with self.connect() as connection:
            row = connection.execute(
                f"""
                SELECT {columns} FROM research_heads h
                JOIN research_revisions r ON r.id=h.revision_id WHERE h.project_id=?
            """,
                (project_id,),
            ).fetchone()
            if row is None:
                return None
            prepared = self.prepared(connection, project_id, row["id"])
            return dict(row) | {"prepared_json": prepared}

    def revision(
        self, connection: sqlite3.Connection, project_id: str, revision_id: str
    ) -> sqlite3.Row:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM research_revisions WHERE project_id=? AND id=?",
            (project_id, revision_id),
        ).fetchone()
        if row is None:
            raise PreparationError("research-conflict", "Reload the applied research revision.")
        return row

    def raw(
        self, connection: sqlite3.Connection, project_id: str, revision_id: str
    ) -> dict[str, Any]:
        """Return the parsed sources a revision was prepared from."""
        version = self.revision(connection, project_id, revision_id)["dataset_version_id"]
        return load_raw(connection, self.artifacts, version)

    def text(self, digest: str, gone: PreparationError | None = None) -> str:
        """A packed text that a row names; `gone` is told when its row was deleted meanwhile."""
        try:
            return self.artifacts.read_text(digest)
        except (FileNotFoundError, ObjectIntegrityError, UnicodeDecodeError) as error:
            if gone is not None and not self._named(digest):
                raise gone from error
            raise PreparationError(
                "saved-data-damaged", "The saved data cannot be read."
            ) from error

    def _named(self, digest: str) -> bool:
        with self.connect() as connection:
            return any(
                connection.execute(f"SELECT 1 FROM {table} WHERE {column}=?", (digest,)).fetchone()
                for table, column in REFERENCES
                if column == "packed_sha256"
            )

    def kept(self, connection: sqlite3.Connection, project_id: str, revision_id: str) -> str | None:
        """The snapshot kept of a revision, also one that a later version prepared: to show it.

        One that is lost or damaged on the disk counts as not kept: it is computed again.
        """
        row = connection.execute(
            "SELECT p.packed_sha256 FROM research_prepared p "
            "JOIN research_revisions r ON r.id=p.revision_id WHERE r.project_id=? AND r.id=?",
            (project_id, revision_id),
        ).fetchone()
        if row is None:
            return None
        try:
            return self.text(row["packed_sha256"])
        except PreparationError:
            LOGGER.warning("The snapshot of revision %s is lost or damaged.", revision_id)
            return None

    def prepared(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        revision_id: str,
        *,
        keep: bool = True,
    ) -> str:
        """Return a revision's prepared snapshot to compute from, and keep it when it was not.

        It is kept at once, in a transaction of its own; a full disk is no error. Without `keep`
        nothing is written, for a chart that is not saved.
        """
        plan = table_plan(self.revision(connection, project_id, revision_id)["plan_json"])
        if (kept := self.kept(connection, project_id, revision_id)) is not None:
            return kept
        text = snapshot(prepare(self.raw(connection, project_id, revision_id), plan))
        if keep:
            try:
                self.keep(connection, revision_id, pack(text))
                connection.commit()
            except Exception as error:
                if not storage_full(error):
                    raise
                connection.rollback()
        return text

    def keep(self, connection: sqlite3.Connection, revision_id: str, packed: bytes) -> None:
        digest = remember(connection, self.artifacts, packed, media_type=MEDIA_TYPES["packed"])
        connection.execute(
            "INSERT OR REPLACE INTO research_prepared (revision_id,packed_sha256) VALUES (?,?)",
            (revision_id, digest),
        )

    # For callers above storage, which hold no connection. A revision never changes, so what is
    # read of one in several steps belongs together.

    def head(self, project_id: str) -> str | None:
        """The current revision of a project's data."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT revision_id FROM research_heads WHERE project_id=?", (project_id,)
            ).fetchone()
        return row["revision_id"] if row else None

    def require_head(self, project_id: str, expected: str | None) -> None:
        with self.connect() as connection:
            self.check_head(connection, project_id, expected)

    def read_revision(self, project_id: str, revision_id: str) -> sqlite3.Row:
        with self.connect() as connection:
            return self.revision(connection, project_id, revision_id)

    def read_raw(self, project_id: str, revision_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            return self.raw(connection, project_id, revision_id)

    def read_prepared(self, project_id: str, revision_id: str, *, keep: bool = True) -> str:
        """The snapshot to compute from; one not kept yet is written, unless `keep` is false."""
        with self.connect() as connection:
            return self.prepared(connection, project_id, revision_id, keep=keep)

    def read_shown(self, project_id: str, revision_id: str) -> dict[str, Any]:
        """The snapshot to show, which a later version may have prepared."""
        with self.connect() as connection:
            text = self.kept(connection, project_id, revision_id)
            if text is None:
                text = self.prepared(connection, project_id, revision_id)
        return dict(json.loads(text))

    def staged(self, project_id: str, token: str) -> str:
        """The prepared snapshot of a preview that was not applied yet."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT prepared_json FROM research_drafts "
                f"WHERE project_id=? AND token=? AND {PACKED_DRAFT}",
                (project_id, token),
            ).fetchone()
        if row is None:
            raise PreparationError("preview-expired", "This preview has expired. Preview again.")
        return zlib.decompress(row["prepared_json"]).decode()

    def page(
        self, project_id: str, revision_id: str | None, kind: str, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Some observations or samples of the current revision, and how many there are."""
        head = self.head(project_id)
        if head is None or head != revision_id:
            raise PreparationError("research-conflict", "The revision changed. Reload research.")
        rows = self.read_shown(project_id, head)[kind]
        return [ONLY_MAPPED[kind] | row for row in rows[offset : offset + limit]], len(rows)

    def dataset(self, project_id: str, revision_id: str) -> dict[str, Any]:
        """Which stored table a revision was prepared from, and the files that table came from."""
        with self.connect() as connection:
            version = self.revision(connection, project_id, revision_id)["dataset_version_id"]
            (digest,) = connection.execute(
                "SELECT content_sha256 FROM dataset_versions WHERE id=?", (version,)
            ).fetchone()
            return {
                "datasetVersionId": version,
                "contentSha256": digest,
                "sources": version_sources(connection, version),
            }

    def sample_namespace(self, project_id: str) -> str | None:
        """What the sample ids of the current data are made from; one value, not the snapshot."""
        with self.connect() as connection:
            current = connection.execute(
                "SELECT v.namespace FROM research_heads h "
                "JOIN research_revisions r ON r.id=h.revision_id "
                "JOIN dataset_versions v ON v.id=r.dataset_version_id "
                "WHERE h.project_id=?",
                (project_id,),
            ).fetchone()
        return current["namespace"] if current else None

    def insert_revision(
        self,
        connection: sqlite3.Connection,
        *,
        revision_id: str,
        project_id: str,
        parent_id: str | None,
        raw: dict[str, Any],
        dataset: ParquetArtifact,
        plan: dict[str, Any],
        packed: bytes,
        created_at: str,
    ) -> None:
        """Record an applied revision; ``dataset`` is ``encode_raw(raw)``, built unlocked, as is
        ``packed``, its snapshot."""
        version_id = freeze_raw(connection, self.artifacts, project_id, raw, dataset)
        connection.execute(
            "INSERT INTO research_revisions "
            "(id,project_id,parent_id,dataset_version_id,plan_json,created_at) "
            "VALUES (?,?,?,?,?,?)",
            (
                revision_id,
                project_id,
                parent_id,
                version_id,
                json.dumps(plan, sort_keys=True),
                created_at,
            ),
        )
        self.keep(connection, revision_id, packed)

    @staticmethod
    def check_head(connection: sqlite3.Connection, project_id: str, expected: str | None) -> None:
        row = connection.execute(
            "SELECT revision_id FROM research_heads WHERE project_id=?",
            (project_id,),
        ).fetchone()
        actual = row["revision_id"] if row else None
        if actual != expected:
            raise PreparationError(
                "research-conflict", "The research revision changed. Reload and preview again."
            )

    def stage(
        self, project_id: str, expected: str | None, raw: dict[str, Any], prepared: dict[str, Any]
    ) -> str:
        """Keep a preview until it is applied; its snapshot is packed already as a revision's is."""
        token = uuid4().hex
        sources = json.dumps(raw, allow_nan=False, separators=(",", ":"))
        packed = pack(snapshot(prepared))
        view = stored_view(prepared)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.check_head(connection, project_id, expected)
            old = connection.execute(
                "SELECT token FROM research_drafts WHERE project_id=?", (project_id,)
            ).fetchone()
            if old:
                connection.execute("DELETE FROM research_public_views WHERE id=?", (old["token"],))
            connection.execute(
                """
                INSERT INTO research_drafts
                (project_id,token,expected_revision,raw_json,prepared_json)
                VALUES (?,?,?,?,?)
                ON CONFLICT(project_id) DO UPDATE SET token=excluded.token,
                expected_revision=excluded.expected_revision,raw_json=excluded.raw_json,
                prepared_json=excluded.prepared_json
            """,
                (project_id, token, expected, sources, packed),
            )
            connection.execute(
                "INSERT INTO research_public_views (id,project_id,data_json) VALUES (?,?,?)",
                (token, project_id, view),
            )
        return token

    def save(
        self, project_id: str, expected: str | None, raw: dict[str, Any], prepared: dict[str, Any]
    ) -> str:
        """What `stage` and `apply` do together, for data that nobody looks at in between.

        Nothing is written as a draft, which of a large table is many times its stored size.
        """
        dataset, packed = encode_raw(raw), pack(snapshot(prepared))
        view = stored_view(prepared)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.check_head(connection, project_id, expected)
            revision = self._advance(
                connection, project_id, expected, raw, dataset, prepared["plan"], packed
            )
            # A preview that was looked at was of the data before.
            connection.execute(
                "DELETE FROM research_public_views WHERE id IN "
                "(SELECT token FROM research_drafts WHERE project_id=?)",
                (project_id,),
            )
            connection.execute("DELETE FROM research_drafts WHERE project_id=?", (project_id,))
            connection.execute(
                "INSERT INTO research_public_views (id,project_id,data_json) VALUES (?,?,?)",
                (revision, project_id, view),
            )
        return revision

    def apply(self, project_id: str, token: str, expected: str | None) -> str:
        # A token names one staged draft, so its sources can be encoded before locking.
        with self.connect() as connection:
            staged = connection.execute(
                "SELECT d.raw_json,d.prepared_json,json_extract(v.data_json,'$.plan') AS plan "
                "FROM research_drafts d JOIN research_public_views v ON v.id=d.token "
                f"WHERE d.project_id=? AND d.token=? AND {PACKED_DRAFT}",
                (project_id, token),
            ).fetchone()
        raw = json.loads(staged["raw_json"]) if staged else None
        dataset = encode_raw(raw) if raw else None
        plan = json.loads(staged["plan"]) if staged else {}
        packed = staged["prepared_json"] if staged else None
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.check_head(connection, project_id, expected)
            draft = connection.execute(
                "SELECT expected_revision FROM research_drafts WHERE project_id=? AND token=?",
                (project_id, token),
            ).fetchone()
            if (
                raw is None
                or dataset is None
                or packed is None
                or draft is None
                or draft["expected_revision"] != expected
            ):
                raise PreparationError(
                    "preview-expired", "Preview this plan again before applying."
                )
            revision = self._advance(connection, project_id, expected, raw, dataset, plan, packed)
            connection.execute(
                "INSERT INTO research_public_views (id,project_id,data_json) "
                "SELECT ?,project_id,data_json "
                "FROM research_public_views WHERE id=? AND project_id=?",
                (revision, token, project_id),
            )
            connection.execute("DELETE FROM research_public_views WHERE id=?", (token,))
            connection.execute("DELETE FROM research_drafts WHERE project_id=?", (project_id,))
        return revision

    def _advance(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        expected: str | None,
        raw: dict[str, Any],
        dataset: ParquetArtifact,
        plan: dict[str, Any],
        packed: bytes,
    ) -> str:
        """Record new data after the current revision and make them the current ones."""
        revision = uuid4().hex
        # A counts or survival table is kept beside the measurements, which stay the head.
        beside = is_chart_table(plan)
        data = self.measurements(connection, project_id, expected) if expected and beside else None
        self.insert_revision(
            connection,
            revision_id=revision,
            project_id=project_id,
            parent_id=data or expected,
            raw=raw,
            dataset=dataset,
            plan=plan,
            packed=packed,
            created_at=datetime.now(UTC).isoformat(),
        )
        if data is None:
            # With the measurements undone the table is the head, and they can be redone still.
            future = self.undone_measurements(connection, project_id) if expected and beside else []
            connection.execute(
                """
                INSERT INTO research_heads (project_id,revision_id,future_json)
                VALUES (?,?,?)
                ON CONFLICT(project_id) DO UPDATE
                SET revision_id=excluded.revision_id,future_json=excluded.future_json
            """,
                (project_id, revision, json.dumps(future)),
            )
        elif expected and data != expected:
            # Before 2.7 such a table took the head. It gives it back, as undoing it does.
            self.set_head(connection, project_id, data, [expected])
        return revision

    def move(self, project_id: str, expected: str, direction: str) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.check_head(connection, project_id, expected)
            row = connection.execute(
                """
                SELECT r.parent_id,h.future_json FROM research_heads h
                JOIN research_revisions r ON h.revision_id=r.id WHERE h.project_id=?
            """,
                (project_id,),
            ).fetchone()
            if direction == "undo":
                target = row["parent_id"]
                if target is None:
                    raise PreparationError(
                        "no-undo", "There is no earlier applied research revision."
                    )
                self.set_head(connection, project_id, target, [expected])
            else:
                future = json.loads(row["future_json"])
                if not future:
                    raise PreparationError("no-redo", "There is no research revision to redo.")
                connection.execute(
                    "UPDATE research_heads SET revision_id=?,future_json=? WHERE project_id=?",
                    (future[0], json.dumps(future[1:]), project_id),
                )
            connection.execute("DELETE FROM research_drafts WHERE project_id=?", (project_id,))

    @staticmethod
    def set_head(
        connection: sqlite3.Connection, project_id: str, target: str, undone: list[str]
    ) -> None:
        """Go back to an earlier revision; those undone can be redone, the first of them first."""
        (future,) = connection.execute(
            "SELECT future_json FROM research_heads WHERE project_id=?", (project_id,)
        ).fetchone()
        connection.execute(
            "UPDATE research_heads SET revision_id=?,future_json=? WHERE project_id=?",
            (target, json.dumps([*undone, *json.loads(future)]), project_id),
        )

    def undone_measurements(self, connection: sqlite3.Connection, project_id: str) -> list[str]:
        """What can be redone, from the first measurements on.

        A table undone before them is left out: redoing it would hide the one saved now.
        """
        (stored,) = connection.execute(
            "SELECT future_json FROM research_heads WHERE project_id=?", (project_id,)
        ).fetchone()
        future: list[str] = json.loads(stored)
        for at, revision_id in enumerate(future):
            row = self.revision(connection, project_id, revision_id)
            if not is_chart_table(content(row["plan_json"])):
                return future[at:]
        return []

    def measurements(
        self, connection: sqlite3.Connection, project_id: str, revision_id: str
    ) -> str | None:
        """The revision itself, or the nearest one before it, that holds measurements."""
        at: str | None = revision_id
        while at is not None:
            row = self.revision(connection, project_id, at)
            if not is_chart_table(content(row["plan_json"])):
                return at
            at = row["parent_id"]
        return None


def saved_tables(connection: sqlite3.Connection, project_id: str) -> dict[str, Any]:
    """The counts and the survival table of a project: of each the current or else the last one.

    `laterTables`, absent when none, counts the kinds that only a later version can open.
    """
    rows = connection.execute(
        "SELECT r.id, json_extract(r.plan_json,'$.steps[0].tableType') AS kind "
        "FROM research_revisions r LEFT JOIN research_heads h ON h.revision_id=r.id "
        "WHERE r.project_id=? AND r.plan_json LIKE '%\"chart_table\"%' "
        "AND json_extract(r.plan_json,'$.steps[0].kind')='chart_table' "
        "ORDER BY h.revision_id IS NULL, r.created_at DESC, r.rowid DESC",
        (project_id,),
    )
    found: dict[str, str] = {}
    for row in rows:
        found.setdefault(row["kind"], row["id"])
    known = sorted(found.keys() & set(get_args(ChartTableType)))
    later = len(found) - len(known)
    return {"tables": [{"tableType": kind, "revisionId": found[kind]} for kind in known]} | (
        {"laterTables": later} if later else {}
    )


def snapshot(prepared: dict[str, Any]) -> str:
    return json.dumps(prepared, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _labels(observations: list[dict[str, Any]], field: str) -> list[str]:
    """Every label of a role as first met, which is the order a new chart has."""
    found = (item.get(field) for item in observations)
    return list(dict.fromkeys(str(label) for label in found if label is not None))


@lru_cache(maxsize=32)
def _snapshot_labels(
    store: ResearchStore, project_id: str, revision_id: str, field: str
) -> tuple[str, ...]:
    """Read from a revision's whole snapshot, which never changes."""
    return tuple(_labels(store.read_shown(project_id, revision_id)["observations"], field))


#: In a stored view: its levels have the order of the table.
LEVELS_OF_TABLE = "levelsOfTable"


def _table_levels(observations: list[dict[str, Any]]) -> list[Any]:
    return ordered_levels(table_levels(observations), "table")


@lru_cache(maxsize=32)
def _snapshot_levels(store: ResearchStore, project_id: str, revision_id: str) -> tuple[Any, ...]:
    return tuple(_table_levels(store.read_shown(project_id, revision_id)["observations"]))


def _listed_groups(store: ResearchStore, project_id: str, data: dict[str, Any]) -> list[Any]:
    """The groups of a stored view in the order of the table; 2.6 stored them sorted."""
    if "groups" not in data:  # 2.5 did not list them.
        met = _snapshot_labels(store, project_id, data["revisionId"], "group")
        return table_groups(data["plan"], list(met))
    groups: list[Any] = data["groups"]
    # A table of pairs came later than the sorting, and its groups are its times.
    if paired_table(data) or len(groups) < 2 or groups != sorted(groups):
        return groups
    # The first rows are in the view, and mostly have them all.
    found = _labels(data["observations"], "group")
    if len(found) < len(groups):
        found = list(_snapshot_labels(store, project_id, data["revisionId"], "group"))
    return table_groups(data["plan"], list(found))


def _listed_levels(store: ResearchStore, project_id: str, data: dict[str, Any]) -> list[Any]:
    """The levels of factor B in the order of the table; before 2.9 they were stored sorted."""
    levels: list[Any] = data.get("levels", [])
    if "levels" in data and (len(levels) < 2 or levels != sorted(levels)):  # 2.5 had no list.
        return levels
    if data["previewSampled"]:
        return list(_snapshot_levels(store, project_id, data["revisionId"]))
    return _table_levels(data["observations"])


def listed_labels(prepared: dict[str, Any]) -> dict[str, list[Any]]:
    """The groups in the order of the table, the levels of factor B and the times of the readings,
    which a chart can name."""
    observations = prepared["observations"]
    # A chart names two of them; those of a long time course are no list to choose from.
    times = _labels(observations, "time")[:50]
    return ({"times": times} if times else {}) | {
        # Of a table of pairs, a chart that is not of pairs shows the times as its groups.
        "groups": table_groups(
            prepared["plan"],
            list(_labels(observations, "time" if paired_table(prepared) else "group")),
        ),
        "levels": _table_levels(observations),
    }


def present(prepared: dict[str, Any], *, revision: str | None = None) -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "supported": True,
        "revisionId": revision,
        "sources": prepared["sources"],
        "columns": prepared["columns"],
        "summary": prepared["summary"],
        "plan": prepared["plan"],
        "history": prepared["history"],
        "samples": prepared["samples"][:200],
        "observations": prepared["observations"][:100],
        **listed_labels(prepared),
        **({"xKind": prepared["xKind"]} if "xKind" in prepared else {}),
        "displayedObservations": min(100, len(prepared["observations"])),
        "displayedSamples": min(200, len(prepared["samples"])),
        "previewSampled": len(prepared["observations"]) > 100,
    }


def current_view(store: ResearchStore, project_id: str) -> dict[str, Any]:
    """The current data, and the counts and survival tables kept beside it.

    `measurementsId` is the current revision but where a table still holds the head, as 2.6 left it.
    """
    view = data_view(store, project_id)
    head = view["revisionId"]
    with store.connect() as connection:
        return (
            view
            | saved_tables(connection, project_id)
            | {"measurementsId": head and store.measurements(connection, project_id, head)}
        )


def stored_view(prepared: dict[str, Any]) -> str:
    """What `data_view` reads, marked: before 2.9.5 the levels were stored sorted."""
    return json.dumps(present(prepared) | {LEVELS_OF_TABLE: True}, allow_nan=False)


def data_view(store: ResearchStore, project_id: str) -> dict[str, Any]:
    with store.connect() as connection:
        compact = connection.execute(
            "SELECT r.id,r.parent_id,h.future_json,v.data_json "
            "FROM research_heads h JOIN research_revisions r ON r.id=h.revision_id "
            "JOIN research_public_views v ON v.id=r.id AND v.project_id=h.project_id "
            "WHERE h.project_id=?",
            (project_id,),
        ).fetchone()
    if compact is not None:
        data = json.loads(compact["data_json"])
        data["revisionId"] = compact["id"]
        data["groups"] = _listed_groups(store, project_id, data)
        if not data.pop(LEVELS_OF_TABLE, False):
            data["levels"] = _listed_levels(store, project_id, data)
        return {
            "schemaVersion": 1,
            "supported": True,
            "revisionId": compact["id"],
            "canUndo": compact["parent_id"] is not None,
            "canRedo": bool(json.loads(compact["future_json"])),
            "data": data,
        }
    with store.connect() as connection:
        row = connection.execute(
            "SELECT r.id,r.parent_id,h.future_json FROM research_heads h "
            "JOIN research_revisions r ON r.id=h.revision_id WHERE h.project_id=?",
            (project_id,),
        ).fetchone()
    if row is None:
        return {
            "schemaVersion": 1,
            "supported": True,
            "revisionId": None,
            "canUndo": False,
            "canRedo": False,
            "data": None,
        }
    return {
        "schemaVersion": 1,
        "supported": True,
        "revisionId": row["id"],
        "canUndo": row["parent_id"] is not None,
        "canRedo": bool(json.loads(row["future_json"])),
        "data": present(store.read_shown(project_id, row["id"]), revision=row["id"]),
    }
