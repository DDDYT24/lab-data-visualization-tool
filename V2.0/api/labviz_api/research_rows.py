"""Research observations, lineage, processing steps and analyses as queryable rows.

A prepared revision is one JSON snapshot, so finding the observations of one sample, the
ones in one state, or every observation that came from one source row meant parsing all
of it. Each applied revision now also writes its contents as rows, indexed by state,
sample and source row. The snapshot stays as the cache that charts read whole; the rows
are what pages, filters and provenance queries read.

Columns mirror ``research_preparation.prepare`` field for field, so a row rebuilds the
exact object the snapshot holds, except that ``factorB`` and ``xValue`` read as null where
the snapshot has none: a revision has them only when it maps their roles (and none before
migration 0111).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

#: Snapshot keys ``prepare`` writes only when their role is mapped; their rows hold null otherwise.
MAPPED_ONLY = frozenset({"factorB", "xValue"})
#: (snapshot key, column) in the order ``prepare`` writes an observation.
OBSERVATION_FIELDS = (
    ("id", "observation_id"),
    ("sampleId", "sample_id"),
    ("sampleLabel", "sample_label"),
    ("experimentalUnit", "experimental_unit"),
    ("group", "group_label"),
    ("factorB", "factor_b_label"),
    ("time", "time_label"),
    ("xValue", "x_value"),
    ("batch", "batch"),
    ("technicalRepeat", "technical_repeat"),
    ("pairKey", "pair_key"),
    ("unit", "unit"),
    ("state", "state"),
    ("value", "value"),
    ("limit", "limit_value"),
    ("reportedText", "reported_text"),
    ("reportedUnit", "reported_unit"),
    ("measurementType", "measurement_type"),
    ("role", "role"),
    ("notes", "notes"),
    ("recordLink", "record_link"),
    ("exclusionReason", "exclusion_reason"),
)
SAMPLE_FIELDS = (
    ("id", "sample_id"),
    ("label", "label"),
    ("experimentalUnit", "experimental_unit"),
    ("parentSample", "parent_sample"),
    ("group", "group_label"),
    ("factorB", "factor_b_label"),
)
LINEAGE_FIELDS = (
    ("sourceId", "source_id"),
    ("sheet", "sheet"),
    ("row", "source_row"),
    ("column", "source_column"),
)
Fields = tuple[tuple[str, str], ...]


def _columns(*before: str, fields: Fields = ()) -> tuple[str, ...]:
    return (*before, *(column for _, column in fields))


#: Every table a revision has rows in, with its columns beside ``revision_id``.
TABLES = {
    "research_observations": _columns("ordinal", fields=OBSERVATION_FIELDS),
    "research_samples": _columns("ordinal", fields=SAMPLE_FIELDS),
    "research_lineage": _columns("observation_ordinal", "ordinal", fields=LINEAGE_FIELDS),
    "research_steps": _columns(
        "ordinal", "kind", "step_json", "input_rows", "output_rows", "algorithm_version"
    ),
    "research_analyses": _columns(
        "analysis_unit",
        "observation_count",
        "sample_count",
        "independent_unit_count",
        "included_observed",
        "excluded",
        "analysis_n",
        "mean",
        "summary_json",
    ),
}


def value(item: dict[str, Any], key: str) -> Any:
    return item.get(key) if key in MAPPED_ONLY else item[key]


def write_rows(
    connection: sqlite3.Connection,
    revision_id: str,
    prepared: dict[str, Any],
    *,
    observation_fields: Fields = OBSERVATION_FIELDS,
    sample_fields: Fields = SAMPLE_FIELDS,
) -> None:
    """Record a prepared revision's contents; a revision is written once.

    Migration 0104 backfills existing revisions through this function with the fields its
    tables had then, so later columns do not break an upgrade that starts before them.
    """
    columns = ",".join(column for _, column in observation_fields)
    marks = ",".join("?" for _ in observation_fields)
    connection.executemany(
        f"INSERT INTO research_observations (revision_id,ordinal,{columns}) VALUES (?,?,{marks})",
        (
            (revision_id, ordinal, *(value(item, key) for key, _ in observation_fields))
            for ordinal, item in enumerate(prepared["observations"])
        ),
    )
    connection.executemany(
        "INSERT INTO research_lineage (revision_id,observation_ordinal,ordinal,source_id,sheet,"
        "source_row,source_column) VALUES (?,?,?,?,?,?,?)",
        (
            (revision_id, ordinal, index, *(ref[key] for key, _ in LINEAGE_FIELDS))
            for ordinal, item in enumerate(prepared["observations"])
            for index, ref in enumerate(item["lineage"])
        ),
    )
    sample_columns = ",".join(column for _, column in sample_fields)
    sample_marks = ",".join("?" for _ in sample_fields)
    connection.executemany(
        f"INSERT INTO research_samples (revision_id,ordinal,{sample_columns}) "
        f"VALUES (?,?,{sample_marks})",
        (
            (revision_id, ordinal, *(value(item, key) for key, _ in sample_fields))
            for ordinal, item in enumerate(prepared["samples"])
        ),
    )
    connection.executemany(
        "INSERT INTO research_steps (revision_id,ordinal,kind,step_json,input_rows,output_rows,"
        "algorithm_version) VALUES (?,?,?,?,?,?,?)",
        (
            (
                revision_id,
                ordinal,
                item["step"]["kind"],
                json.dumps(item["step"], sort_keys=True),
                item["inputRows"],
                item["outputRows"],
                item["algorithmVersion"],
            )
            for ordinal, item in enumerate(prepared["history"])
        ),
    )
    summary = prepared["summary"]
    connection.execute(
        "INSERT INTO research_analyses (revision_id,analysis_unit,observation_count,sample_count,"
        "independent_unit_count,included_observed,excluded,analysis_n,mean,summary_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            revision_id,
            summary["analysisUnit"],
            summary["observations"],
            summary["samples"],
            summary["independentUnits"],
            summary["includedObserved"],
            summary["excluded"],
            summary["analysisN"],
            summary["mean"],
            json.dumps(summary, allow_nan=False, sort_keys=True),
        ),
    )


def copy_rows(connection: sqlite3.Connection, source_revision: str, revision_id: str) -> None:
    """Give a copied revision its own rows, for a project duplicated with its history."""
    for table, columns in TABLES.items():
        listed = ",".join(columns)
        connection.execute(
            f"INSERT INTO {table} (revision_id,{listed}) "
            f"SELECT ?,{listed} FROM {table} WHERE revision_id=?",
            (revision_id, source_revision),
        )


def observation_page(
    connection: sqlite3.Connection, revision_id: str, offset: int, limit: int
) -> list[dict[str, Any]]:
    columns = ",".join(column for _, column in OBSERVATION_FIELDS)
    rows = connection.execute(
        f"SELECT ordinal,{columns} FROM research_observations WHERE revision_id=? "
        "ORDER BY ordinal LIMIT ? OFFSET ?",
        (revision_id, limit, offset),
    ).fetchall()
    if not rows:
        return []
    lineage: dict[int, list[dict[str, Any]]] = {row[0]: [] for row in rows}
    for item in connection.execute(
        "SELECT observation_ordinal,source_id,sheet,source_row,source_column "
        "FROM research_lineage WHERE revision_id=? AND observation_ordinal BETWEEN ? AND ? "
        "ORDER BY observation_ordinal,ordinal",
        (revision_id, rows[0][0], rows[-1][0]),
    ):
        lineage[item[0]].append(
            {key: item[index + 1] for index, (key, _) in enumerate(LINEAGE_FIELDS)}
        )
    page = []
    for row in rows:
        values = dict(zip((key for key, _ in OBSERVATION_FIELDS), row[1:], strict=True))
        reason = values.pop("exclusionReason")
        page.append(values | {"lineage": lineage[row[0]], "exclusionReason": reason})
    return page


def sample_page(
    connection: sqlite3.Connection, revision_id: str, offset: int, limit: int
) -> list[dict[str, Any]]:
    columns = ",".join(column for _, column in SAMPLE_FIELDS)
    return [
        dict(zip((key for key, _ in SAMPLE_FIELDS), row, strict=True))
        for row in connection.execute(
            f"SELECT {columns} FROM research_samples WHERE revision_id=? "
            "ORDER BY ordinal LIMIT ? OFFSET ?",
            (revision_id, limit, offset),
        )
    ]


def count(connection: sqlite3.Connection, revision_id: str, kind: str) -> int:
    table = "research_observations" if kind == "observations" else "research_samples"
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE revision_id=?", (revision_id,)
        ).fetchone()[0]
    )
