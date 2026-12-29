"""How times, storage modes and failures of jobs stand in the rows of the local database."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_at(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def iso_now() -> str:
    return iso_at(utc_now())


def expires_in(seconds: int) -> str:
    return iso_at(utc_now() + timedelta(seconds=seconds))


#: The storage mode of a saved project that has no imported file. V2.5 and V2.6 do not know it:
#: their project list leaves such a project out, where one without a quick plot would fail it.
TABLE_MODE = "saved-table"
#: Before the mode of a project that was deleted and can still be restored; `expires_at` is its end.
DELETED = "deleted:"
RESTORABLE = timedelta(days=30)
#: What is set aside when it is deleted: a project that is listed.
LISTED = (
    "(storage_mode IN ('saved-cloud', 'local', 'saved-table') AND EXISTS "
    "(SELECT 1 FROM jobs WHERE project_id = projects.id AND stage = 'ready'))"
)
SET_ASIDE = f"storage_mode LIKE '{DELETED}%'"


def saved_mode(source_json: str, mode: str) -> str:
    """The mode a project is saved in: `mode` for an imported file, else `TABLE_MODE`."""
    return mode if json.loads(source_json).get("kind", "file") == "file" else TABLE_MODE


def error_text(code: str | None, params: Mapping[str, str | int] | None) -> str | None:
    """The code of a failed job for its column, with the values its text needs when it has any.

    The message keeps a column of its own, so an earlier version, which shows a code it does not
    know by the message, still reads the job.
    """
    return json.dumps({"code": code, "params": params}, ensure_ascii=False) if params else code


def job_row(row: sqlite3.Row) -> dict[str, Any]:
    job = {**row, "error_params": None}
    if (job["error_code"] or "").startswith("{"):
        stored = json.loads(job["error_code"])
        job |= {"error_code": stored["code"], "error_params": stored["params"]}
    return job
