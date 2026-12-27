"""The form of a local profile: the only place that creates or alters its tables."""

from __future__ import annotations

import sqlite3


def columns_of(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
