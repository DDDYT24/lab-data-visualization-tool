"""Small immutable panel bindings; no full result decoding on ordinary layout saves."""

from __future__ import annotations

import json
from typing import Any

from .engine.layers import LAYERS

#: What a header keeps for the chart itself; a panel of a figure is told the rest.
HEADER_ONLY = {"xSignature", "ySignature", "spec", "firstPage", "firstPageVersion"}


def install_headers(connection: Any) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS research_panel_headers (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            header_json TEXT NOT NULL
        )
    """)


def scientific_header(result: dict[str, Any], revision: str) -> dict[str, Any]:
    observations = [point["observation"] for point in result["points"]]
    units = {row.get("experimentalUnit") for row in observations}
    kind = result["spec"]["kind"]
    return {
        "revisionId": revision,
        "spec": result["spec"],
        "kind": kind,
        "title": result["spec"]["title"],
        "unit": result["unit"],
        "observations": len(observations),
        "independentUnits": None if None in units else len(units),
        "resultSha256": result["resultSha256"],
        "xSignature": LAYERS[kind].x_signature(result),
        "ySignature": ["numeric", observations[0]["measurementType"], result["unit"]],
    }


def source_header(source: dict[str, Any]) -> dict[str, Any]:
    units = {row.get("experimentalUnit") for row in source["rows"]}
    return {
        **{
            key: source[key]
            for key in (
                "revisionId",
                "kind",
                "title",
                "unit",
                "resultSha256",
                "xSignature",
                "ySignature",
            )
        },
        # A count table has a row for each cell; its observations are the counts.
        "observations": source.get("observations", len(source["rows"])),
        "independentUnits": None if None in units else len(units),
    }


def remember_header(
    connection: Any, project_id: str, identifier: str, header: dict[str, Any]
) -> None:
    connection.execute(
        "INSERT OR IGNORE INTO research_panel_headers VALUES (?,?,?)",
        (identifier, project_id, json.dumps(header, ensure_ascii=False, allow_nan=False)),
    )
