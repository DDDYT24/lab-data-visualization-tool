"""Tables pasted or typed in the research workspace, read like a TSV file.

The grid has no clipboard paste (a commercial feature of MUI X Data Grid), so a paste arrives
here as text, and a typed grid as its cells. The adapter gives the table the canonical headers
of its type, writes it as the TSV the importer already reads (``parse_sources``), and returns
the plan that reads it. A pasted table and the same TSV file therefore give the same revision,
apart from the source name and the batch label.
"""

from __future__ import annotations

import csv
import io
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_preparation import (
    LIMITS,
    TABLE_FIELDS,
    PreparationPlan,
    RoleMapping,
    TableBlock,
    TableStep,
    fail,
)

#: The source name of a pasted table; the browser shows it as "Pasted table".
PASTED_NAME = "pasted-table.tsv"
#: The header of the row column when the paste leaves it blank.
ROW_HEADERS = {"grouped": "Factor B", "xy": "X"}
Label = Annotated[str, Field(min_length=1, max_length=64)]


class TableRequest(ResearchModel):
    table_type: Literal["column", "grouped", "xy"]
    text: Annotated[str, Field(max_length=LIMITS["singleFileBytes"])] | None = None
    cells: Annotated[list[list[str]], Field(max_length=LIMITS["aggregateRows"] + 1)] | None = None
    replicates: Literal["experimental_units", "technical_repeats", "repeated_units"] = (
        "experimental_units"
    )
    unit: Label = "unspecified"
    x_unit: Label = "unspecified"

    @model_validator(mode="after")
    def one_source(self) -> TableRequest:
        if (self.text is None) == (self.cells is None):
            raise ValueError("Send either the pasted text or the typed cells.")
        if self.table_type == "column" and self.replicates == "repeated_units":
            raise ValueError("The rows of a column table are its units.")
        return self


def grid(request: TableRequest) -> list[list[str]]:
    """The table as rows of cells, rectangular, without trailing blank rows or columns."""
    if request.text is not None:
        try:
            rows = list(
                csv.reader(
                    io.StringIO(request.text.removeprefix("﻿"), newline=""),
                    delimiter="\t",
                    strict=True,
                )
            )
        except csv.Error as exc:
            raise PreparationError(
                "invalid-csv", "The pasted table could not be read.", file=PASTED_NAME
            ) from exc
    else:
        rows = [list(row) for row in request.cells or []]
    # A copied spreadsheet range ends with a line break, and typed grids keep spare cells.
    while rows and not any(cell.strip() for cell in rows[-1]):
        rows.pop()
    width = max((len(row) for row in rows), default=0)
    rows = [row + [""] * (width - len(row)) for row in rows]
    while width and not any(row[width - 1].strip() for row in rows):
        width -= 1
        rows = [row[:width] for row in rows]
    if width > LIMITS["columnsPerFile"]:
        fail("column-limit", "A file has more than 128 columns.")
    return rows


def canonical(table_type: str, header: list[str]) -> tuple[list[str], str | None, list[TableBlock]]:
    """Name every column. A blank header, or the one to its left repeated, continues a block.

    So does the name this gives that column (``WT (2)`` after ``WT``), so a canonical table,
    shown in the grid and read again, keeps its blocks.
    """
    labels = [cell.strip() for cell in header]
    row_field = None
    if table_type != "column":
        row_field = labels.pop(0) or ROW_HEADERS[table_type]
        if row_field in TABLE_FIELDS:
            fail("reshape-collision", "A column is named like a field the table writes.")
    blocks: list[tuple[str, list[str]]] = []
    for label in labels:
        following = f"{blocks[-1][0]} ({len(blocks[-1][1]) + 1})" if blocks else None
        if blocks and label in ("", blocks[-1][0], following):
            blocks[-1][1].append(str(following))
        elif not label:
            fail("table-block-label", "Name the first column of each group in the header row.")
        elif any(name == label for name, _ in blocks):
            fail(
                "table-duplicate-block",
                f"{label} appears twice; keep its columns next to each other.",
                block=label,
            )
        else:
            blocks.append((label, [label]))
    if not blocks:
        fail("table-block-label", "Name the first column of each group in the header row.")
    headers = ([row_field] if row_field else []) + [
        column for _, columns in blocks for column in columns
    ]
    if len(set(headers)) != len(headers) or any(name.startswith("__labviz_") for name in headers):
        fail("invalid-columns", "Headers must be non-empty, unique and not reserved.")
    return headers, row_field, [TableBlock(label=name, columns=columns) for name, columns in blocks]


def tsv(headers: list[str], body: list[list[str]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(body)
    return output.getvalue()


def read_pasted(request: TableRequest) -> dict[str, Any]:
    """The table's cells and, once its headers can be named, its TSV and the plan that reads it.

    A table that cannot be read yet comes back with its cells and the refusal, so the grid
    shows what was pasted and it can be corrected there.
    """
    try:
        rows = grid(request)
    except PreparationError as error:
        return {"cells": [], "table": None, "refusal": error.body()}
    try:
        if len(rows) < 2:
            fail("empty-input", "No measurement rows were found.")
        headers, row_field, blocks = canonical(request.table_type, rows[0])
    except PreparationError as error:
        return {"cells": rows, "table": None, "refusal": error.body()}
    body = rows[1:]
    step = TableStep(
        kind="table_to_long",
        table_type=request.table_type,
        blocks=blocks,
        row_field=row_field,
        replicates=request.replicates,
    )
    mapping = RoleMapping(
        value="value",
        group="group",
        sample="sample",
        experimental_unit="unit",
        technical_repeat="repeat" if request.replicates == "technical_repeats" else None,
        factor_b=row_field if request.table_type == "grouped" else None,
        x=row_field if request.table_type == "xy" else None,
        x_unit=request.x_unit if request.table_type == "xy" else "unspecified",
        default_unit=request.unit,
    )
    # The units are declared, so the analysis is by unit (P13).
    plan = PreparationPlan(mapping=mapping, steps=[step], analysis_unit="experimental_unit")
    return {
        "cells": [headers, *body],
        "table": {
            "name": PASTED_NAME,
            "headers": headers,
            "rows": body,
            "text": tsv(headers, body),
            "plan": plan.model_dump(mode="json", by_alias=True),
        },
        "refusal": None,
    }


def saved_table(raw: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any] | None:
    """The table a revision was pasted or typed from, to edit again; None for files."""
    steps = plan["steps"]
    if (
        [source["name"] for source in raw["sources"]] != [PASTED_NAME]
        or len(steps) != 1
        or steps[0]["kind"] != "table_to_long"
    ):
        return None
    headers = [name for name in raw["columns"] if not name.startswith("__labviz_")]
    mapping = plan["mapping"]
    return {
        "tableType": steps[0]["tableType"],
        "replicates": steps[0]["replicates"],
        "unit": mapping["defaultUnit"],
        "xUnit": mapping["xUnit"],
        "batchLabel": raw["rows"][0]["cells"]["__labviz_batch"],
        "cells": [headers, *([row["cells"][name] for name in headers] for row in raw["rows"])],
    }
