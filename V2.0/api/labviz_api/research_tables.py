"""Tables pasted or typed in the research workspace, read like a TSV file.

The grid adapter writes a TSV and a preparation plan for the existing source importer.
Measurement tables use the canonical headers as columns. Chart table plans keep their
headers separately so the TSV can use unique, positional columns.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .engine.stats.methods.contingency import count_matrix
from .engine.stats.methods.survival import survival_rows
from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_preparation import (
    LIMITS,
    TABLE_FIELDS,
    ChartTableStep,
    ChartTableType,
    ExclusionDecision,
    PreparationPlan,
    PrismOrigin,
    RoleMapping,
    StruckCells,
    TableBlock,
    TableStep,
    WorkbookOrigin,
    fail,
    stable_id,
)

#: The source name of a pasted table; the browser shows it as "Pasted table".
PASTED_NAME = "pasted-table.tsv"
#: The header of the row column when the table leaves it blank and the request names none.
ROW_HEADERS = {"grouped": "Factor B", "xy": "X"}
#: A group's label is its first column's header (``TableBlock.label``).
HEADER_LENGTH = 255
Label = Annotated[str, Field(min_length=1, max_length=64)]
GridCells = Annotated[list[list[str]], Field(max_length=LIMITS["aggregateRows"] + 1)]
#: A line break inside a cell would move every later row to another line of the TSV, so
#: lineage and refusals would no longer name the grid's rows.
LINE_BREAK = re.compile(r"\r\n|\r|\n")
NUMERIC_HEADER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def short_list(labels: list[str], between: str) -> str:
    """The first three names, and how many more there are."""
    more = f" +{len(labels) - 3}" if len(labels) > 3 else ""
    return between.join(labels[:3]) + more


class ExcludedCell(ResearchModel):
    """A value left out by hand, at the cell it is in now. Row 0 is the header."""

    row: Annotated[int, Field(ge=0)]
    column: Annotated[int, Field(ge=0)]
    reason: Annotated[str, Field(min_length=1, max_length=2000)]


class TableRequest(ResearchModel):
    table_type: Literal["column", "grouped", "xy", "contingency", "survival"]
    cells: GridCells
    replicates: Literal["experimental_units", "technical_repeats", "repeated_units"] = (
        "experimental_units"
    )
    unit: Label = "unspecified"
    x_unit: Label = "unspecified"
    #: The browser's word for a blank row header, in the user's language.
    row_header: Label | None = None
    #: Their values are excluded; a counts or survival table leaves them out of its result.
    struck: StruckCells = Field(default_factory=list)
    #: The reason written for them, in the user's language.
    struck_reason: Label = "Excluded in Prism"
    #: The grid moves them with their cells; ids are of one table and cannot be carried over.
    excluded: Annotated[list[ExcludedCell], Field(max_length=LIMITS["aggregateRows"])] = Field(
        default_factory=list
    )
    origin: PrismOrigin | None = None
    workbook: WorkbookOrigin | None = None

    @model_validator(mode="after")
    def units_have_rows(self) -> TableRequest:
        if self.table_type == "column" and self.replicates == "repeated_units":
            raise ValueError("The rows of a column table are its units.")
        return self


def grid(request: TableRequest) -> list[list[str]]:
    """The table as rows of cells, rectangular, without trailing blank rows or columns."""
    # Half of a character is no text; the app words the error (``half_character_handler``).
    "".join(map("".join, request.cells)).encode()
    width = 0
    height = 0
    limit = LIMITS["columnsPerFile"]
    for index, row in enumerate(request.cells, 1):
        # Spare spreadsheet cells do not count toward the limit. Locate the last
        # populated cell before copying, sanitizing or padding any rows.
        for column in range(len(row), 0, -1):
            if row[column - 1].strip():
                if column > limit:
                    fail("column-limit", f"A table can have at most {limit} columns.")
                width = max(width, column)
                height = index
                break
    return [
        [LINE_BREAK.sub(" ", cell) for cell in row[:width]] + [""] * max(0, width - len(row))
        for row in request.cells[:height]
    ]


def canonical(
    table_type: str, header: list[str], row_header: str | None = None
) -> tuple[list[str], str | None, list[TableBlock]]:
    """Name every column. A blank header, or the one to its left repeated, continues a block.

    So does the name this gives that column (``WT (2)`` after ``WT``), so a canonical table,
    shown in the grid and read again, keeps its blocks. A real group named ``WT (2)`` right
    after ``WT`` is therefore read as a replicate of WT.
    """
    labels = [cell.strip() for cell in header]
    if any(len(label) > HEADER_LENGTH for label in labels):
        fail("table-header-length", "Shorten each header to 255 characters or fewer.")
    row_field = None
    if table_type != "column":
        row_field = labels.pop(0) or row_header or ROW_HEADERS[table_type]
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


def struck_values(
    rows: list[list[str]], struck: Sequence[Sequence[int]], first: int
) -> list[tuple[int, int]]:
    """The named cells below the header, from column ``first`` on, that hold a value."""
    return sorted(
        {
            (row, column)
            for row, column in struck
            if 1 <= row < len(rows)
            and first <= column < len(rows[row])
            and rows[row][column].strip()
        }
    )


def without_struck_counts(
    rows: list[list[str]], struck: Sequence[Sequence[int]]
) -> list[list[str]]:
    """The count table as if its struck counts were not there.

    A group or an outcome whose every count is struck out is gone as a whole, and the table of
    the others is a table of its own. A single struck count is unknown: a zero would claim that
    nothing was observed, and leaving out its group or its outcome would drop counts nobody
    struck and test another question. Such a table is refused.
    """
    out = struck_values(rows, struck, 1)
    if not out:
        return rows
    kept = {
        (row, column)
        for row, cells in enumerate(rows)
        for column, cell in enumerate(cells)
        if row and column and cell.strip()
    }.difference(out)
    gone_rows = {row for row, _ in out} - {row for row, _ in kept}
    gone_columns = {column for _, column in out} - {column for _, column in kept}
    for row, column in out:
        if row not in gone_rows and column not in gone_columns:
            group, outcome = rows[0][column].strip() or "?", rows[row][0].strip() or "?"
            fail(
                "contingency-struck",
                f"The count of {outcome} in {group} is struck out; the test needs every count.",
                group=group,
                outcome=outcome,
            )
    return [
        [cell for column, cell in enumerate(cells) if column not in gone_columns]
        for row, cells in enumerate(rows)
        if row not in gone_rows
    ]


def count_table(
    rows: list[list[str]], row_header: str | None, struck: Sequence[Sequence[int]] = ()
) -> dict[str, Any]:
    """M3 grid columns are groups (A), and rows are outcomes (B)."""
    entered = rows
    rows = without_struck_counts(rows, struck)
    if len(rows) < 2 or not any(cell.strip() for row in rows[1:] for cell in row[1:]):
        fail("contingency-empty", "Enter counts before running a test.")
    headers = [cell.strip() for cell in rows[0]]
    if any(len(header.strip()) > HEADER_LENGTH for header in entered[0]):
        fail("table-header-length", "Shorten each header to 255 characters or fewer.")
    groups = headers[1:]
    if not all(groups) or len(set(groups)) != len(groups):
        fail("invalid-columns", "Group headers must be non-empty and unique.")
    body = rows[1:]
    outcomes = [row[0].strip() for row in body]
    for row_number, row in enumerate(entered[1:], start=2):
        if not row[0].strip():
            fail("table-row-label", "Enter an outcome in the first column.", row=row_number)
    if len(set(outcomes)) != len(outcomes):
        fail("contingency-outcomes", "Each outcome must have a unique label.")
    counts = count_matrix(tuple(zip(*(row[1:] for row in body), strict=True)))
    corner, *names = (cell.strip() for cell in entered[0])
    return {
        "cells": [
            [corner or row_header or ROW_HEADERS["grouped"], *names],
            *([row[0].strip(), *row[1:]] for row in entered[1:]),
        ],
        "table": {"groups": groups, "outcomes": outcomes, "counts": counts},
        "refusal": None,
    }


def survival_table(rows: list[list[str]], struck: Sequence[Sequence[int]] = ()) -> dict[str, Any]:
    """Each row describes one subject followed to an event or a censoring time.

    A subject with a struck value is left out whole, from the number at risk on: without its
    time or its event it says nothing, and kept as censored it would claim a follow-up.
    """
    if not rows:
        fail("empty-input", "No measurement rows were found.")
    header = [cell.strip().lower() for cell in rows[0]]
    if len(header) != 3 or set(header) != {"time", "event", "group"}:
        fail("survival-columns", "Use three columns named time, event and group.")
    time, event, group = (header.index(name) for name in ("time", "event", "group"))
    out = {row for row, _ in struck_values(rows, struck, 0)}
    kept = [number for number in range(1, len(rows)) if number not in out]
    subjects = [(rows[number][time], rows[number][event], rows[number][group]) for number in kept]
    try:
        values = survival_rows(subjects)
    except PreparationError as error:
        # The method counts the rows it was given; the grid shows the struck ones as well.
        if "row" in error.params:
            error.params["row"] = kept[int(error.params["row"]) - 2] + 1
        raise
    return {"cells": [header, *rows[1:]], "table": {"rows": values}, "refusal": None}


def read_pasted(request: TableRequest, namespace: str = "") -> dict[str, Any]:
    """The table's cells and, once its headers can be named, its TSV and the plan that reads it.

    A table that cannot be read yet comes back with its cells and the refusal, so the grid
    shows what was pasted and it can be corrected there.
    """
    try:
        rows = grid(request)
    except PreparationError as error:
        return {"cells": [], "table": None, "refusal": error.body()}
    result = read_rows(request, rows, namespace)
    if rows and rows[0] and all(NUMERIC_HEADER.fullmatch(cell.strip()) for cell in rows[0]):
        result["notice"] = "numericHeader"
    return result


def excluded_cells(request: TableRequest, rows: list[list[str]]) -> dict[tuple[int, int], str]:
    """The reason of every value left out, struck out or by hand; the user's own reason wins."""
    first = 0 if request.table_type == "column" else 1
    by_hand = {(item.row, item.column): item.reason for item in request.excluded}
    reasons = dict.fromkeys(struck_values(rows, request.struck, first), request.struck_reason)
    reasons |= {at: by_hand[at] for at in struck_values(rows, list(by_hand), first)}
    return dict(sorted(reasons.items()))


def unplaced(
    request: TableRequest, placed: dict[tuple[int, int], str] | None = None
) -> dict[str, Any]:
    """Names the cells left out by hand that hold no measurement, so none is dropped unsaid."""
    cells = sorted({(item.row, item.column) for item in request.excluded} - set(placed or {}))
    if not cells:
        return {}
    return {"exclusionNotice": {"code": "exclusions-unplaced", "cells": [list(at) for at in cells]}}


def read_rows(request: TableRequest, rows: list[list[str]], namespace: str) -> dict[str, Any]:
    table_type = request.table_type
    try:
        if table_type == "contingency" or table_type == "survival":
            result = read_chart_grid(rows, table_type, request.row_header, request.struck)
            headers, *body = result["cells"]
            columns = chart_columns(len(headers))
            plan = PreparationPlan(
                mapping=RoleMapping(
                    value=columns[0], default_unit=request.unit, x_unit=request.x_unit
                ),
                steps=[
                    ChartTableStep(
                        kind="chart_table",
                        table_type=table_type,
                        headers=headers,
                        replicates=request.replicates,
                        struck=[list(at) for at in struck_values(rows, request.struck, 0)],
                    )
                ],
                # As for measurement tables: the next grid the user saves starts from this plan.
                analysis_unit="experimental_unit",
                workbook=request.workbook,
            )
            result["source"] = {
                "name": PASTED_NAME,
                "text": tsv(columns, body),
                "plan": plan.model_dump(mode="json", by_alias=True),
            }
            return result | unplaced(request)
        if len(rows) < 2:
            fail("empty-input", "No measurement rows were found.")
        headers, row_field, blocks = canonical(table_type, rows[0], request.row_header)
    except PreparationError as error:
        return {"cells": rows, "table": None, "refusal": error.body()}
    body = rows[1:]
    reasons = excluded_cells(request, rows)
    text = tsv(headers, body)
    source = stable_id(namespace, hashlib.sha256(text.encode()).hexdigest())
    by_hand = {(item.row, item.column) for item in request.excluded}
    step = TableStep(
        kind="table_to_long",
        table_type=table_type,
        blocks=blocks,
        row_field=row_field,
        replicates=request.replicates,
        origin=request.origin,
        struck_reason=request.struck_reason if set(reasons) - by_hand else None,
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
        # The label the table's batch was given (``parse_sources``).
        batch="__labviz_batch",
    )
    # The units are declared, so the analysis is by unit (P13).
    plan = PreparationPlan(
        mapping=mapping,
        steps=[step],
        # Under the ids the import gives the cells.
        exclusions=[
            ExclusionDecision(
                observation_id=stable_id(stable_id(source, str(row + 1)), headers[column]),
                reason=reason,
            )
            for (row, column), reason in reasons.items()
        ],
        analysis_unit="experimental_unit",
        workbook=request.workbook,
    )
    return {
        "cells": [headers, *body],
        "table": {
            "name": PASTED_NAME,
            "text": text,
            "plan": plan.model_dump(mode="json", by_alias=True),
        },
        "refusal": None,
    } | unplaced(request, reasons)


def read_chart_grid(
    cells: list[list[str]],
    kind: ChartTableType,
    row_header: str | None = None,
    struck: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    if kind == "contingency":
        return count_table(cells, row_header, struck)
    return survival_table(cells, struck)


def chart_columns(width: int) -> list[str]:
    # The first count-table heading may coincide with a group label.
    return [f"column_{index + 1}" for index in range(width)]


def source_cells(raw: dict[str, Any], columns: list[str]) -> list[list[str]]:
    return [[row["cells"][column] for column in columns] for row in raw["rows"]]


def validate_chart_source(raw: dict[str, Any], step: ChartTableStep) -> None:
    columns = chart_columns(len(step.headers))
    if raw["columns"][:-2] != columns or [source["name"] for source in raw["sources"]] != [
        PASTED_NAME
    ]:
        detail = "Save the chart table from its grid."
        fail("invalid-research-plan", detail, detail=detail)
    cells = [step.headers, *source_cells(raw, columns)]
    read_chart_grid(cells, step.table_type, struck=step.struck)


def from_table(plan: dict[str, Any]) -> bool:
    """True when the plan reads a table first; any later steps (a filter) are the user's."""
    return bool(plan["steps"]) and plan["steps"][0]["kind"] in {"table_to_long", "chart_table"}


def table_columns(plan: dict[str, Any]) -> list[str]:
    """The columns of the grid a measurement table was read from, as the import names them."""
    step = plan["steps"][0]
    row_field = [step["rowField"]] if step["rowField"] else []
    return [*row_field, *(column for block in step["blocks"] for column in block["columns"])]


def is_chart_table(plan: dict[str, Any]) -> bool:
    """Whether a revision keeps a counts or survival table, which holds no measurements."""
    return bool(plan["steps"]) and plan["steps"][0]["kind"] == "chart_table"


def saved_table(raw: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any] | None:
    """The table a revision was pasted or typed from, to edit again; None for files."""
    steps = plan["steps"]
    if [source["name"] for source in raw["sources"]] != [PASTED_NAME] or not from_table(plan):
        return None
    columns = [name for name in raw["columns"] if not name.startswith("__labviz_")]
    mapping = plan["mapping"]
    reason = steps[0].get("struckReason")
    reasons = {item["observationId"]: item["reason"] for item in plan["exclusions"]}
    out = [
        {"row": line, "column": column, "reason": reasons[cell]}
        for line, row in enumerate(raw["rows"], 1)
        for column, name in enumerate(columns)
        if reasons and (cell := stable_id(row["id"], name)) in reasons
    ]
    # Those the user has taken back since are no longer struck out.
    struck = steps[0].get("struck") or [
        [item["row"], item["column"]] for item in out if item["reason"] == reason
    ]
    return {
        "tableType": steps[0]["tableType"],
        "replicates": steps[0]["replicates"],
        "unit": mapping["defaultUnit"],
        "xUnit": mapping["xUnit"],
        "batchLabel": raw["rows"][0]["cells"]["__labviz_batch"],
        "cells": [steps[0].get("headers", columns), *source_cells(raw, columns)],
    } | {
        name: value
        for name, value in (
            ("origin", steps[0].get("origin")),
            ("workbook", plan.get("workbook")),
            ("struck", struck),
            ("struckReason", reason if struck else None),
            ("excluded", [item for item in out if item["reason"] != reason]),
        )
        if value
    }
