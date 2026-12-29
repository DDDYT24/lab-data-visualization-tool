"""Tables pasted or typed in the research workspace, read like a TSV file.

The grid adapter writes a TSV and a preparation plan for the existing source importer.
Measurement tables use the canonical headers as columns. Chart table plans keep their
headers separately so the TSV can use unique, positional columns.
"""

from __future__ import annotations

import csv
import hashlib
import io
from typing import Annotated, Any, Literal, cast, get_args

from pydantic import Field, model_validator

from .dates import DateOrder, date_text, read_date
from .refusals import PreparationError
from .research_contract import ResearchModel
from .research_preparation import (
    ExclusionDecision,
    PreparationPlan,
    PrismOrigin,
    RoleMapping,
    TableStep,
    WorkbookOrigin,
)
from .table_labels import unread_labels
from .table_rules import (
    ERROR_KINDS,
    LIMITS,
    LINE_BREAK,
    MAX_DATA_ROWS,
    MAX_LABELS,
    NUMERIC_HEADER,
    PASTED_NAME,
    ChartTableStep,
    ChartTableType,
    DecimalSign,
    LabelCells,
    LabelRole,
    Replicates,
    StruckCells,
    by_group,
    canonical,
    chart_columns,
    fail,
    no_value,
    read_chart_grid,
    source_cells,
    stable_id,
    struck_values,
    without_signs,
)

Label = Annotated[str, Field(min_length=1, max_length=64)]
#: Tables that are kept for a chart of their own.
CHART_TABLES = get_args(ChartTableType)
GridCells = Annotated[list[list[str]], Field(max_length=LIMITS["aggregateRows"] + 1)]


def short_list(labels: list[str], between: str) -> str:
    """The first three names, and how many more there are."""
    more = f" +{len(labels) - 3}" if len(labels) > 3 else ""
    return between.join(labels[:3]) + more


class ExcludedCell(ResearchModel):
    """A value left out by hand, at the cell it is in now. Row 0 is the header."""

    row: Annotated[int, Field(ge=0)]
    column: Annotated[int, Field(ge=0)]
    reason: Annotated[str, Field(min_length=1, max_length=2000)]


class LongColumns(ResearchModel):
    group: str
    value: str


class TableCells(ResearchModel):
    """A grid nobody has said anything of yet."""

    cells: GridCells
    #: What the user says of the rows directly below the names, and the names as written.
    #: None for a row that the user has not said anything of yet.
    roles: Annotated[list[LabelRole | None], Field(max_length=MAX_LABELS + 1)] | None = None
    names: LabelCells | None = None
    #: Rows that the user has said are data, so that they are not asked about.
    data_rows: Annotated[list[LabelCells], Field(max_length=MAX_DATA_ROWS)] = Field(
        default_factory=list
    )


class TableRequest(ResearchModel):
    table_type: Literal["column", "grouped", "xy", "contingency", "survival"]
    cells: GridCells
    replicates: Replicates = "experimental_units"
    unit: Label = "unspecified"
    x_unit: Label = "unspecified"
    #: The browser's word for a blank row header, in the user's language.
    row_header: Label | None = None
    #: Their values are excluded; a counts or survival table leaves them out of its result.
    struck: StruckCells = Field(default_factory=list)
    #: The reason written for them, in the user's language.
    struck_reason: Label = "Excluded in Prism"
    #: The reason a reading without its partner is left out of pairs, in the user's language.
    unpaired_reason: Label = "No partner"
    #: The grid moves them with their cells; ids are of one table and cannot be carried over.
    excluded: Annotated[list[ExcludedCell], Field(max_length=LIMITS["aggregateRows"])] = Field(
        default_factory=list
    )
    origin: PrismOrigin | None = None
    workbook: WorkbookOrigin | None = None
    #: Asked for by the user: empty the cells that hold a word for "no value".
    clear_words: bool = False
    #: Rows below the names that look like labels, and that the user has said are data.
    data_rows: Annotated[list[LabelCells], Field(max_length=MAX_DATA_ROWS)] = Field(
        default_factory=list
    )
    #: Asked for by the user: a long table as one column per group, by these headers.
    long: LongColumns | None = None
    #: Asked for by the user: take currency, percent and thousands out of the numbers, which
    #: have this decimal sign. The cells that come back are plain, and the grid shows them.
    decimal_sign: DecimalSign | None = None
    #: Asked for by the user: write the dates in X with their year first, read in this order.
    date_order: DateOrder | None = None

    @model_validator(mode="after")
    def units_have_rows(self) -> TableRequest:
        if self.table_type == "column" and self.replicates == "repeated_units":
            raise ValueError("The rows of a column table are its units.")
        if self.table_type != "column" and self.replicates == "paired_rows":
            raise ValueError("Only the rows of a column table are pairs.")
        if self.date_order and self.table_type != "xy":
            raise ValueError("Only an XY table has dates to read.")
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


def tsv(headers: list[str], body: list[list[str]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(body)
    return output.getvalue()


def labels_open(request: TableRequest, rows: list[list[str]]) -> bool:
    """Whether rows below the names may be labels and nobody has said how they are read.
    Prism keeps names and units apart from its values, so its tables have no such rows."""
    return (
        request.table_type not in CHART_TABLES
        and request.origin is None
        and unread_labels(rows, request.data_rows)
    )


def read_pasted(request: TableRequest, namespace: str = "") -> dict[str, Any]:
    """The table's cells and, once its headers can be named, its TSV and the plan that reads it.

    A table that cannot be read yet comes back with its cells and the refusal, so the grid
    shows what was pasted and it can be corrected there.
    """
    try:
        rows = grid(request)
    except PreparationError as error:
        return {"cells": [], "table": None, "refusal": error.body()}
    if labels_open(request, rows):
        unread = PreparationError(
            "table-labels-open", "Say what the rows below the names are.", files=0
        )
        return {"cells": rows, "table": None, "refusal": unread.body()}
    marks: dict[str, Any] = {}
    if request.long:
        rows, request = read_long(request, rows, request.long)
        marks = {
            "marks": {
                "excluded": [item.model_dump() for item in request.excluded],
                "struck": request.struck,
            }
        }
    if request.date_order:
        for row in rows[1:]:
            if row and (value := read_date(row[0], request.date_order)) is not None:
                row[0] = date_text(value)
    if request.clear_words and request.table_type not in CHART_TABLES:
        start = int(request.table_type != "column")
        rows[1:] = [
            [*row[:start], *("" if no_value(cell) else cell for cell in row[start:])]
            for row in rows[1:]
        ]
    units = {}
    if request.decimal_sign and len(rows) > 1 and request.table_type not in CHART_TABLES:
        rows, percent = without_signs(
            rows, request.decimal_sign, int(request.table_type == "grouped")
        )
        first = [] if request.table_type == "column" else [percent.pop(0)]
        units = {
            name: True in found and False not in found
            for name, found in (("unit", percent), ("xUnit", first))
            if name == "unit" or request.table_type == "xy"
        }
    result = read_rows(request, rows, namespace) | marks
    if any(units.values()):
        result["percent"] = [name for name, found in units.items() if found]
    if rows and rows[0] and all(NUMERIC_HEADER.fullmatch(cell.strip()) for cell in rows[0]):
        result["notice"] = "numericHeader"
    return result


def read_long(
    request: TableRequest, rows: list[list[str]], long: LongColumns
) -> tuple[list[list[str]], TableRequest]:
    """The table with one column per group, and the marks at the places its values went to."""
    try:
        header = canonical("column", rows[0] if rows else [])[0]
        group, value = header.index(long.group), header.index(long.value)
    except (PreparationError, ValueError):
        return rows, request
    # The buttons name only columns that can be read so.
    if (found := by_group(header, rows[1:], group, value)) is None:
        return rows, request
    excluded = [
        item.model_copy(update={"row": to[0], "column": to[1]})
        for item in request.excluded
        if item.column == value and (to := found.moved.get(item.row))
    ]
    struck = [
        list(to)
        for row, column in request.struck
        if column == value and (to := found.moved.get(row))
    ]
    return found.rows, request.model_copy(update={"excluded": excluded, "struck": struck})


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
                        # Kept as sent, though these tables have none; pairs are of columns only.
                        replicates=cast(Any, request.replicates),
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
        headers, row_field, blocks = canonical(
            table_type, rows[0], request.row_header, request.replicates
        )
    except PreparationError as error:
        return {"cells": rows, "table": None, "refusal": error.body()}
    body = rows[1:]
    reasons = excluded_cells(request, rows)
    if request.replicates in ERROR_KINDS:
        # What is left out is a mean, with its error; an error alone cannot be.
        means = {headers.index(block.columns[0]) for block in blocks}
        reasons = {at: reason for at, reason in reasons.items() if at[1] in means}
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
    paired, with_x = request.replicates == "paired_rows", request.table_type == "xy"
    given = next((kind for kind in ERROR_KINDS if kind == request.replicates), None)
    mapping = RoleMapping(
        value="value",
        group=None if paired else "group",
        time="group" if paired else None,
        pair="unit" if paired else None,
        sample=None if given else "sample",
        experimental_unit=None if given else "unit",
        error="error" if given else None,
        error_kind=given,
        n="n" if any(len(block.columns) == 3 for block in blocks) and given else None,
        technical_repeat="repeat" if request.replicates == "technical_repeats" else None,
        factor_b=row_field if request.table_type == "grouped" else None,
        x=row_field if with_x else None,
        x_unit=request.x_unit if with_x else "unspecified",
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
        analysis_unit="observation" if given else "experimental_unit",
        missing_reason=request.unpaired_reason if paired else None,
        workbook=request.workbook,
        data_rows=request.data_rows or None,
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
            ("dataRows", plan.get("dataRows")),
            ("workbook", plan.get("workbook")),
            ("struck", struck),
            ("struckReason", reason if struck else None),
            ("excluded", [item for item in out if item["reason"] != reason]),
        )
        if value
    }
