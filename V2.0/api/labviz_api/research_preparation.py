"""Bounded, deterministic research preparation; raw cells are never overwritten."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Annotated, Any, Literal, NamedTuple, NoReturn

from pydantic import Field, model_validator

from .dates import DateOrder, date_order, date_text, either_order, means_date, read_date
from .engine.stats.units import unit_mean
from .prism_files import letter
from .refusals import PreparationError
from .research_contract import ResearchModel
from .table_rules import (
    ERROR_KINDS,
    GIVEN_FIELDS,
    LIMITS,
    MAX_BLOCKS,
    MAX_DATA_ROWS,
    MAX_LABELS,
    TABLE_FIELDS,
    ChartTableStep,
    ErrorKind,
    LabelCells,
    LabelRole,
    Replicates,
    TableBlock,
    fail,
    is_number,
    no_value,
    plain_number,
    refuse_cell,
    refuse_names,
    refuse_no_value,
    short,
    stable_id,
    validate_chart_source,
    with_points,
)

STATES = {
    "observed",
    "missing",
    "not_measured",
    "failed",
    "below_detection",
    "below_quantification",
    "out_of_range",
    "saturated",
}
UNITS = {
    "V": ("voltage", "1"),
    "mV": ("voltage", "0.001"),
    "uV": ("voltage", "0.000001"),
    "s": ("time", "1"),
    "min": ("time", "60"),
    "h": ("time", "3600"),
    "g": ("mass", "1"),
    "mg": ("mass", "0.001"),
    "ug": ("mass", "0.000001"),
    "L": ("volume", "1"),
    "mL": ("volume", "0.001"),
    "uL": ("volume", "0.000001"),
    "mol/L": ("concentration", "1"),
    "mmol/L": ("concentration", "0.001"),
    "umol/L": ("concentration", "0.000001"),
}


#: What a mapping says when nobody named the unit.
UNSPECIFIED_UNIT = "unspecified"


class RoleMapping(ResearchModel):
    value: str
    sample: str | None = None
    experimental_unit: str | None = None
    parent_sample: str | None = None
    group: str | None = None
    factor_b: str | None = None
    time: str | None = None
    x: str | None = None
    x_unit: str = UNSPECIFIED_UNIT
    batch: str | None = None
    technical_repeat: str | None = None
    pair: str | None = None
    unit: str | None = None
    default_unit: str = UNSPECIFIED_UNIT
    state: str | None = None
    limit: str | None = None
    #: The values are means: the column of their errors, what these are, and that of their n.
    error: str | None = Field(default=None, exclude_if=lambda value: value is None)
    error_kind: ErrorKind | None = Field(default=None, exclude_if=lambda value: value is None)
    n: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reported: str | None = None
    measurement_type: str | None = None
    role: str | None = None
    notes: str | None = None
    record_link: str | None = None

    @model_validator(mode="after")
    def check_errors(self) -> RoleMapping:
        if (self.error is None) != (self.error_kind is None) or (self.n and not self.error):
            raise ValueError("Name the column of the errors and say what they are.")
        return self


class FilterStep(ResearchModel):
    kind: Literal["filter"]
    field: str
    values: Annotated[list[str], Field(min_length=1, max_length=1000)]
    keep: bool = True


class ConvertStep(ResearchModel):
    kind: Literal["convert_unit"]
    value_field: str
    unit_field: str
    to_unit: str
    limit_field: str | None = None


class WideStep(ResearchModel):
    kind: Literal["wide_to_long"]
    fields: Annotated[list[str], Field(min_length=1, max_length=128)]
    name_field: str
    value_field: str


class LongStep(ResearchModel):
    kind: Literal["long_to_wide"]
    index_fields: Annotated[list[str], Field(min_length=1, max_length=128)]
    name_field: str
    value_field: str


class PrismOrigin(ResearchModel):
    """The Prism file and data table a table was opened from, while its cells are unchanged."""

    file: Annotated[str, Field(min_length=1, max_length=255)]
    table: Annotated[str, Field(min_length=1, max_length=255)]


class LabelReading(ResearchModel):
    """The names of a workbook and the rows below them, as they stood when the user confirmed what
    each row is and how the columns are named. It holds for these very cells only."""

    rows: Annotated[list[LabelCells], Field(min_length=2, max_length=MAX_LABELS + 2)]
    roles: Annotated[list[LabelRole], Field(min_length=1, max_length=MAX_LABELS + 1)]
    names: LabelCells

    @model_validator(mode="after")
    def one_role_each(self) -> LabelReading:
        if len(self.rows) != len(self.roles) + 1:
            raise ValueError("Each row below the names has one role.")
        return self


class WorkbookOrigin(ResearchModel):
    """The version of a linked workbook that the data were read from: a name, never a path."""

    file: Annotated[str, Field(pattern=r"^[^\\/:]+$", max_length=255)]
    #: None for a text file, which has no sheets.
    sheet: Annotated[str, Field(min_length=1, max_length=255)] | None = None
    #: The row of the column names.
    header_row: Annotated[int, Field(ge=1, le=LIMITS["aggregateRows"] + 1)] = 1
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    #: Cells were changed in LabViz since they were read.
    edited: bool = Field(default=False, exclude_if=lambda value: not value)
    #: How the user has said its names and the rows below them are read.
    labels: LabelReading | None = Field(default=None, exclude_if=lambda value: value is None)


class TableStep(ResearchModel):
    """A column, grouped or XY table, read cell by cell into one row per value.

    Columns: one group per block, its rows the experimental units. Grouped: factor A in the
    blocks, factor B in ``row_field``. XY: data sets in the blocks, a numeric x in
    ``row_field``. The replicate columns of a block are separate experimental units, technical
    repeats of one unit, or (grouped and XY) one unit each, measured in every row. Where the rows
    are pairs, the two columns are the times of the reading and each row is its own unit. In a
    table of means a block is a mean, its error and, where it is known, its n.
    """

    kind: Literal["table_to_long"]
    table_type: Literal["column", "grouped", "xy"]
    blocks: Annotated[list[TableBlock], Field(min_length=1, max_length=MAX_BLOCKS)]
    row_field: str | None = None
    replicates: Replicates = "experimental_units"
    #: Names the Prism table in each value's lineage. Row 1 of the table is its header row.
    origin: PrismOrigin | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The reason of the exclusions that stand for values struck out in Prism. The table is
    #: given back with those values struck out, so they stay out when it is edited again.
    struck_reason: Annotated[str, Field(min_length=1, max_length=64)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_layout(self) -> TableStep:
        if (self.table_type == "column") != (self.row_field is None):
            raise ValueError(
                "Grouped and XY tables read their rows from one column; columns do not."
            )
        if self.table_type == "column" and self.replicates == "repeated_units":
            raise ValueError("The rows of a column table are its units.")
        if self.table_type != "column" and self.replicates == "paired_rows":
            raise ValueError("Only the rows of a column table are pairs.")
        if len({block.label for block in self.blocks}) != len(self.blocks):
            raise ValueError("Each block needs its own label.")
        return self


Step = Annotated[
    FilterStep | ConvertStep | WideStep | LongStep | TableStep | ChartTableStep,
    Field(discriminator="kind"),
]


class ExclusionDecision(ResearchModel):
    observation_id: str
    reason: Annotated[str, Field(min_length=1, max_length=2000)]


class PreparationPlan(ResearchModel):
    schema_version: Literal[1] = 1
    mapping: RoleMapping
    steps: Annotated[list[Step], Field(max_length=30)] = Field(default_factory=list)
    #: A file can have many: the first wrong one is told.
    exclusions: list[ExclusionDecision] = Field(default_factory=list, fail_fast=True)
    analysis_unit: Literal["experimental_unit", "sample", "observation"] = "observation"
    validate_pairs: bool = False
    pair_times: Annotated[list[str], Field(max_length=2)] = Field(default_factory=list)
    #: Leaves out every observation without a value for this reason, and from charts those that
    #: lack what the chart needs: a group beside values with groups, an X, the other reading of a
    #: pair. A rule and not a list, so it holds after a filter too.
    missing_reason: Annotated[str, Field(min_length=1, max_length=200, pattern=r"\S")] | None = (
        Field(default=None, exclude_if=lambda value: value is None)
    )
    #: How dates such as 03/04/2026 are read in the files; no cell of the column settles it.
    date_order: DateOrder | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Where the data come from when they follow a workbook.
    workbook: WorkbookOrigin | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Rows near the names that look like units or comments, and that the user has said are data.
    data_rows: Annotated[list[LabelCells], Field(max_length=MAX_DATA_ROWS)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def chart_table_is_standalone(self) -> PreparationPlan:
        if any(isinstance(step, ChartTableStep) for step in self.steps) and (
            len(self.steps) != 1 or self.exclusions or self.validate_pairs or self.pair_times
        ):
            raise ValueError(
                "A chart table does not take preparation steps, exclusions or pairing."
            )
        return self


def source_reader(name: str, payload: bytes) -> Any:
    """The lines of a CSV, TSV or TXT file, read as strictly wherever such a file is taken."""
    if len(payload) > LIMITS["singleFileBytes"]:
        fail("single-file-limit", f"{name}: the file exceeds 50 MiB.", file=name)
    extension = Path(name).suffix.lower()
    if extension not in {".csv", ".tsv", ".txt"}:
        fail("unsupported-research-format", "Research stacking accepts CSV, TSV or TXT.")
    if b"\0" in payload:
        # UTF-16 without its mark decodes as UTF-8 with a NUL after each letter.
        fail("source-encoding", "Use UTF-8 CSV/TSV files.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PreparationError("source-encoding", "Use UTF-8 CSV/TSV files.") from exc
    # A text file does not say what separates its columns: tabs, as in a range copied
    # from a spreadsheet, when its first line holds one. Where the comma is the decimal sign,
    # Excel writes semicolons instead.
    first_line, _, rest = text.lstrip("\r\n").partition("\n")
    second_line = rest.lstrip("\r\n").partition("\n")[0]
    if extension == ".tsv" or (extension == ".txt" and "\t" in first_line):
        separator = "\t"
    elif ";" in first_line and ";" in second_line and "," not in first_line:
        separator = ";"
    else:
        separator = ","
    return csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)


def named_columns(header: list[str]) -> list[str]:
    """The header, its first column named when it has no name but others have one.

    R (``write.csv``) and pandas (``to_csv``) write the names of the rows so.
    """
    if header[0].strip() or len(header) == 1:
        return header
    names = ("Row", *(f"Row ({count})" for count in range(2, len(header) + 2)))
    return [next(name for name in names if name not in header), *header[1:]]


def parse_sources(
    namespace: str,
    files: list[tuple[str, bytes]],
    *,
    batch: str | None = None,
    names: Callable[[list[str]], list[str]] = named_columns,
) -> dict[str, Any]:
    """Stack the files. Each file is its batch unless ``batch`` names one (a pasted table).

    ``names`` gives the columns of a file their names from its header.
    """
    if not 1 <= len(files) <= LIMITS["filesPerImport"]:
        fail("file-count-limit", "Choose between one and five CSV/TSV files.")
    if sum(len(payload) for _, payload in files) > LIMITS["aggregateBytes"]:
        fail("aggregate-byte-limit", "The combined input exceeds 100 MiB.")
    sources: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    expected: list[str] | None = None
    hashes: set[str] = set()
    for name, payload in files:
        reader = source_reader(name, payload)
        digest = hashlib.sha256(payload).hexdigest()
        if digest in hashes:
            fail("duplicate-source", "The same source bytes were supplied more than once.")
        hashes.add(digest)
        try:
            # A workbook's rows above its column names come as blank lines, which keep Excel's
            # row numbers.
            # Excel writes an empty row there as commas alone.
            header = next(reader)
            while not "".join(header).strip():
                header = next(reader)
            lines: list[tuple[int, list[str]]] = []
            while True:
                physical_row = reader.line_num + 1
                values = next(reader, None)
                if values is None:
                    break
                if not values:
                    continue
                if len(values) != len(header):
                    fail(
                        "row-width",
                        f"{name}, row {physical_row}: column count differs.",
                        file=name,
                        row=physical_row,
                    )
                lines.append((physical_row, values))
                if len(rows) + len(lines) > LIMITS["aggregateRows"]:
                    fail("row-limit", "The combined input exceeds 100,000 rows.")
            # Excel also writes columns that were only formatted: no name and no value.
            empty = {
                at
                for at, field in enumerate(header)
                if not field.strip() and not any(values[at].strip() for _, values in lines)
            }
            kept = [at for at in range(len(header)) if at not in empty]
            columns = names([header[at] for at in kept])
            for at, field in zip(kept, columns, strict=True):
                if not field.strip():
                    fail(
                        "unnamed-column",
                        f"{name}: column {letter(at)} holds values but has no name.",
                        file=name,
                        column=letter(at),
                    )
            if len(set(columns)) != len(columns) or any(
                field.startswith("__labviz_") for field in columns
            ):
                fail("invalid-columns", "Headers must be unique and not reserved.")
            if len(columns) > LIMITS["columnsPerFile"]:
                fail("column-limit", "A file has more than 128 columns.")
            if expected is not None and columns != expected:
                fail("schema-mismatch", "Stacked files must have identical headers and order.")
            expected = columns
            source_id = stable_id(namespace, digest)
            sources.append({"id": source_id, "name": name, "sha256": digest, "bytes": len(payload)})
            first_row = len(rows)
            for physical_row, values in lines:
                cells = dict(zip(columns, (values[at] for at in kept), strict=True))
                cells["__labviz_source"] = name
                cells["__labviz_batch"] = batch or name
                rows.append(
                    {
                        "id": stable_id(source_id, str(physical_row)),
                        "cells": cells,
                        "origins": {
                            field: [
                                {
                                    "sourceId": source_id,
                                    "sheet": None,
                                    "row": physical_row,
                                    "column": field,
                                }
                            ]
                            for field in columns
                        },
                    }
                )
            if reader.dialect.delimiter == ";":
                own = rows[first_row:]
                table = with_points([[row["cells"][field] for field in columns] for row in own])
                for row, values in zip(own, table, strict=True):
                    row["cells"].update(zip(columns, values, strict=True))
        except (csv.Error, StopIteration) as exc:
            raise PreparationError(
                "invalid-csv", f"{name}: invalid or empty CSV/TSV.", file=name
            ) from exc
    if not rows:
        fail("empty-input", "No measurement rows were found.")
    return {
        "schemaVersion": 1,
        "namespace": namespace,
        "sources": sources,
        "columns": (expected or []) + ["__labviz_source", "__labviz_batch"],
        "rows": rows,
    }


def number(row: dict[str, Any], field: str, text: str | None = None) -> float | None:
    """The number of a field of a row, or ``text`` in its place; a refusal names its line.

    None for a blank cell and for a word that says there is no value.
    """
    value = row["cells"][field] if text is None else text
    if value.strip() == "" or (text is None and no_value(value)):
        return None
    if not is_number(value):
        # A field that a step wrote comes from no cell of its own.
        origins = row["origins"]
        line = next(refs for refs in (origins.get(field), *origins.values()) if refs)[0]["row"]
        cell = short(row["cells"][field].strip())
        fail(
            "invalid-number",
            f"Row {line}, {field}: {cell} is not a number.",
            row=line,
            field=field,
            cell=cell,
        )
    return plain_number(value)


class XValues(NamedTuple):
    #: The X of each row, by its id.
    values: dict[str, float | None]
    dates: bool


def x_values(rows: list[dict[str, Any]], field: str, order: DateOrder | None = None) -> XValues:
    """A column X: numbers, or dates where it holds more dates than numbers.

    The order of day and month is that of the plan, or the one that a cell of the column settles.
    """
    texts = [row["cells"][field].strip() for row in rows]
    others = [text for text in texts if not is_number(text)]
    dates = sum(map(means_date, others))
    if not dates or len(texts) - len(others) > dates:
        return XValues({row["id"]: number(row, field) for row in rows}, False)
    order = order or date_order(texts)
    values = {}
    for row, text in zip(rows, texts, strict=True):
        value = read_date(text, order)
        if value is None and text and not no_value(text):
            refuse_date(row, field, text, order)
        values[row["id"]] = value
    return XValues(values, True)


def refuse_date(row: dict[str, Any], field: str, text: str, order: DateOrder | None) -> NoReturn:
    line = next(refs for refs in (row["origins"].get(field), *row["origins"].values()) if refs)
    at = line[0]["row"]
    if order is None and either_order(text):
        day_first, month_first = (read_date(text, "dmy") or 0.0, read_date(text, "mdy") or 0.0)
        fail(
            "date-order",
            f"Row {at}, {field}: {text} can be two dates.",
            row=at,
            column=field,
            cell=text,
            dmy=date_text(day_first),
            mdy=date_text(month_first),
        )
    raise PreparationError(
        "invalid-date",
        f"Row {at}, {field}: {short(text)} is not a date.",
        row=at,
        column=field,
        cell=short(text),
    )


def require_fields(columns: list[str], fields: list[str]) -> None:
    if len(fields) != len(set(fields)):
        fail("duplicate-field", "A field is selected more than once.")
    missing = sorted(set(fields) - set(columns))
    if missing:
        fields_text = ", ".join(missing)
        fail("missing-field", "Missing fields: " + fields_text, fields=fields_text)


def transform(
    raw: dict[str, Any],
    steps: list[Step],
    filtered: set[str] | None = None,
    order: DateOrder | None = None,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """The rows after every step; ``filtered`` collects the ids of those a filter left out."""
    columns = list(raw["columns"])
    rows = [{**row, "cells": row["cells"].copy()} for row in raw["rows"]]
    history = []
    for step in steps:
        before = len(rows)
        if isinstance(step, FilterStep):
            require_fields(columns, [step.field])
            allowed = set(step.values)
            kept = [row for row in rows if (row["cells"][step.field] in allowed) == step.keep]
            if filtered is not None:
                filtered |= {row["id"] for row in rows} - {row["id"] for row in kept}
            rows = kept
        elif isinstance(step, ConvertStep):
            fields = [step.value_field, step.unit_field]
            if step.limit_field:
                fields.append(step.limit_field)
            require_fields(columns, fields)
            if step.to_unit not in UNITS:
                fail("unsupported-unit", "Choose a documented compatible target unit.")
            target_dimension, target_scale = UNITS[step.to_unit]
            for row in rows:
                cells = row["cells"]
                source_unit = cells[step.unit_field]
                if source_unit not in UNITS or UNITS[source_unit][0] != target_dimension:
                    fail(
                        "incompatible-unit",
                        f"Cannot convert {source_unit} to {step.to_unit}.",
                        found=source_unit or "—",
                        target=step.to_unit,
                    )
                scale = Decimal(UNITS[source_unit][1]) / Decimal(target_scale)
                for field in [step.value_field] + ([step.limit_field] if step.limit_field else []):
                    value = cells[field]
                    if number(row, field) is not None:
                        try:
                            converted = Decimal(value) * scale
                        except InvalidOperation:
                            converted = Decimal("NaN")
                        number(row, field, str(converted))
                        cells[field] = format(converted, "f")
                cells[step.unit_field] = step.to_unit
        elif isinstance(step, WideStep):
            require_fields(columns, step.fields)
            if any(field.startswith("__labviz_") for field in step.fields):
                fail("reserved-value-field", "Source labels cannot become measurement values.")
            if (
                not step.name_field
                or not step.value_field
                or step.name_field == step.value_field
                or step.name_field in columns
                or step.value_field in columns
                or step.name_field.startswith("__labviz_")
                or step.value_field.startswith("__labviz_")
            ):
                fail("reshape-collision", "Choose two new, distinct field names.")
            if len(rows) * len(step.fields) > LIMITS["aggregateRows"]:
                fail("row-limit", "The reshape would exceed 100,000 rows.")
            expanded = []
            remaining = [field for field in columns if field not in step.fields]
            for row in rows:
                for field in step.fields:
                    cells = {key: row["cells"][key] for key in remaining}
                    cells.update({step.name_field: field, step.value_field: row["cells"][field]})
                    origins = {key: row["origins"].get(key, []) for key in remaining}
                    origins[step.value_field] = row["origins"][field]
                    origins[step.name_field] = row["origins"][field]
                    expanded.append(
                        {"id": stable_id(row["id"], field), "cells": cells, "origins": origins}
                    )
            rows = expanded
            columns = remaining + [step.name_field, step.value_field]
        elif isinstance(step, TableStep):
            rows, columns = read_table(rows, columns, step, order)
        elif isinstance(step, LongStep):
            require_fields(columns, step.index_fields + [step.name_field, step.value_field])
            if step.value_field.startswith("__labviz_"):
                fail("reserved-value-field", "Source labels cannot become measurement values.")
            groups: dict[tuple[str, ...], dict[str, Any]] = {}
            names = sorted({row["cells"][step.name_field] for row in rows})
            if any(
                not name or name in step.index_fields or name.startswith("__labviz_")
                for name in names
            ):
                fail(
                    "reshape-collision", "Pivot names collide with identifiers or reserved fields."
                )
            for row in rows:
                key = tuple(row["cells"][field] for field in step.index_fields)
                field = row["cells"][step.name_field]
                group = groups.setdefault(
                    key,
                    {
                        "cells": dict(zip(step.index_fields, key, strict=True)),
                        "origins": {},
                        "ids": [],
                    },
                )
                if field in group["cells"]:
                    fail(
                        "duplicate-pivot-key",
                        "Duplicate index/name key; declare repeats before reshaping.",
                    )
                group["cells"][field] = row["cells"][step.value_field]
                group["origins"][field] = row["origins"][step.value_field]
                for index in step.index_fields:
                    group["origins"].setdefault(index, []).extend(row["origins"].get(index, []))
                group["ids"].append(row["id"])
            rows = []
            for group in groups.values():
                if any(name not in group["cells"] for name in names):
                    fail(
                        "missing-pivot-key",
                        "A pivot group is missing a measurement; no imputation applied.",
                    )
                rows.append(
                    {
                        "id": stable_id(raw["namespace"], *sorted(group["ids"])),
                        "cells": group["cells"],
                        "origins": group["origins"],
                    }
                )
            columns = step.index_fields + names
        if len(columns) > LIMITS["columnsPerFile"] + 2:
            fail("column-limit", "The prepared table exceeds the column limit.")
        history.append(
            {
                "step": step.model_dump(mode="json", by_alias=True),
                "inputRows": before,
                "outputRows": len(rows),
                "algorithmVersion": "1",
            }
        )
    if not rows:
        fail("empty-selection", "No rows remain; change the filter before applying.")
    return columns, rows, history


def read_table(
    rows: list[dict[str, Any]], columns: list[str], step: TableStep, order: DateOrder | None
) -> tuple[list[dict[str, Any]], list[str]]:
    """One row per filled cell; a blank cell holds no observation, as in a ragged column."""
    fields = [field for block in step.blocks for field in block.columns]
    require_fields(columns, fields + ([step.row_field] if step.row_field else []))
    remaining = [field for field in columns if field not in fields]
    given = step.replicates in ERROR_KINDS
    written_fields = (*TABLE_FIELDS, *(GIVEN_FIELDS if given else ()))
    if set(written_fields) & set(remaining):
        fail("reshape-collision", "A column is named like a field the table writes.")
    # Data a template is applied to can have more columns than the table it was made from;
    # they would hold values that are never read.
    unread = [
        field
        for field in remaining
        if field != step.row_field and not field.startswith("__labviz_")
    ]
    if unread:
        fail(
            "table-unread-column",
            f"The table does not read {unread[0]}; the data can hold only the table's columns.",
            column=unread[0],
        )
    levels: set[str | float] = set()
    expanded = []
    x_field = step.row_field if step.table_type == "xy" else None
    read = [*fields, *([x_field] if x_field else [])]

    if step.replicates == "paired_rows" and not len(step.blocks) == len(fields) == 2:
        fail("table-pair-columns", "Pairs need exactly two columns, each with its own name.")
    if given and max(len(block.columns) for block in step.blocks) not in (2, 3):
        name = step.blocks[0].label
        fail(
            "table-given-columns",
            f"{name}: its mean, its error and its n stand side by side, in this order.",
            group=name,
        )

    def readings() -> Iterator[str]:
        return (row["cells"][field] for row in rows for field in read)

    used = [row for row in rows if any(row["cells"][field].strip() for field in fields)]
    dated = (
        x_values(used, x_field, order)
        if x_field and any(means_date(row["cells"][x_field]) for row in used)
        else None
    )
    # Units are numbered by their row among the table's rows, continuing across stacked files.
    # Refusals name the row as lineage and the grid do: the line of the source, the header 1.
    for number_in_table, row in enumerate(rows, 1):
        cells = row["cells"]
        line = row["origins"][fields[0]][0]["row"]
        filled = [field for field in fields if cells[field].strip()]
        if filled and x_field:
            x_text = cells[x_field]
            date_x = dated.values[row["id"]] if dated and dated.dates else None
            if date_x is None and not is_number(x_text):
                refuse_cell(x_text, x_field, line, readings(), x=True)
            x = plain_number(x_text) if date_x is None else date_x
        if filled and step.table_type == "grouped" and not cells[step.row_field or ""].strip():
            fail(
                "table-row-label",
                f"Row {line}: name its factor B level.",
                row=line,
            )
        # A unit followed across the rows is measured once at each level.
        if filled and step.replicates == "repeated_units":
            level_text = cells[step.row_field or ""].strip()
            level = x if x_field else level_text
            if level in levels:
                file = str(cells.get("__labviz_source", ""))
                files = len({row["cells"].get("__labviz_source") for row in rows})
                fail(
                    "table-repeated-level",
                    f"{f'{file}, row' if files > 1 else 'Row'} {line}: {level_text} is already a "
                    "row; a unit is measured once at it.",
                    file=file,
                    files=files,
                    row=line,
                    level=level_text,
                )
            levels.add(level)
        for block in step.blocks:
            if (
                given
                and not cells[block.columns[0]].strip()
                and any(cells[field].strip() for field in block.columns)
            ):
                fail(
                    "table-given-mean",
                    f"Row {line}: {block.label} has an error or an n, but no mean.",
                    row=line,
                    group=block.label,
                )
            for replicate, field in enumerate(block.columns, 1):
                value = cells[field].strip()
                if not value:
                    continue
                if not is_number(value):
                    if step.table_type == "column":
                        refuse_names(rows, fields, line)
                    refuse_no_value(
                        value,
                        field,
                        line,
                        (row["cells"][field] for row in rows for field in fields),
                    )
                    refuse_cell(value, field, line, readings(), x=False)
                if given and replicate > 1:
                    # Read with its mean.
                    continue
                if step.replicates == "repeated_units":
                    unit = f"{block.label} {replicate}"
                    sample = f"{unit} / {number_in_table}"
                elif step.replicates == "paired_rows":
                    unit = sample = str(number_in_table)
                elif step.replicates == "technical_repeats" or len(block.columns) == 1:
                    unit = sample = f"{block.label} {number_in_table}"
                else:
                    unit = sample = f"{block.label} {number_in_table}.{replicate}"
                repeat = str(replicate) if step.replicates == "technical_repeats" else ""
                written = dict(
                    zip(TABLE_FIELDS, (block.label, sample, unit, repeat, value), strict=True)
                )
                origins = {key: row["origins"].get(key, []) for key in remaining}
                cell = row["origins"][field]
                if step.origin:
                    sheet = f"{step.origin.file} / {step.origin.table}"
                    cell = [{**ref, "sheet": sheet} for ref in cell]
                origins.update({key: cell for key in TABLE_FIELDS})
                for key, beside in zip(GIVEN_FIELDS, block.columns[1:], strict=False):
                    if given:
                        written[key] = cells[beside]
                        origins[key] = row["origins"][beside]
                if given:
                    # A mean is no unit, and no reading of one.
                    written = {**dict.fromkeys(GIVEN_FIELDS, ""), **written}
                    written |= dict.fromkeys(("sample", "unit"), "")
                expanded.append(
                    {
                        "id": stable_id(row["id"], field),
                        "cells": {key: cells[key] for key in remaining} | written,
                        "origins": origins,
                    }
                )
    if len(expanded) > LIMITS["aggregateRows"]:
        fail("row-limit", "The table would exceed 100,000 rows.")
    return expanded, remaining + list(written_fields)


#: A mean of more values than whole numbers are exact for was not counted.
MOST_VALUES = 2**53 - 1


def given_beside(row: dict[str, Any], mapping: RoleMapping) -> dict[str, Any]:
    """The error of a mean and its n, for the data whose values are means."""
    if mapping.error is None:
        return {}

    def refused(field: str) -> dict[str, Any]:
        # A typed table is known by the header of the column, not by the field it is read into.
        origin = row["origins"][field][0]
        return {
            "row": origin["row"],
            "field": origin["column"],
            "cell": short(row["cells"][field].strip()),
        }

    error = number(row, mapping.error)
    if error is not None and error < 0:
        at = refused(mapping.error)
        fail(
            "given-error-negative",
            "Row {row}, {field}: {cell} is negative, and an error is not.".format(**at),
            row=at["row"],
            field=at["field"],
            cell=at["cell"],
        )
    n = number(row, mapping.n) if mapping.n else None
    if n is not None and not (1 <= n <= MOST_VALUES and n.is_integer()):
        at = refused(str(mapping.n))
        fail(
            "given-n-value",
            "Row {row}, {field}: {cell} is no number of values.".format(**at),
            row=at["row"],
            field=at["field"],
            cell=at["cell"],
        )
    return {
        "error": error,
        "errorKind": mapping.error_kind,
        **({"n": None if n is None else int(n)} if mapping.n else {}),
    }


def prepare(raw: dict[str, Any], plan: PreparationPlan) -> dict[str, Any]:
    rows: list[dict[str, Any]]
    history: list[dict[str, Any]]
    filtered: set[str] = set()
    if plan.steps and isinstance(plan.steps[0], ChartTableStep):
        validate_chart_source(raw, plan.steps[0])
        columns, rows, history = raw["columns"], [], []
    else:
        columns, rows, history = transform(raw, plan.steps, filtered, plan.date_order)
    mapping = plan.mapping
    mapped = mapping.model_dump(by_alias=False)
    if mapping.value.startswith("__labviz_"):
        fail("reserved-value-field", "A generated source label is not a measurement.")
    required = [
        value
        for key, value in mapped.items()
        if key not in {"default_unit", "x_unit", "error_kind"} and value is not None
    ]
    absent = ", ".join(sorted(set(required) - set(columns)))
    if absent:
        fail("missing-field", "A mapped field is absent from the prepared table.", fields=absent)
    # Convert limits whenever the mapped measurement values are converted.
    for step in plan.steps:
        if isinstance(step, ConvertStep) and (
            step.value_field != mapping.value or step.unit_field != mapping.unit
        ):
            fail(
                "unit-mapping-mismatch",
                "Convert the mapped measurement and unit together; reshape to long form first.",
            )
        if (
            isinstance(step, ConvertStep)
            and step.value_field == mapping.value
            and mapping.limit
            and step.limit_field != mapping.limit
        ):
            fail("unconverted-limit", "Convert the limit field with the measurement.")
        if isinstance(step, ConvertStep) and mapping.error:
            fail("unconverted-error", "The errors would keep the old unit; convert both before.")
    original_rows = {}
    if rows:
        for original in raw["rows"]:
            reference = next(iter(original["origins"].values()))[0]
            original_rows[(reference["sourceId"], reference["row"])] = original["cells"]

    def original_text(row: dict[str, Any], field: str) -> str:
        return "; ".join(
            original_rows[(ref["sourceId"], ref["row"])][ref["column"]]
            for ref in row["origins"].get(field, [])
        )

    observations = []
    samples: dict[str, dict[str, Any]] = {}
    exclusion_map = {item.observation_id: item.reason.strip() for item in plan.exclusions}
    if len(exclusion_map) != len(plan.exclusions) or any(
        not reason for reason in exclusion_map.values()
    ):
        fail(
            "invalid-exclusion", "Exclusions require unique observation IDs and non-empty reasons."
        )
    states: Counter[str] = Counter()
    placed = x_values(rows, mapping.x, plan.date_order) if mapping.x else None
    for row in rows:
        cells = row["cells"]

        def get(role: str, current: dict[str, str] = cells) -> str | None:
            field = mapped[role]
            return current[field].strip() or None if field else None

        declared_state = get("state")
        try:
            value = number(row, mapping.value)
        except PreparationError:
            if declared_state not in {
                "below_detection",
                "below_quantification",
                "out_of_range",
                "saturated",
            }:
                raise
            value = None
        state = declared_state or ("missing" if value is None else "observed")
        if state not in STATES:
            fail(
                "unknown-measurement-state",
                "Choose one of the eight documented measurement states.",
            )
        if state == "observed" and value is None:
            fail("observed-requires-value", "Observed measurements require a numeric value.")
        if state in {"missing", "not_measured", "failed"} and value is not None:
            fail(
                "absent-state-has-value",
                "Absent/failed states cannot be treated as numeric readings.",
            )
        limit = number(row, mapping.limit) if mapping.limit else None
        if state in {"below_detection", "below_quantification"} and limit is None:
            fail("limit-required", "Limit-qualified measurements require a numeric limit.")
        sample_label, unit_label = get("sample"), get("experimental_unit")
        if unit_label is not None and sample_label is None:
            fail("unit-without-sample", "Declare a sample identifier before its experimental unit.")
        sample_id = stable_id(raw["namespace"], "sample", sample_label) if sample_label else None
        # Chart results copy every key of an observation into their fingerprint, so the keys
        # V2.5 added appear only when their role is mapped: data without them gives the result,
        # and the hash, that V2.4 gave.
        factor_b = {"factorB": get("factor_b")} if mapping.factor_b else {}
        x = {"xValue": placed.values[row["id"]]} if placed else {}
        if sample_id:
            sample = {
                "id": sample_id,
                "label": sample_label,
                "experimentalUnit": unit_label,
                "parentSample": get("parent_sample"),
                "group": get("group"),
                **factor_b,
            }
            if sample_id in samples and samples[sample_id] != sample:
                fail(
                    "conflicting-sample",
                    f"Sample {sample_label} has conflicting identity or group metadata.",
                    sample=str(sample_label),
                )
            samples[sample_id] = sample
        repeat_text = get("technical_repeat")
        repeat = None
        if repeat_text is not None:
            if not repeat_text.isascii() or not repeat_text.isdecimal() or int(repeat_text) < 1:
                fail("invalid-repeat", "Technical repeat identifiers must be positive integers.")
            repeat = int(repeat_text)
        role = get("role") or "sample"
        if role not in {"sample", "blank", "standard", "control"}:
            fail("invalid-role", "Role must be sample, blank, standard or control.")
        observation = {
            "id": row["id"],
            "sampleId": sample_id,
            "sampleLabel": sample_label,
            "experimentalUnit": unit_label,
            "group": get("group"),
            **factor_b,
            "time": get("time"),
            **x,
            "batch": get("batch"),
            "technicalRepeat": repeat,
            "pairKey": get("pair"),
            "unit": get("unit") or mapping.default_unit,
            "state": state,
            "value": value,
            "limit": limit,
            **given_beside(row, mapping),
            "reportedText": original_text(row, mapping.reported or mapping.value),
            "reportedUnit": original_text(row, mapping.unit)
            if mapping.unit
            else mapping.default_unit,
            "measurementType": get("measurement_type"),
            "role": role,
            "notes": get("notes"),
            "recordLink": get("record_link"),
            "lineage": row["origins"][mapping.value],
            "exclusionReason": exclusion_map.get(row["id"])
            or (plan.missing_reason if state == "missing" else None),
        }
        observations.append(observation)
        states[state] += 1
    # An exclusion of a value that a filter leaves out waits for the filter to go.
    if set(exclusion_map) - {item["id"] for item in observations} - filtered:
        fail(
            "unknown-exclusion",
            "An exclusion references an observation outside this prepared revision.",
        )
    by_label = {item["label"]: item for item in samples.values()}
    # Parents may have been filtered out; their declared inventory remains in raw inputs.
    if mapping.sample and mapping.parent_sample:
        for original in raw["rows"]:
            label = original["cells"].get(mapping.sample, "").strip()
            if label and label not in by_label:
                by_label[label] = {
                    "parentSample": original["cells"].get(mapping.parent_sample, "").strip() or None
                }

    for sample in samples.values():
        seen = {sample["label"]}
        parent = sample["parentSample"]
        while parent is not None:
            if parent in seen or parent not in by_label:
                fail("invalid-parent", "Parent samples must exist and cannot form a cycle.")
            seen.add(parent)
            parent = by_label[parent]["parentSample"]
    valid = [
        item for item in observations if item["state"] == "observed" and not item["exclusionReason"]
    ]
    reasons = []
    if len(valid) != sum(item["exclusionReason"] is None for item in observations):
        reasons.append(
            "Non-observed measurements are withheld; review counts and explicit exclusions."
        )
    units = {item["unit"] for item in valid}
    if len(units) > 1:
        reasons.append("Mixed units: explicitly convert compatible values before summarizing.")
    if not valid:
        reasons.append("No included observed measurements.")
    # A mean stands for units that the data do not name.
    by_unit = plan.analysis_unit in {"sample", "experimental_unit"} and not mapping.error
    if by_unit:
        key = "sampleId" if plan.analysis_unit == "sample" else "experimentalUnit"
        if any(item[key] is None for item in valid):
            reasons.append("The selected analysis unit is unknown for some observations.")
    if by_unit:
        repeats: dict[Any, set[int | None]] = defaultdict(set)
        counts: Counter[Any] = Counter()
        paired = any(isinstance(s, TableStep) and s.replicates == "paired_rows" for s in plan.steps)
        for item in valid:
            reading = (
                item["experimentalUnit"]
                if plan.analysis_unit == "experimental_unit"
                else item["sampleId"],
                # The two readings of a pair are told apart by their times.
                item["time"] if paired else None,
            )
            repeats[reading].add(item["technicalRepeat"])
            counts[reading] += 1
        if any(
            count > 1 and (None in repeats[reading] or len(repeats[reading]) != count)
            for reading, count in counts.items()
        ):
            reasons.append(
                "Ambiguous repetitions: select one measurement/time "
                "or declare unique technical repeats."
            )
    pair_deltas = []
    if plan.validate_pairs:
        pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in valid:
            if not item["pairKey"] or not item["time"] or not item["sampleId"]:
                fail("pair-key-required", "Pairing requires explicit sample, pair and time keys.")
            pairs[item["pairKey"]].append(item)
        all_times = plan.pair_times
        if (
            len(all_times) != 2
            or len(set(all_times)) != 2
            or set(all_times) != {item["time"] for item in valid}
        ):
            fail("pair-times", "Select exactly two explicitly labelled time points.")
        for items in pairs.values():
            if len(items) != 2 or len({item["time"] for item in items}) != 2:
                fail(
                    "duplicate-or-missing-pair",
                    "Each pair must have one reading at each time point.",
                )
            if (
                len({item["sampleId"] for item in items}) != 1
                or len({item["unit"] for item in items}) != 1
            ):
                fail("incompatible-pair", "A pair must refer to the same declared sample and unit.")
            ordered = sorted(items, key=lambda item: all_times.index(item["time"]))
            pair_deltas.append(ordered[1]["value"] - ordered[0]["value"])
    summary_values = []
    if not reasons and not mapping.error:
        if plan.analysis_unit == "observation":
            summary_values = [item["value"] for item in valid]
        else:
            key = "sampleId" if plan.analysis_unit == "sample" else "experimentalUnit"
            buckets: dict[str, list[float]] = defaultdict(list)
            for item in valid:
                buckets[item[key]].append(item["value"])
            summary_values = [unit_mean(values) for values in buckets.values()]
    unknown = any(item["experimentalUnit"] is None for item in observations)
    summary = {
        "independentUnits": None
        if unknown
        else len({item["experimentalUnit"] for item in observations}),
        "knownIndependentUnits": len(
            {
                item["experimentalUnit"]
                for item in observations
                if item["experimentalUnit"] is not None
            }
        ),
        "samples": len(samples),
        "observations": len(observations),
        "states": dict(states),
        "excluded": sum(item["exclusionReason"] is not None for item in observations),
        "includedObserved": len(valid),
        "unknownIdentity": sum(item["experimentalUnit"] is None for item in observations),
        "analysisUnit": plan.analysis_unit,
        "withheldReasons": reasons,
        "mean": mean(summary_values) if summary_values else None,
        "analysisN": len(summary_values) if summary_values else None,
        "pairDeltas": pair_deltas,
        "pairDirection": plan.pair_times,
    }
    return {
        "schemaVersion": 1,
        "columns": columns,
        "rows": rows,
        "sources": raw["sources"],
        "samples": list(samples.values()),
        "observations": observations,
        "summary": summary,
        "history": history,
        # Absent for numbers, whose snapshots stay as they were.
        **({"xKind": "date"} if placed and placed.dates else {}),
        "plan": plan.model_dump(mode="json", by_alias=True),
    }


def paired_table(prepared: dict[str, Any]) -> bool:
    """Whether the data are a table whose rows are pairs. Its columns are times, not groups."""
    steps = prepared.get("plan", {}).get("steps") or [{}]
    return bool(steps[0].get("replicates") == "paired_rows")


def table_groups(plan: dict[str, Any], found: list[str | None]) -> list[str | None]:
    """The groups in the order of the table: its columns, or as `found` in its rows."""
    # A blank first cell must not put a group's column after the next one's.
    blocks = [
        block["label"]
        for step in plan.get("steps", [])
        if step["kind"] == "table_to_long"
        for block in step["blocks"]
    ]
    return [*(label for label in blocks if label in found), *(g for g in found if g not in blocks)]
