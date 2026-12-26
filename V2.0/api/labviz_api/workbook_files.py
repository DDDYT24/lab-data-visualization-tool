"""One worksheet of an Excel workbook as the TSV text the research importer reads.

A blank row and a row above the column names stay blank lines and a line break in a cell becomes
a space, so line numbers are Excel's row numbers wherever a refusal or an origin names one.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import IO, Any
from zipfile import BadZipFile

from .engine.fit.errors import ProcessingError
from .refusals import PreparationError
from .research_preparation import LIMITS, fail
from .research_tables import LINE_BREAK
from .workbook_archive import MAX_MARKS, ROOT_TAG, markup, validate_xlsx_archive

WIDTH = LIMITS["columnsPerFile"]
#: What is shown of a sheet to say which row holds the column names.
TOP_ROWS = 50
TOP_COLUMNS = 8
TOP_TEXT = 60
#: Merged ranges and runs of hidden rows a notice names; the others are counted.
NAMED = 5
ATTRIBUTE = re.compile(rb"""\s(r|hidden|ref)\s*=\s*["']([^"'<]*)["']""")
MERGED_RANGE = re.compile(r"([A-Z]{1,3})([0-9]{1,7}):([A-Z]{1,3})([0-9]{1,7})")


def cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        # As Excel counts, and as a paste gives it: 1.2 for 5.1 - 3.9, not its binary form.
        return f"{value:.15g}"
    if isinstance(value, datetime) and value.time() == time():
        value = value.date()
    if isinstance(value, timedelta):
        minutes, seconds = divmod(round(value.total_seconds()), 60)
        return f"{minutes // 60}:{minutes % 60:02}:{seconds:02}"
    if isinstance(value, date | time):
        return value.isoformat()
    return LINE_BREAK.sub(" ", str(value)).replace("\t", " ").replace("\0", "")


def rows_of(sheet: Any, values_only: bool = True) -> Iterator[tuple[Any, ...]]:
    # The size a sheet states is not trusted, and may be missing.
    sheet.reset_dimensions()
    # One column more than allowed, to notice it.
    rows = sheet.iter_rows(max_col=WIDTH + 1, values_only=values_only)
    for number, row in enumerate(rows, 1):
        # Blank rows count too: a few bytes can state a row number in the millions.
        if number > LIMITS["aggregateRows"] + 1:
            fail("row-limit", "The sheet exceeds 100,000 rows.")
        yield row


def sheets_with_values(book: Any) -> list[str]:
    names = []
    blank = 0
    for sheet in book.worksheets:
        if sheet.sheet_state != "visible":
            continue
        for row in rows_of(sheet):
            if any(value is not None for value in row):
                names.append(sheet.title)
                break
            blank += 1
            if blank > LIMITS["aggregateRows"]:
                fail("workbook-unsafe", "The workbook has too many blank rows.")
    return names


@dataclass
class Sheet:
    text: str = ""
    #: The row of the column names, or None when the user has to say which it is.
    header_row: int | None = None
    width: int = 0
    #: The rows that hold anything, from the column names on.
    filled: list[int] = field(default_factory=list)


def repeated(cells: list[str]) -> list[int]:
    """The places of names that stand more than once, as over readings side by side."""
    return [at for at, cell in enumerate(cells) if cells.count(cell) > 1]


def read_sheet(sheet: Any, formulas: Any, header_row: int | None) -> Sheet:
    """The sheet from ``header_row`` on.

    With None the column names are in row 1, unless that row cannot name the columns of the rows
    after it; those files were refused. Names that repeat are names when numbers follow them, not
    when the next row tells them apart. A wider row further down is a stray cell, not a table below
    a title, and is refused by its number.
    """
    # Imported where it is used: the service starts without openpyxl (see ``xlsx_row``).
    from openpyxl.utils import get_column_letter

    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t")
    read = Sheet()
    first = header_row or 1
    same: list[int] = []
    blank = 0
    for number, (values, written) in enumerate(
        zip(rows_of(sheet, values_only=False), rows_of(formulas), strict=True), 1
    ):
        if number < first:
            blank += 1
            continue
        for at, (value, source) in enumerate(zip(values, written, strict=True)):
            # A formula whose result is an empty text has the type of a text and no value.
            if value.value is None and source is not None and value.data_type != "str":
                cell = f"{get_column_letter(at + 1)}{number}"
                fail("workbook-formula", f"{cell} is a formula without a value.", cell=cell)
        cells = [cell_text(value.value) for value in values]
        while cells and not cells[-1]:
            cells.pop()
        if not cells:
            blank += 1
            continue
        if len(cells) > WIDTH:
            fail("column-limit", "A sheet has more than 128 columns.")
        if header_row is None and (
            (len(cells) > read.width and len(read.filled) < TOP_ROWS)
            or (len(read.filled) == 1 and any(isinstance(values[at].value, str) for at in same))
            if read.filled
            else number > 1 or not all(cell.strip() for cell in cells)
        ):
            return Sheet()
        if not read.filled:
            same = repeated(cells)
        if not read.filled and number > first:
            fail("workbook-header", f"Row {first} is empty; row {number} is not.", row=number)
        stream.write("\r\n" * blank)
        blank = 0
        read.width = read.width or len(cells)
        read.filled.append(number)
        writer.writerow(cells + [""] * (read.width - len(cells)))
    if not read.filled:
        fail("workbook-empty", "The sheet holds no values from that row on.")
    read.text = stream.getvalue()
    read.header_row = first
    return read


def top_rows(sheet: Any) -> list[dict[str, Any]]:
    """The first rows that hold anything, to choose the row of the column names from."""
    top: list[dict[str, Any]] = []
    for number, row in enumerate(rows_of(sheet), 1):
        cells = [cell_text(value).strip()[:TOP_TEXT] for value in row]
        while cells and not cells[-1]:
            cells.pop()
        if cells:
            top.append({"row": number, "cells": cells[:TOP_COLUMNS]})
            if len(top) == TOP_ROWS:
                break
    return top


def marks_of(source: IO[bytes]) -> Iterator[tuple[bytes, dict[bytes, bytes]]]:
    """The name and attributes of every row and merged range of a sheet's XML, as written.

    The tags are found in the bytes: nothing is expanded or built, and the cells between them,
    nearly all of the file, are passed over.
    """
    marking_tags: list[tuple[bytes, re.Pattern[bytes]]] = []
    for chunk in markup(source):
        if not marking_tags:
            if (root := ROOT_TAG.search(chunk)) is None:
                continue
            # Excel writes the tags bare; other programs may give them all a prefix.
            prefix = re.escape(root[1] or b"")
            # One pattern each: a search for a fixed text is several times faster.
            marking_tags = [
                (name, re.compile(b"<" + prefix + name + rb"([\s/][^<>]*)?>"))
                for name in (b"row", b"mergeCell")
            ]
        for name, tag in marking_tags:
            for attributes in tag.findall(chunk):
                yield name, dict(ATTRIBUTE.findall(attributes))
    if not marking_tags:
        # Nothing was looked at, so nothing can be said of merged cells and hidden rows.
        raise ValueError("The sheet has no worksheet tag in an encoding that is read here.")


def sheet_marks(source: IO[bytes], read: Sheet) -> dict[str, Any]:
    """The merged ranges and hidden rows of the part of the sheet that was read.

    openpyxl's read-only mode gives neither, so the sheet's XML is gone through once more. What
    is outside the table, and a hidden row without values, takes nothing from or into it.
    """
    from openpyxl.utils import column_index_from_string

    first, last = read.filled[0], read.filled[-1]
    row = 0
    merged: list[tuple[int, int, str]] = []
    merged_count = 0
    hidden: set[int] = set()
    for count, (name, attributes) in enumerate(marks_of(source)):
        if count > MAX_MARKS:
            fail("workbook-unsafe", "The sheet holds too many rows or merged ranges.")
        if name == b"row":
            row = int(attributes[b"r"]) if b"r" in attributes else row + 1
            if attributes.get(b"hidden") in (b"1", b"true") and first <= row <= last:
                hidden.add(row)
        elif match := MERGED_RANGE.fullmatch(
            attributes.get(b"ref", b"").decode("ascii", "replace")
        ):
            letters, top, _, bottom = match.groups()
            column = column_index_from_string(letters)
            if column <= read.width and int(top) <= last and int(bottom) >= first:
                merged_count += 1
                # Excel keeps the ranges in the order they were merged.
                merged = sorted([*merged, (int(top), column, match.group())])[:NAMED]
    rows = sorted(hidden.intersection(read.filled))
    runs: list[list[int]] = []
    for number in rows:
        if runs and runs[-1][1] == number - 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return {
        "merged": {"ranges": [cells for _, _, cells in merged], "count": merged_count},
        "hidden": {"runs": runs[:NAMED], "count": len(rows), "more": len(runs) > NAMED},
    }


def read_workbook(
    filename: str, payload: bytes, sheet: str | None = None, header_row: int | None = 1
) -> dict[str, Any]:
    """The sheets that hold anything, and the text of the one asked for or the only one.

    Without a ``header_row`` the answer may have none either, and no text: then the user has to
    say which of the ``top`` rows holds the column names.
    """
    from openpyxl import load_workbook

    if len(payload) > LIMITS["singleFileBytes"]:
        fail("single-file-limit", f"{filename}: the file exceeds 50 MiB.", file=filename)
    if not filename.lower().endswith((".xlsx", ".xlsm")):
        fail("workbook-format", "Save the workbook from Excel as .xlsx first.")
    try:
        validate_xlsx_archive(payload)
        books = [
            load_workbook(io.BytesIO(payload), read_only=True, data_only=data_only)
            for data_only in (True, False)
        ]
        values, formulas = books
        names = sheets_with_values(formulas)
        if not names:
            fail("workbook-empty", "The workbook has no visible sheet with values.")
        if sheet is not None and sheet not in names:
            fail("workbook-empty", "The workbook has no such sheet with values.")
        chosen = sheet or (names[0] if len(names) == 1 else None)
        read = read_sheet(values[chosen], formulas[chosen], header_row) if chosen else Sheet()
        top = top_rows(values[chosen]) if chosen else []
        marks = {}
        if chosen and read.filled:
            with values[chosen]._get_source() as source:
                marks = sheet_marks(source, read)
    except PreparationError:
        raise
    except ProcessingError as error:
        if error.code == "unsafe-workbook":
            raise PreparationError("workbook-unsafe", str(error)) from error
        raise PreparationError("workbook-unreadable", str(error)) from error
    # openpyxl reports a damaged or foreign file with whatever its parsing meets.
    except (BadZipFile, KeyError, ValueError, TypeError, AttributeError, IndexError, OSError,
            SyntaxError, OverflowError) as error:  # fmt: skip
        raise PreparationError(
            "workbook-unreadable", "This file cannot be read as an Excel workbook."
        ) from error
    return {
        "file": filename,
        "sheets": names,
        "sheet": chosen,
        "text": read.text,
        "headerRow": read.header_row,
        "top": top,
    } | marks
