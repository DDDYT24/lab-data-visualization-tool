"""One worksheet of an Excel workbook as the TSV text the research importer reads.

A blank row stays a blank line and a line break in a cell becomes a space, so line numbers are
Excel's row numbers wherever a refusal or an origin names one.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from typing import Any
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from .processing import ProcessingError, validate_xlsx_archive
from .refusals import PreparationError
from .research_preparation import LIMITS, fail
from .research_tables import LINE_BREAK

WIDTH = LIMITS["columnsPerFile"]


def cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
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


def sheet_text(sheet: Any, formulas: Any) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t")
    blank = width = 0
    for number, (values, written) in enumerate(
        zip(rows_of(sheet, values_only=False), rows_of(formulas), strict=True), 1
    ):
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
        if not width and blank:
            fail("workbook-header", f"The sheet starts at row {number}, not at row 1.", row=number)
        stream.write("\r\n" * blank)
        blank = 0
        width = width or len(cells)
        writer.writerow(cells + [""] * (width - len(cells)))
    return stream.getvalue()


def read_workbook(filename: str, payload: bytes, sheet: str | None = None) -> dict[str, Any]:
    """The sheets that hold anything, and the text of the one asked for or the only one."""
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
        text = sheet_text(values[chosen], formulas[chosen]) if chosen else ""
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
    return {"file": filename, "sheets": names, "sheet": chosen, "text": text}
