"""The rows read in one pass are those openpyxl reads, and a formula without a result is told."""

from __future__ import annotations

import io
from datetime import date, datetime, time, timedelta
from typing import Any
from zipfile import ZipFile

import pytest
from openpyxl import Workbook, load_workbook
from test_workbook_files import book

from labviz_api.workbook_files import read_workbook
from labviz_api.workbook_rows import UnsavedFormula, rows_of

HEAD = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'


def with_sheet(rows: str) -> bytes:
    """A workbook whose sheet has these rows, as another program may have written them."""
    made = io.BytesIO()
    with ZipFile(io.BytesIO(book(("Data", [["a"]])))) as old, ZipFile(made, "w") as new:
        for name in old.namelist():
            sheet = name.startswith("xl/worksheets/")
            text = f"{HEAD}{rows}</sheetData></worksheet>".encode() if sheet else old.read(name)
            new.writestr(name, text)
    return made.getvalue()


def rows(payload: bytes) -> list[list[Any]]:
    return list(rows_of(load_workbook(io.BytesIO(payload), read_only=True, data_only=True).active))


def trimmed(row: Any) -> list[Any]:
    cells = list(row)
    while cells and cells[-1] is None:
        cells.pop()
    return cells


def test_every_kind_of_cell_is_read_as_openpyxl_reads_it() -> None:
    made = Workbook()
    sheet = made.active
    assert sheet is not None
    for line in (
        ["text", 1, 2.5, 1e-300, -0.0, 12345678901234567890, True, False],
        [],
        [None, datetime(2026, 12, 28), datetime(2026, 12, 28, 13, 5), time(9, 30), None],
        [timedelta(hours=30), "#N/A", "  two  spaces ", "line\nbreak", "中文 µ <&>", "=1+1"],
    ):
        sheet.append(line)
    sheet["DX9"] = "far"
    saved = io.BytesIO()
    made.save(saved)
    payload = saved.getvalue()
    answer = load_workbook(io.BytesIO(payload), read_only=True, data_only=True).active
    expected = [trimmed(row) for row in answer.iter_rows(values_only=True)]
    found = rows(payload)
    assert isinstance(found[3][5], UnsavedFormula)
    found[3].pop()
    assert found == expected
    assert [list(map(type, row)) for row in found] == [list(map(type, row)) for row in expected]


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        # Rows and cells without their places, and rows that are left out.
        ("<row><c><v>1</v></c><c/><c><v>2</v></c></row>", [[1, None, 2]]),
        ('<row r="3"><c r="B3"><v>7</v></c></row>', [[], [], [None, 7]]),
        # A text in the cell, in runs, with how it is said aloud; and an empty one.
        (
            '<row><c t="inlineStr"><is><r><t>A</t></r><rPh><t>no</t></rPh><r><t>B</t></r></is></c>'
            '<c t="inlineStr"><is><t/></is></c></row>',
            [["AB", ""]],
        ),
        # Formulas with a result, with an empty text as result, and without one.
        (
            '<row><c><f>A9</f><v>4</v></c><c t="str"><f>B9</f><v/></c><c><f>C9</f></c></row>',
            [[4, "", UnsavedFormula()]],
        ),
        # An error stays its name, a date in words is a date, and of two values the first counts.
        (
            '<row><c t="e"><v>#DIV/0!</v></c><c t="d"><v>2026-12-28</v></c>'
            "<c><v>1</v><v>2</v></c></row>",
            [["#DIV/0!", date(2026, 12, 28), 1]],
        ),
    ],
)
def test_what_other_programs_write(written: str, expected: list[list[Any]]) -> None:
    found = rows(with_sheet(written))
    assert found == expected
    assert [list(map(type, row)) for row in found] == [list(map(type, row)) for row in expected]


def test_a_row_shorter_than_the_repeated_names_is_read() -> None:
    read = read_workbook(
        "a.xlsx", book(("Data", [["Dose", "WT", "WT"], [1, 2], [2, 3, 4]])), None, None
    )
    assert read["text"].splitlines() == ["Dose\tWT\tWT", "1\t2\t", "2\t3\t4"]
