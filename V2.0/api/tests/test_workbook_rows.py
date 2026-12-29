"""The rows read in one pass are those openpyxl reads, and a formula without a result is told."""

from __future__ import annotations

import io
from datetime import date, datetime, time, timedelta
from typing import Any
from zipfile import ZipFile

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.utils.datetime import CALENDAR_MAC_1904
from test_workbook_files import book

from labviz_api.refusals import PreparationError
from labviz_api.workbook_files import read_workbook
from labviz_api.workbook_rows import UnsavedFormula, rows_of

HEAD = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'


def with_sheet(*sheets: str) -> bytes:
    """A workbook whose sheets have these rows, as another program may have written them."""
    parts = {
        f"xl/worksheets/sheet{at}.xml": f"{HEAD}{rows}</sheetData></worksheet>"
        for at, rows in enumerate(sheets, 1)
    }
    names = [(f"S{at}", [["a"]]) for at in range(1, len(sheets) + 1)]
    made = io.BytesIO()
    with ZipFile(io.BytesIO(book(*names))) as old, ZipFile(made, "w") as new:
        for name in old.namelist():
            new.writestr(name, parts.get(name) or old.read(name))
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
            [["AB"]],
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


def as_excel_saves(payload: bytes, *texts: str) -> bytes:
    """The same workbook with a list of its texts, to which its cells may point by number."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
    items = "".join(f"<si><t>{text}</t></si>" for text in texts)
    made = io.BytesIO()
    with ZipFile(io.BytesIO(payload)) as old, ZipFile(made, "w") as new:
        for name in old.namelist():
            part = old.read(name)
            if name == "[Content_Types].xml" and b"sharedStrings" not in part:
                stated = (
                    f'<Override PartName="/xl/sharedStrings.xml" ContentType="{kind}"/></Types>'
                )
                part = part.replace(b"</Types>", stated.encode())
            if name != "xl/sharedStrings.xml":
                new.writestr(name, part)
        new.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{items}</sst>')
    return made.getvalue()


def test_texts_from_the_list_of_the_workbook() -> None:
    """Also one longer than the buffers of the parser, and an empty one."""
    long = "0123456789" * 30_000
    cells = "".join(f'<c t="s"><v>{at}</v></c>' for at in (1, 0, 2, 1))
    payload = as_excel_saves(with_sheet(f"<row>{cells}</row>"), long, "name", "")
    assert rows(payload) == [["name", long, "", "name"]]
    in_the_cell = f'<row><c t="str"><v>{long}</v></c></row>'
    assert rows(with_sheet(in_the_cell)) == [[long]]


def test_days_counted_from_1904() -> None:
    made = Workbook()
    made.epoch = CALENDAR_MAC_1904
    assert made.active is not None
    made.active.append([date(2026, 12, 28), date(1904, 1, 2)])
    saved = io.BytesIO()
    made.save(saved)
    assert rows(saved.getvalue()) == [[datetime(2026, 12, 28), datetime(1904, 1, 2)]]


TABLE = '<row><c t="str"><v>x</v></c></row><row><c><v>1</v></c></row>'


def test_a_broken_sheet_does_not_keep_another_from_being_read() -> None:
    broken = "<row><c><v>1</v></c></row><row><c><v>NaN</v></c></row>"
    payload = with_sheet(TABLE, broken)
    assert read_workbook("a.xlsx", payload, "S1", None)["text"].splitlines() == ["x", "1"]
    with pytest.raises(PreparationError) as refused:
        read_workbook("a.xlsx", payload, "S2", None)
    assert refused.value.code == "workbook-unreadable"


def test_the_first_thing_wrong_is_the_one_told() -> None:
    wrong = '<row r="3"><c r="B3"><f>A9</f></c></row><row r="5"><c r="A5" t="s"><v>99</v></c></row>'
    with pytest.raises(PreparationError) as refused:
        read_workbook("a.xlsx", with_sheet(TABLE + wrong), None, None)
    assert (refused.value.code, refused.value.params) == ("workbook-formula", {"cell": "B3"})


def test_a_sheet_of_empty_texts_holds_no_values() -> None:
    read = read_workbook("a.xlsx", with_sheet(TABLE, '<row><c t="inlineStr"/></row>'), None, None)
    assert (read["sheets"], read["sheet"]) == (["S1"], "S1")


def test_cells_out_of_their_order_are_refused() -> None:
    mixed = '<row><c><v>1</v></c><c r="A1"><v>2</v></c></row>'
    with pytest.raises(PreparationError) as refused:
        read_workbook("a.xlsx", with_sheet(mixed), None, None)
    assert refused.value.code == "workbook-unreadable"


def test_an_empty_result_under_a_repeated_name_is_no_name() -> None:
    empty = '<c t="str"><f>A1</f><v/></c>'
    names = "".join(f'<c t="str"><v>{name}</v></c>' for name in "xyy")
    sheet = f"<row>{names}</row><row><c><v>1</v></c>{empty}<c><v>2</v></c></row>"
    read = read_workbook("a.xlsx", with_sheet(sheet), None, None)
    assert read["text"].splitlines() == ["x\ty\ty", "1\t\t2"]
