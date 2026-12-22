"""Merged cells and hidden rows of an Excel sheet, named so that a notice can say them."""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook, load_workbook
from test_workbook_files import ROWS, book

from labviz_api import workbook_files
from labviz_api.refusals import PreparationError
from labviz_api.workbook_files import Sheet, read_workbook, sheet_marks

#: For the scan alone, on a loaded computer; measured at 1.0 s, and 3.5 s for 128 columns.
SCAN_SECONDS = 5
NOTHING = {"ranges": [], "count": 0}, {"runs": [], "count": 0, "more": False}


def changed(rows: list[list[Any]], change: Callable[[Any], None]) -> bytes:
    workbook = load_workbook(io.BytesIO(book(("Data", rows))))
    change(workbook["Data"])
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


def marks(payload: bytes, header_row: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    read = read_workbook("run.xlsx", payload, header_row=header_row)
    return read["merged"], read["hidden"]


def rewritten(change: Callable[[bytes], bytes]) -> bytes:
    """A merged sheet with a hidden row whose XML another program might have written."""

    def mark(sheet: Any) -> None:
        sheet.merge_cells("A2:A3")
        sheet.row_dimensions[3].hidden = True

    payload = changed([["g", "v"], ["WT", 1], [None, 2]], mark)
    stream = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as old, zipfile.ZipFile(stream, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            new.writestr(name, change(content) if "worksheets/" in name else content)
    return stream.getvalue()


def test_merged_cells_are_named_and_the_table_is_read_as_before() -> None:
    rows: list[list[Any]] = [["group", "value"], ["WT", 1], [None, 2], ["KO", 3], [None, 4]]

    def merge(sheet: Any) -> None:
        for cells in ("A2:A3", "A4:A5"):
            sheet.merge_cells(cells)

    payload = changed(rows, merge)
    assert marks(payload) == ({"ranges": ["A2:A3", "A4:A5"], "count": 2}, NOTHING[1])
    text = read_workbook("run.xlsx", payload)["text"]
    assert text == read_workbook("run.xlsx", book(("Data", rows)))["text"]
    assert text.splitlines()[2] == "\t2"


def test_hidden_rows_are_named_and_read() -> None:
    def hide(sheet: Any) -> None:
        for row in (2, 3, 4, 7):
            sheet.row_dimensions[row].hidden = True

    rows: list[list[Any]] = [["x"], *([[n] for n in range(2, 10)])]
    payload = changed(rows, hide)
    assert marks(payload)[1] == {"runs": [[2, 4], [7, 7]], "count": 4, "more": False}
    text = read_workbook("run.xlsx", payload)["text"]
    assert text == read_workbook("run.xlsx", book(("Data", rows)))["text"]


def test_a_table_below_a_title_with_merged_and_hidden_rows() -> None:
    """The sheet the live specs choose in the browser."""
    payload = (Path(__file__).parent / "fixtures/workbooks/title_merged_hidden.xlsx").read_bytes()
    assert read_workbook("run.xlsx", payload, header_row=None)["headerRow"] is None
    assert marks(payload, 4) == (
        {"ranges": ["A5:A8", "A9:A12"], "count": 2},
        {"runs": [[7, 7], [10, 11]], "count": 3, "more": False},
    )


def test_only_what_touches_the_table_is_named() -> None:
    def mark(sheet: Any) -> None:
        # Above the names, right of the table and below it.
        for cells in ("A1:B1", "F4:G5", "A9:B9"):
            sheet.merge_cells(cells)
        # Above the names, without values, and below the table.
        for row in (1, 5, 9):
            sheet.row_dimensions[row].hidden = True

    payload = changed([["Title"], [], ["g", "v"], ["WT", 1], [], ["KO", 2]], mark)
    assert marks(payload, 3) == NOTHING
    assert marks(book(("Data", ROWS))) == NOTHING


def test_a_long_list_is_counted() -> None:
    def mark(sheet: Any) -> None:
        for row in range(2, 40, 2):
            sheet.merge_cells(start_row=row, end_row=row, start_column=1, end_column=2)
            sheet.row_dimensions[row].hidden = True

    merged, hidden = marks(changed([["g", "v"], *([n, n] for n in range(50))], mark))
    assert (merged["ranges"][:2], len(merged["ranges"])) == (["A2:B2", "A4:B4"], 5)
    assert merged["count"] == hidden["count"] == 19
    assert (len(hidden["runs"]), hidden["more"]) == (5, True)


@pytest.mark.parametrize(
    "change",
    [
        # A prefix on every tag, as some programs write; single quotes; "true" for 1.
        lambda xml: (
            xml.replace(b"</", b"</x:").replace(b"<", b"<x:").replace(b"<x:/x:", b"</x:")
        ).replace(b"xmlns=", b"xmlns:x="),
        lambda xml: xml.replace(b'"', b"'"),
        lambda xml: xml.replace(b'hidden="1"', b'x14ac:hidden="0" hidden = "true"').replace(
            b"<worksheet", b'<worksheet xmlns:x14ac="urn:x"'
        ),
    ],
    ids=["prefix", "single-quotes", "true"],
)
def test_other_programs_xml_is_understood(change: Callable[[bytes], bytes]) -> None:
    merged, hidden = marks(rewritten(change))
    assert merged == {"ranges": ["A2:A3"], "count": 1}
    assert hidden == {"runs": [[3, 3]], "count": 1, "more": False}


def test_a_tag_cut_by_the_end_of_a_chunk_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = rewritten(lambda xml: xml)
    expected = marks(payload)
    for size in (64, 97, 130):
        monkeypatch.setattr(workbook_files, "CHUNK", size)
        assert marks(payload) == expected


BOMB = b'<!DOCTYPE a [<!ENTITY a "x"><!ENTITY b "&a;&a;">]><worksheet'


def test_a_document_type_is_refused() -> None:
    with pytest.raises(PreparationError) as refused:
        marks(rewritten(lambda xml: xml.replace(b"<worksheet", BOMB)))
    assert refused.value.code == "workbook-unsafe"


def test_the_number_of_marks_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workbook_files, "MAX_MARKS", 10)
    with pytest.raises(PreparationError) as refused:
        marks(book(("Data", [["x"]] * 20)))
    assert refused.value.code == "workbook-unsafe"


def test_a_long_text_without_a_tag_does_not_slow_the_scan() -> None:
    source = io.BytesIO(b'<worksheet><row r="1"/><v ' + b"x" * 60_000_000)
    started = time.perf_counter()
    sheet_marks(source, Sheet(width=1, filled=[1]))
    assert time.perf_counter() - started < SCAN_SECONDS


def test_100_000_rows_are_scanned_in_time() -> None:
    cells = "".join(f'<c r="{letter}{{0}}"><v>1.5</v></c>' for letter in "ABCDEFGHIJ")
    row = f'<row r="{{0}}"{{1}}>{cells}</row>'
    stream = io.BytesIO()
    stream.write(b"<worksheet><sheetData>")
    for number in range(1, 100_002):
        stream.write(row.format(number, "" if number % 3 else ' hidden="1"').encode())
    stream.write(b"</sheetData><mergeCells>")
    for number in range(2, 100_000, 2):
        stream.write(f'<mergeCell ref="A{number}:A{number + 1}"/>'.encode())
    stream.write(b"</mergeCells></worksheet>")
    stream.seek(0)
    started = time.perf_counter()
    found = sheet_marks(stream, Sheet(width=10, filled=list(range(1, 100_002))))
    assert time.perf_counter() - started < SCAN_SECONDS
    assert (found["merged"]["count"], found["hidden"]["count"]) == (49_999, 33_333)


def test_an_empty_workbook_has_no_marks_to_name() -> None:
    workbook = Workbook()
    workbook.active.append(["a"])
    workbook.create_sheet("Two").append(["b"])
    stream = io.BytesIO()
    workbook.save(stream)
    # Two sheets: nothing is read until one is chosen.
    assert "merged" not in read_workbook("run.xlsx", stream.getvalue())
