"""Excel workbooks as source files: values and rows as Excel shows them, refusals otherwise."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from test_research_api import project, settings, unlock

from labviz_api import processing
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import parse_sources
from labviz_api.workbook_files import read_workbook


def book(*sheets: tuple[str, list[list[Any]]]) -> bytes:
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets:
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


ROWS: list[list[Any]] = [
    ["group", "value", "note"],
    ["WT", 0.1, "two\nlines"],
    [],
    ["KO", 90, None],
    ["KO", 1.23456789012345, datetime(2026, 1, 2)],
]


def test_values_keep_their_digits_and_rows_their_numbers() -> None:
    read = read_workbook("run.xlsx", book(("Data", ROWS)))
    assert (read["sheets"], read["sheet"]) == (["Data"], "Data")
    raw = parse_sources("p", [("run.xlsx [Data].tsv", read["text"].encode())])
    assert raw["columns"][:3] == ["group", "value", "note"]
    assert [[row["cells"][name] for name in raw["columns"][:3]] for row in raw["rows"]] == [
        ["WT", "0.1", "two lines"],
        ["KO", "90", ""],
        ["KO", "1.23456789012345", "2026-01-02"],
    ]
    assert [row["origins"]["value"][0]["row"] for row in raw["rows"]] == [2, 4, 5]


def test_a_sheet_is_chosen_where_several_hold_values() -> None:
    payload = book(("One", ROWS), ("Empty", []), ("Two", [["x"], [1]]))
    read = read_workbook("run.xlsx", payload)
    assert (read["sheets"], read["sheet"], read["text"]) == (["One", "Two"], None, "")
    assert read_workbook("run.xlsx", payload, "Two")["text"] == "x\r\n1\r\n"


def damaged() -> bytes:
    content = bytearray(book(("Data", ROWS)))
    content[len(content) // 3 : len(content) // 2] = b"\0" * (len(content) // 2 - len(content) // 3)
    return bytes(content)


def without(part: str) -> bytes:
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(book(("Data", ROWS)))) as old,
        zipfile.ZipFile(stream, "w") as new,
    ):
        for name in old.namelist():
            if name != part:
                new.writestr(name, old.read(name))
    return stream.getvalue()


@pytest.mark.parametrize(
    ("name", "make", "code"),
    [
        ("a.xls", lambda: b"", "workbook-format"),
        ("a.xlsx", lambda: b"not a workbook", "workbook-unreadable"),
        ("a.xlsx", damaged, "workbook-unreadable"),
        ("a.xlsx", lambda: without("xl/workbook.xml"), "workbook-unreadable"),
        ("a.xlsx", lambda: without("xl/worksheets/sheet1.xml"), "workbook-empty"),
        ("a.xlsx", lambda: book(("Data", [])), "workbook-empty"),
        ("a.xlsx", lambda: book(("Data", [["x"], ["=1+1"]])), "workbook-formula"),
        ("a.xlsx", lambda: book(("Data", [["x"] * 129])), "column-limit"),
    ],
)
def test_what_cannot_be_read_is_refused(name: str, make: Callable[[], bytes], code: str) -> None:
    with pytest.raises(PreparationError) as refused:
        read_workbook(name, make())
    assert refused.value.code == code
    if code == "workbook-formula":
        assert refused.value.params == {"cell": "A2"}


def test_a_workbook_that_unpacks_too_large_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processing, "MAX_XLSX_UNCOMPRESSED_BYTES", 1000)
    with pytest.raises(PreparationError) as refused:
        read_workbook("a.xlsx", book(("Data", ROWS)))
    assert refused.value.code == "workbook-unsafe"


def test_the_route_reads_a_sheet_and_stores_nothing(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research"
        files = {"file": ("run.xlsx", book(("One", ROWS), ("Two", ROWS)))}
        assert client.post(url + "/workbook", files=files).json()["sheet"] is None
        read = client.post(url + "/workbook", files=files, data={"sheet": "Two"}).json()
        assert read["text"].startswith("group\tvalue\tnote")
        assert client.get(url).json()["revisionId"] is None
