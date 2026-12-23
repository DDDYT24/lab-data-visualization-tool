"""Files made by others: each is read right or refused by a code, never read wrong (V2.7 M7)."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_prism_files import xml
from test_research_api import settings, unlock
from test_workbook_files import book

from labviz_api import processing
from labviz_api.main import create_app
from labviz_api.prism_files import MAX_TABLES, read_prism
from labviz_api.processing import ProcessingError, formula_free, load_dataframe
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import parse_sources
from labviz_api.workbook_archive import CHUNK, MAX_PART_TAGS
from labviz_api.workbook_files import read_workbook

API = "/api/v1"
SHEET = "xl/worksheets/sheet1.xml"
MAIN = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
HEADER = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><v>20</v></c></row>'


def refusal(read: Callable[[], Any]) -> str:
    with pytest.raises((ProcessingError, PreparationError)) as refused:
        read()
    return str(refused.value.code)  # type: ignore[attr-defined]


def with_part(name: str, content: str | bytes, base: bytes | None = None) -> bytes:
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(base or book(("Data", [["x", "y"], [1, 2]])))) as old,
        zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as new,
    ):
        for member in {*old.namelist(), name}:
            new.writestr(member, content if member == name else old.read(member))
    return stream.getvalue()


def sheet(rows: str, after: str = "") -> bytes:
    data = f"<worksheet {MAIN}><sheetData>{HEADER}{rows}</sheetData>{after}</worksheet>"
    return with_part(SHEET, data)


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        # pandas took the first column for row names and gave x the values of y.
        (b"x,y\n1,2,3\n4,5,6\n", "uneven-rows"),
        (b"x,y\na,2,3\nb,5,6\n", "uneven-rows"),
        (b"x,y\n1,2,\n3,4,\n", "uneven-rows"),
        # Decimal commas of a spreadsheet in German: 1,5 was read as 5.
        (b"x;y\n1,5;2,5\n3,5;4,5\n", "uneven-rows"),
        # 10 with a NUL inside was read as 1.
        (b"x,y\n1\x000,2\n3,4\n", "invalid-text-encoding"),
        ("x,y\n1,2\n".encode("utf-16-le"), "invalid-text-encoding"),
        ("x,y\n1,2\n".encode("utf-16"), "invalid-text-encoding"),
        ("组,值\n甲,1\n".encode("gbk"), "invalid-text-encoding"),
        (b"," * 2_000_000 + b"\n1\n", "too-many-columns"),
        (b"x\n" + b"," * 2_000_000 + b"\n", "too-many-columns"),
        # 40 MB of these rows would fill ten billion cells.
        (b",".join(b"c%d" % i for i in range(500)) + b"\n" + b"1\n" * 50_001, "too-many-cells"),
    ],
    ids=[
        "shifted",
        "names",
        "last comma",
        "semicolon",
        "nul",
        "utf-16-le",
        "utf-16",
        "gbk",
        "header",
        "row",
        "gaps",
    ],
)
@pytest.mark.parametrize("name", ["a.csv", "a.txt"])
def test_a_text_file_that_would_be_read_wrong_is_refused(
    name: str, payload: bytes, code: str
) -> None:
    if name == "a.txt" and payload.startswith(b"x;y"):
        frame = load_dataframe(payload, name)[0]  # Here the separator is found.
        assert frame.to_numpy().tolist() == [["1,5", "2,5"], ["3,5", "4,5"]]
        return
    assert refusal(lambda: load_dataframe(payload, name)) == code


def test_blank_lines_are_no_header() -> None:
    payload = b"\n\nrun 7,\n\nx,y\n1,2\n\n3,4\n"
    frame = load_dataframe(payload, "a.csv", header_row=2)[0]
    assert frame.to_dict("list") == {"x": [1, 3], "y": [2, 4]}


def test_a_research_source_with_a_nul_is_refused() -> None:
    payload = b"g,y\nA,1\x000\n"
    assert refusal(lambda: parse_sources("p", [("a.csv", payload)])) == "source-encoding"


@pytest.mark.parametrize(
    ("document", "code"),
    [
        ('[{"x": 1, "x": 99, "y": 2}]', "duplicate-columns"),
        ('[{"x": {"a": 1}, "y": 2}]', "nested-values"),
        (json.dumps([{str(i): 1} for i in range(501)]), "too-many-columns"),
        (json.dumps({f"c{i}": [1] for i in range(501)}), "too-many-columns"),
    ],
    ids=["twice", "nested", "records", "columns"],
)
def test_json_that_is_no_table_is_refused(document: str, code: str) -> None:
    assert refusal(lambda: load_dataframe(document.encode(), "a.json")) == code


def test_json_is_measured_before_its_gaps_are_filled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processing, "MAX_TABLE_CELLS", 100)

    def table(*_: Any) -> None:
        raise AssertionError("The table was built.")

    monkeypatch.setattr(pd, "DataFrame", table)
    records = [{str(i): 1} for i in range(20)]
    columns = {f"c{i}": {str(i): 1} for i in range(20)}
    for document in (records, columns):
        with pytest.raises(ProcessingError) as refused:
            load_dataframe(json.dumps(document).encode(), "a.json")
        assert refused.value.code == "too-many-cells"


@pytest.mark.parametrize(
    "document",
    [
        [{"x": 1, "y": 3}, {"x": 2, "y": 4}],
        {"x": [1, 2], "y": [3, 4]},
        {"x": {"0": 1, "1": 2}, "y": {"0": 3, "1": 4}},
    ],
)
def test_json_tables_are_read_as_before(document: Any) -> None:
    frame = load_dataframe(json.dumps(document).encode(), "a.json")[0]
    assert frame.to_dict("list") == {"x": [1, 2], "y": [3, 4]}


@pytest.mark.parametrize(
    "payload",
    [
        with_part(
            "xl/styles.xml", f"<styleSheet {MAIN}>{'<a/>' * (MAX_PART_TAGS + 1)}</styleSheet>"
        ),
        with_part("xl/styles.xml", "<a>" * (MAX_PART_TAGS + 1)),
        sheet("", "<a/>" * (MAX_PART_TAGS + 1)),
        sheet(f"<row>{'<c/>' * (MAX_PART_TAGS + 1)}</row>"),
        sheet("<row/>" * 1_048_577),
        sheet(f'<row><c t="inlineStr"><is><t>{"a" * 3 * CHUNK}</t></is></c></row>'),
        # Read without a word, these lost a row and a value.
        sheet('<row r="3"><c r="A3"><v>3</v></c></row><row r="2"><c r="A2"><v>2</v></c></row>'),
        sheet('<row r="2"><c r="B2"><v>2</v></c><c r="A2"><v>1</v></c></row>'),
        sheet('<row r="2"><c r="A2"><v>1</v></c><c r="A2"><v>99</v></c></row>'),
    ],
    ids=["elements", "depth", "after", "cells", "rows", "text", "row order", "order", "twice"],
)
def test_a_workbook_excel_does_not_write_is_refused(payload: bytes) -> None:
    assert len(payload) < 100_000
    assert refusal(lambda: read_workbook("a.xlsx", payload)) == "workbook-unsafe"
    assert refusal(lambda: load_dataframe(payload, "a.xlsx")) == "unsafe-workbook"


def test_a_value_in_the_last_cell_does_not_widen_every_row() -> None:
    last = '<row r="1048576"><c r="{}1048576"><v>9</v></c></row>'
    assert refusal(lambda: load_dataframe(sheet(last.format("XFD")), "a.xlsx")) == (
        "too-many-columns"
    )
    assert refusal(lambda: load_dataframe(sheet(last.format("SF")), "a.xlsx")) == "too-many-cells"
    far = '<row r="900000000"><c r="A900000000"><v>9</v></c></row>'
    assert refusal(lambda: load_dataframe(sheet(far), "a.xlsx")) == "unsafe-workbook"


def test_the_place_of_a_button_is_no_row() -> None:
    button = "<controls><from><xdr:row>7</xdr:row></from><to><xdr:row>2</xdr:row></to></controls>"
    payload = sheet(
        '<row r="2"><c r="A2"><v>1</v></c><c r="B2"><v>2</v></c></row>',
        button.replace("<controls>", '<controls xmlns:xdr="urn:x">'),
    )
    assert load_dataframe(payload, "a.xlsx")[0].to_numpy().tolist() == [[1, 2]]
    assert read_workbook("a.xlsx", payload)["text"] == "10\t20\r\n1\t2\r\n"


def test_a_formula_without_a_value_is_no_empty_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[list[Any]] = [["x", "y"], [1, "=A2*2"], [3, None]]
    with pytest.raises(ProcessingError, match="B2 is a formula") as refused:
        load_dataframe(book(("Data", rows)), "a.xlsx")
    assert refused.value.code == "formula-without-value"
    # One above the column names is not read, and an empty text is a value.
    above = book(("Data", [["=1+1"], *rows[:1], [1, None]]))
    assert load_dataframe(above, "a.xlsx", header_row=2)[0]["x"].tolist() == [1]
    text = '<row r="2"><c r="A2"><v>1</v></c><c r="B2" t="str"><f>IF(A2,"")</f><v></v></c></row>'
    assert load_dataframe(sheet(text), "a.xlsx")[0].isna().to_numpy().tolist() == [[False, True]]


@pytest.fixture
def client(tmp_path: Path) -> Any:
    with TestClient(create_app(settings(tmp_path)), raise_server_exceptions=False) as client:
        unlock(client)
        yield client


def cleaned(client: TestClient, name: str, payload: bytes) -> list[list[str]]:
    created = client.post(f"{API}/projects", files={"file": (name, payload)})
    url = f"{API}/projects/{created.json()['projectId']}/exports/cleaned-data.csv"
    answer = client.get(url)
    assert answer.status_code == 200, answer.text
    return list(csv.reader(io.StringIO(answer.content.decode("utf-8-sig"))))


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        # 20 digits came back out of the project as -6101065172474983726.
        ("a.csv", b"x,y\n12345678901234567890,2\n3,4\n"),
        ("a.csv", b"x,y\n1234567890123456789012345678901,2\n3,4\n"),
        ("a.json", b'[{"x": 123456789012345678901234567890, "y": 2}, {"x": 3, "y": 4}]'),
        ("a.xlsx", sheet("<row><c><v>123456789012345678901234567890</v></c><c><v>2</v></c></row>")),
    ],
    ids=["20 digits", "31 digits", "json", "xlsx"],
)
def test_a_number_beyond_64_bits_stays_the_number(
    client: TestClient, name: str, payload: bytes
) -> None:
    written = float(cleaned(client, name, payload)[1][0])
    assert f"{written:.10e}".startswith("1.2345678901")


def test_a_cleaned_table_runs_no_formula_of_its_source(client: TestClient) -> None:
    risky = ["=1+1", "@SUM(A1)", "+cmd|' /C calc'!A0", "-HYPERLINK(1)", "\t=2"]
    plain = ["+/+", "-/- (KO)", "-", "+5 °C", "a=b"]
    stream = io.StringIO()
    csv.writer(stream).writerows([["=g()", "y"], *([text, "1"] for text in risky + plain)])
    header, *rows = cleaned(client, "a.csv", stream.getvalue().encode())
    assert header == ["'=g()", "y"]
    assert [row[0] for row in rows] == ["'" + text for text in risky] + plain


def test_formula_free_leaves_numbers_alone() -> None:
    frame = load_dataframe(b"x,y\n-1,2.5\n,4\n", "a.csv")[0]
    assert formula_free(frame).equals(frame)


def test_half_a_character_is_refused_and_leaves_no_project(client: TestClient) -> None:
    body = '{"table": {"tableType": "column", "cells": [["\\ud83d", "B"], ["1", "4"]]}}'
    refused = client.post(
        f"{API}/projects/table", content=body, headers={"content-type": "application/json"}
    )
    assert (refused.status_code, refused.json()["code"]) == (422, "invalid-text")
    assert client.get(f"{API}/projects").json()["projects"] == []


def test_the_tables_of_a_prism_file_are_bounded() -> None:
    assert refusal(lambda: read_prism("a.pzfx", xml("<Table/>" * (MAX_TABLES + 1)))) == (
        "prism-unsafe"
    )
    long = read_prism("a.pzfx", xml(f'<Table TableType="{"q" * 100_000}"/>'))["tables"][0]
    assert len(json.dumps(long)) < 1_000
