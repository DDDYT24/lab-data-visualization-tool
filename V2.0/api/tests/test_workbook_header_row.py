"""Column names below row 1 of an Excel sheet: the row is asked for, then read from there."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_workbook_files import ROWS, book

from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import parse_sources
from labviz_api.workbook_files import read_workbook

TITLED: list[list[Any]] = [
    ["Plate reader export"],
    [],
    ["Operator", "J. Doe"],
    ["group", "value", "note"],
    ["WT", 1.5, None],
    [],
    ["KO", 2.5, "late"],
]


def asked(rows: list[list[Any]], header_row: int | None = None) -> dict[str, Any]:
    return read_workbook("run.xlsx", book(("Data", rows)), header_row=header_row)


@pytest.mark.parametrize(
    "rows",
    [
        TITLED,
        [[], ["x"], [1]],
        # Two header rows, as under a merged group name.
        [["", "WT", ""], ["dose", "a", "b"], [1, 2, 3]],
        [["", "WT", "KO"], ["dose", "a", "b"], [1, 2, 3]],
        [["x", "x"], ["a", "b"], [1, 2]],
    ],
    ids=["title", "blank", "two-rows", "two-full-rows", "repeated"],
)
def test_the_row_is_asked_for_where_row_1_cannot_name_the_columns(rows: list[list[Any]]) -> None:
    read = asked(rows)
    assert (read["sheet"], read["headerRow"], read["text"]) == ("Data", None, "")
    assert [item["row"] for item in read["top"]] == [
        number for number, row in enumerate(rows, 1) if row
    ]


def test_a_table_below_a_title_keeps_excels_row_numbers() -> None:
    assert asked(TITLED)["top"][:3] == [
        {"row": 1, "cells": ["Plate reader export"]},
        {"row": 3, "cells": ["Operator", "J. Doe"]},
        {"row": 4, "cells": ["group", "value", "note"]},
    ]
    read = asked(TITLED, 4)
    assert read["headerRow"] == 4
    raw = parse_sources("p", [("run.xlsx [Data].tsv", read["text"].encode())])
    assert raw["columns"][:3] == ["group", "value", "note"]
    assert [
        (row["origins"]["value"][0]["row"], row["cells"]["group"], row["cells"]["value"])
        for row in raw["rows"]
    ] == [(5, "WT", "1.5"), (7, "KO", "2.5")]


def test_a_sheet_that_starts_with_its_names_is_not_asked_about() -> None:
    read, strict = asked(ROWS), asked(ROWS, 1)
    assert read["headerRow"] == 1
    assert read["text"] == strict["text"]


def test_row_names_without_a_header_are_not_asked_about() -> None:
    read = asked([["", "mpg", "am"], ["Mazda RX4", 21, "manual"], ["Duster 360", 14.3, "auto"]])
    assert read["headerRow"] == 1
    raw = parse_sources("p", [("run.xlsx [Data].tsv", read["text"].encode())])
    assert raw["columns"][:3] == ["Row", "mpg", "am"]


def test_names_over_readings_side_by_side_are_not_asked_about() -> None:
    rows: list[list[Any]] = [["Dose", "Drug A", "Drug A"], [0.1, 1.8, None], [1, 10, 13]]
    read = asked(rows)
    assert read["headerRow"] == 1
    assert read["text"] == asked(rows, 1)["text"]


def test_a_stray_cell_far_below_is_refused_by_its_row_and_not_asked_about() -> None:
    rows: list[list[Any]] = [["x", "y"], *([n, n] for n in range(100)), [1, 2, "stray"]]
    read = asked(rows)
    assert read["headerRow"] == 1
    with pytest.raises(PreparationError) as refused:
        parse_sources("p", [("a.tsv", read["text"].encode())])
    assert (refused.value.code, refused.value.params["row"]) == ("row-width", 102)


@pytest.mark.parametrize(
    ("row", "code", "params"),
    [(2, "workbook-header", {"row": 3}), (8, "workbook-empty", {})],
)
def test_a_row_without_names_cannot_be_chosen(row: int, code: str, params: dict[str, int]) -> None:
    with pytest.raises(PreparationError) as refused:
        asked(TITLED, row)
    assert (refused.value.code, refused.value.params) == (code, params)


def test_a_formula_above_the_names_does_not_matter() -> None:
    rows: list[list[Any]] = [["=TODAY()"], ["x"], [1]]
    assert asked(rows, 2)["text"] == "\r\nx\r\n1\r\n"
    with pytest.raises(PreparationError) as refused:
        asked([["x"], ["=1+1"], ["y"], [1]], 2)
    assert refused.value.code == "workbook-formula"


def test_what_is_shown_of_the_first_rows_is_bounded() -> None:
    rows: list[list[Any]] = [["title"], *([["x" * 500] * 40] * 200)]
    top = asked(rows)["top"]
    assert len(top) == 50
    assert [len(cell) for cell in top[-1]["cells"]] == [60] * 8


def test_the_route_takes_the_row_and_the_table_becomes_a_revision(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research"
        files = {"file": ("run.xlsx", book(("Data", TITLED)))}
        assert client.post(url + "/workbook", files=files).json()["headerRow"] is None
        read = client.post(url + "/workbook", files=files, data={"headerRow": "4"}).json()
        assert read["headerRow"] == 4
        source = {"files": ("run.xlsx [Data].tsv", read["text"].encode())}
        inspected = client.post(url + "/inspect", files=source).json()
        assert (inspected["columns"][:3], inspected["rows"]) == (["group", "value", "note"], 2)
        for row in ("0", "100002", "x"):
            response = client.post(url + "/workbook", files=files, data={"headerRow": row})
            assert response.status_code == 422
