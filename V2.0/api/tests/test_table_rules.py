"""How a table is read: the cases the browser's quick copies are held to as well."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import source_reader
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.table_rules import (
    LINE_BREAK,
    NUMERIC_HEADER,
    canonical,
    refuse_cell,
    shown_number,
)

CASES = json.loads(
    (Path(__file__).parents[2] / "contracts/fixtures/table-reading-cases.json").read_text("utf-8")
)


@pytest.mark.parametrize("case", CASES["cells"])
def test_text_of_a_spreadsheet_is_cells(case: dict[str, Any]) -> None:
    assert list(source_reader("pasted.tsv", case["text"].encode())) == case["cells"]


@pytest.mark.parametrize("case", CASES["numericFirstRow"])
def test_a_first_row_of_numbers_is_no_header(case: dict[str, Any]) -> None:
    numeric = all(NUMERIC_HEADER.fullmatch(cell.strip()) for cell in case["row"])
    assert numeric == case["numeric"]


@pytest.mark.parametrize("case", CASES["headers"])
def test_a_header_row_names_groups(case: dict[str, Any]) -> None:
    # The grid takes a line break in a cell for a space before anything is read.
    header = [LINE_BREAK.sub(" ", cell) for cell in case["header"]]
    if case["groups"] is None:
        with pytest.raises(PreparationError):
            canonical(case["tableType"], header)
        return
    columns, row_field, blocks = canonical(case["tableType"], header)
    assert [
        [block.label, [columns.index(name) for name in block.columns]] for block in blocks
    ] == case["groups"]
    assert (row_field is None) == (case["tableType"] == "column")


@pytest.mark.parametrize(
    ("text", "point", "comma"),
    [
        ("12%", "12", "12"),
        ("12 %", "12", "12"),
        ("$1,200", "1200", "1.200"),
        ("1.234,50 \u20ac", None, "1234.50"),
        ("-$1,234.5", "-1234.5", None),
        ("1,234,567", "1234567", None),
        ("1 234,5", None, "1234.5"),
        ("1\u202f234.5", "1234.5", None),
        ("1'234", "1234", "1234"),
        ("\u22125", "-5", "-5"),
        ("1,5", None, "1.5"),
        ("1,5e-3", None, "1.5e-3"),
        ("1.234", "1.234", "1234"),
        ("5", "5", "5"),
        *(
            (text, None, None)
            for text in ("", "%", "$", "n/a", "12%%", "1 2", "1,2,3", "1,23,456", "12/03/2024")
        ),
        *((text, None, None) for text in ("<5", "5 mg", "1_000", "nan", "e5", "--5", "\uff11%")),
    ],
)
def test_a_number_written_as_people_do(text: str, point: str | None, comma: str | None) -> None:
    assert (shown_number(text, "."), shown_number(text, ",")) == (point, comma)


@pytest.mark.parametrize(
    ("cells", "offer"),
    [
        (["12%", "7"], ("12%", "12", "")),
        # A plain number with a point says nothing against it.
        (["12%", "1.234"], ("12%", "12", "")),
        (["1,234"], ("1,234", "1234", "1.234")),
        (["12%", "1,234"], ("1,234", "1234", "1.234")),
        (["1,234", "1,5"], ("1,234", "", "1.234")),
        (["1,234", "2.5"], ("1,234", "1234", "")),
        (["1,234", "n/a"], ("1,234", "1234", "1.234")),
        # Both signs in one table: no reading fits, so none is offered.
        (["1,5", "2.5"], ("1,5", "", "")),
    ],
)
def test_the_whole_table_says_what_a_comma_is(
    cells: Sequence[str], offer: tuple[str, str, str]
) -> None:
    with pytest.raises(PreparationError) as refused:
        refuse_cell(cells[0], "WT", 2, cells, x=False)
    params = refused.value.params
    assert refused.value.code == "table-signs"
    assert (params["example"], params["point"], params["comma"]) == offer


def cleaned(table_type: Any, cells: list[list[str]], sign: Any) -> dict[str, Any]:
    return read_pasted(TableRequest(table_type=table_type, cells=cells, decimal_sign=sign))


def test_the_signs_go_from_the_whole_table_and_the_unit_is_told() -> None:
    read = cleaned("column", [["WT", "5%"], ["12%", "1.5%"], ["", "n/a"], ["3%", "2%"]], ".")
    assert read["cells"] == [["WT", "5%"], ["12", "1.5"], ["", "n/a"], ["3", "2"]]
    assert read["percent"] == ["unit"] and read["table"]
    # A plain 1.234 beside 1,5 is a number in thousands.
    assert cleaned("column", [["A"], ["1,5"], ["1.234"]], ",")["cells"][1:] == [["1.5"], ["1234"]]
    # The names of the rows are no numbers; X is one.
    rows = [["Dose", "A"], ["10%", "1,000"]]
    assert cleaned("grouped", rows, ".")["cells"][1] == ["10%", "1000"]
    read = cleaned("xy", rows, ".")
    assert read["cells"][1] == ["10", "1000"] and read["percent"] == ["xUnit"]
    assert "percent" not in cleaned("column", [["A"], ["5"], ["6%"]], ".")
