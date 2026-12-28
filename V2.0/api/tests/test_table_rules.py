"""How a table is read: the cases the browser's quick copies are held to as well."""

import json
from pathlib import Path
from typing import Any

import pytest

from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import source_reader
from labviz_api.table_rules import LINE_BREAK, NUMERIC_HEADER, canonical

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
