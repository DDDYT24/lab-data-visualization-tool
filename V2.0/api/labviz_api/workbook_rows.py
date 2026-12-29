"""The values in the rows of a worksheet, in one pass over its XML.

openpyxl opens the workbook and knows its shared texts and formats of dates. Its own rows are not
used: it builds a tree and an object for every cell, and has to go through the sheet twice, once
for the values and once for the formulas, to tell an empty cell from a formula without a result.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from xml.parsers import expat

from .table_rules import LIMITS, fail

CHUNK = 1 << 16
#: A wider sheet is refused; one column more is read, to notice it.
WIDTH = LIMITS["columnsPerFile"]


class UnsavedFormula(str):
    """Stands for a formula that has no result in the file."""


def rows_of(sheet: Any) -> Iterator[list[Any]]:
    """Each row up to its last value, None where a cell is empty; a row left out has none.

    `validate_xlsx_archive` has seen the sheet: its rows and cells are in their order.
    """
    from openpyxl.utils import column_index_from_string
    from openpyxl.utils.datetime import from_excel, from_ISO8601
    from openpyxl.xml.constants import SHEET_MAIN_NS

    book, shared = sheet.parent, sheet._shared_strings
    dates, spans = book._date_formats, book._timedelta_formats
    row_tag, cell_tag, value_tag, formula_tag, text_tag, sound_tag = (
        f"{SHEET_MAIN_NS} {name}" for name in ("row", "c", "v", "f", "t", "rPh")
    )
    parser = expat.ParserCreate(namespace_separator=" ")
    parser.buffer_text = True
    places: dict[str, int] = {}
    ready: list[tuple[int, list[Any]]] = []
    number = column = 0
    row: list[Any] = []
    cell: dict[str, str] = {}
    text: list[str] = []
    formula = sound = False

    def value_of() -> Any:
        kind = cell.get("t", "n")
        if not text:
            if formula and kind != "str":
                return UnsavedFormula()
            # One whose result is an empty text has the type of a text and no value.
            # An empty text in the cell itself is what some programs write for no value.
            return "" if formula else None
        value = text[0] if len(text) == 1 else "".join(text)
        if kind == "s":
            return shared[int(value)]
        if kind == "b":
            return bool(int(value))
        if kind == "d":
            return from_ISO8601(value)
        if kind != "n":
            return value
        amount = float(value) if "." in value or "e" in value or "E" in value else int(value)
        style = int(cell.get("s", 0))
        if style not in dates:
            return amount
        try:
            return from_excel(amount, book.epoch, timedelta=style in spans)
        except (OverflowError, ValueError):
            return "#VALUE!"  # As Excel shows a date before its first or after its last.

    def started(tag: str, attributes: dict[str, str]) -> None:
        nonlocal number, column, row, cell, formula, sound
        if tag == cell_tag:
            cell, formula = attributes, False
            text.clear()
        elif tag == value_tag:
            # The first one with a text counts, should there be two.
            parser.CharacterDataHandler = None if text else text.append
        elif tag == formula_tag:
            formula = True
        elif tag == row_tag:
            stated = float(attributes.get("r", number + 1))
            if not stated.is_integer():
                raise ValueError("A row has no whole number.")
            number, column, row = int(stated), 0, []
        elif tag == sound_tag:
            sound = True
        elif tag == text_tag and not sound:
            # The runs of a text in the cell itself; how it is said aloud is none of it.
            parser.CharacterDataHandler = text.append
        else:
            parser.CharacterDataHandler = None

    def ended(tag: str) -> None:
        nonlocal column, sound
        if tag in (value_tag, text_tag):
            parser.CharacterDataHandler = None
        elif tag == cell_tag:
            before = column
            if place := cell.get("r"):
                letters = place.rstrip("0123456789")
                column = places.get(letters) or column_index_from_string(letters)
                places[letters] = column
                if column <= before:
                    raise ValueError("The cells of a row are not in their order.")
            else:
                column += 1
            if column <= WIDTH + 1 and (value := value_of()) is not None:
                row.extend([None] * (column - 1 - len(row)))
                row.append(value)
        elif tag == row_tag:
            ready.append((number, row))
        elif tag == sound_tag:
            sound = False

    parser.StartElementHandler = started
    parser.EndElementHandler = ended
    given = 0
    with sheet._get_source() as source:
        while chunk := source.read(CHUNK):
            broken: Exception | None = None
            try:
                parser.Parse(chunk, False)
            except Exception as error:
                # The rows before it come first: they may be all that is asked for.
                broken = error
            for at, values in ready:
                # Blank rows count too: a few bytes can state a row number in the millions.
                while given < at:
                    given += 1
                    if given > LIMITS["aggregateRows"] + 1:
                        fail("row-limit", "The sheet exceeds 100,000 rows.")
                    yield values if given == at else []
            ready.clear()
            if broken is not None:
                raise broken
        parser.Parse(b"", True)
