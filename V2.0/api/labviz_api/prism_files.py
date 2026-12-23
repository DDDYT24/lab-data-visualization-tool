"""Data tables of a GraphPad Prism ``.pzfx`` file, as grids of the table entry.

The file is XML written by someone else, so it is read with a bare expat parser that refuses a
DOCTYPE (where entity declarations live) and stops at fixed bounds. Only data tables are read;
analyses, graphs and layouts are skipped. The structure follows the R package ``pzfx`` (MIT).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from xml.parsers import expat

from .refusals import PreparationError
from .research_preparation import LIMITS, fail
from .research_tables import HEADER_LENGTH, LINE_BREAK

MAX_DEPTH = 64
MAX_ELEMENTS = 2_000_000
#: Of all grids together. Short columns are padded, so a small file can ask for large grids.
MAX_CELLS = 2_000_000
#: Prism itself stops at 500. Each table takes far more memory than its empty tag in the file.
MAX_TABLES = 5_000
CHUNK = 1 << 16
TABLE_TYPES = {
    "OneWay": "column",
    "TwoWay": "grouped",
    "XY": "xy",
    "Contingency": "contingency",
    "Survival": "survival",
}
COLUMNS = ("RowTitlesColumn", "XColumn", "YColumn")
REPLICATE = re.compile(r" \(\d+\)$")
PLAIN_NUMBER = re.compile(r"([+-]?[0-9]*)(?:[.,]([0-9]*))?((?:[eE][+-]?[0-9]+)?)")


@dataclass
class Column:
    kind: str
    title: str = ""
    #: The subcolumns, each a list of (text, struck out).
    subcolumns: list[list[tuple[str, bool]]] = field(default_factory=list)


@dataclass
class Table:
    attributes: dict[str, str]
    title: str = ""
    columns: list[Column] = field(default_factory=list)

    def of(self, kind: str) -> list[Column]:
        return [column for column in self.columns if column.kind == kind]


class Reader:
    """Collects the tables; everything outside them passes by unread."""

    def __init__(self) -> None:
        self.path: list[str] = []
        self.elements = 0
        self.tables: list[Table] = []
        self.text: list[str] | None = None
        self.struck = False

    def doctype(self, *_: Any) -> None:
        fail("prism-unsafe", "The file declares a document type, which Prism files do not.")

    def start(self, tag: str, attributes: dict[str, str]) -> None:
        self.elements += 1
        self.path.append(tag)
        if self.elements == 1 and tag != "GraphPadPrismFile":
            fail("prism-unreadable", "This is not a Prism data file.")
        if self.elements > MAX_ELEMENTS or len(self.path) > MAX_DEPTH:
            fail("prism-unsafe", "The file is nested too deeply or holds too many elements.")
        place = self.path[1:]
        if place in (["Table"], ["HugeTable"]):
            if len(self.tables) == MAX_TABLES:
                fail("prism-unsafe", "The file holds too many tables.")
            self.tables.append(Table(attributes))
        elif place[:1] not in (["Table"], ["HugeTable"]):
            return
        elif len(place) == 2 and tag in COLUMNS:
            self.tables[-1].columns.append(Column(tag))
        elif len(place) == 3 and place[1] in COLUMNS and tag == "Subcolumn":
            self.tables[-1].columns[-1].subcolumns.append([])
        elif tag == "Title" and (len(place) == 2 or (len(place) == 3 and place[1] in COLUMNS)):
            self.text = []
        elif tag == "d" and len(place) == 4 and place[1] in COLUMNS and place[2] == "Subcolumn":
            self.text = []
            self.struck = attributes.get("Excluded", "0") not in ("", "0")

    def characters(self, text: str) -> None:
        # Labels may hold formatting elements; their text is the label's.
        if self.text is not None:
            self.text.append(text)

    def end(self, tag: str) -> None:
        depth = len(self.path) - 1
        self.path.pop()
        if self.text is None:
            return
        if tag == "d" and depth == 4:
            value = "".join(self.text).strip()
            self.tables[-1].columns[-1].subcolumns[-1].append((value, self.struck))
        elif tag == "Title" and depth in (2, 3):
            owner = self.tables[-1] if depth == 2 else self.tables[-1].columns[-1]
            owner.title = LINE_BREAK.sub(" ", "".join(self.text)).strip()
        else:
            return
        self.text = None


def parse(payload: bytes) -> list[Table]:
    reader = Reader()
    parser = expat.ParserCreate()
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = reader.doctype
    parser.StartElementHandler = reader.start
    parser.EndElementHandler = reader.end
    parser.CharacterDataHandler = reader.characters
    try:
        for at in range(0, len(payload), CHUNK):
            parser.Parse(payload[at : at + CHUNK], False)
        parser.Parse(b"", True)
    except PreparationError:
        raise
    except (expat.ExpatError, LookupError, ValueError) as exc:
        raise PreparationError("prism-unreadable", "This is not a Prism data file.") from exc
    return reader.tables


def letter(index: int) -> str:
    """The name Prism gives a data set by its place: A to Z, then AA."""
    return (letter(index // 26 - 1) if index >= 26 else "") + chr(ord("A") + index % 26)


def number_text(text: str) -> str:
    """Prism writes "90." for 90, and the decimal separator of the computer it ran on."""
    match = PLAIN_NUMBER.fullmatch(text)
    if match is None:
        return text
    whole, decimals, exponent = match.groups()
    return f"{whole}.{decimals}{exponent}" if decimals else f"{whole}{exponent}"


def headers_of(columns: list[Column], row_title: str = "") -> list[str]:
    """One header per subcolumn: the title, then blanks, which continue a group.

    Prism allows equal and empty titles. Left as they are, two data sets of the same name side
    by side would be read as the replicates of one, so a title that repeats gets its letter. So
    does one the table entry would give a replicate (``WT (2)``), and one that names the rows.
    """
    headers: list[str] = []
    used = {row_title} if row_title else set()
    for index, column in enumerate(columns):
        title = column.title or f"Data Set-{letter(index)}"
        width = max(1, len(column.subcolumns))
        while REPLICATE.sub("", title) in used or not used.isdisjoint(
            replicate_names(title, width)
        ):
            title += f" [{letter(index)}]"
        used.update(replicate_names(title, width))
        headers += [title, *[""] * (width - 1)]
    return headers


def replicate_names(title: str, width: int) -> list[str]:
    return [title, *(f"{title} ({at})" for at in range(2, width + 1))]


def turned(grid: dict[str, Any]) -> dict[str, Any]:
    """Prism counts groups in rows and outcomes in columns; the counts grid has them turned."""
    grid["cells"] = [list(row) for row in zip(*grid["cells"], strict=True)]
    grid["struck"] = sorted([column, row] for row, column in grid["struck"])
    return grid


def subjects(grid: dict[str, Any], cells_left: int) -> dict[str, Any]:
    """Prism marks a subject's event in its group's column; the survival grid has a row for each."""
    header, *body = grid["cells"]
    struck = {(row, column) for row, column in grid["struck"]}
    rows = [["time", "event", "group"]]
    marks = []
    for column, group in enumerate(header[1:], 1):
        for at, cells in enumerate(body, 1):
            if not cells[column]:
                continue
            rows.append([cells[0], cells[column], group])
            if (at, column) in struck:
                marks.append([len(rows) - 1, 1])
    if len(rows) - 1 > LIMITS["aggregateRows"]:
        fail("row-limit", "The table exceeds 100,000 rows.")
    if len(rows) * 3 > cells_left:
        fail("prism-unsafe", "The tables of the file hold too many cells.")
    return grid | {"cells": rows, "struck": marks}


def grid_of(table: Table, cells_left: int) -> dict[str, Any]:
    kind = table.attributes.get("TableType", "")
    table_type = TABLE_TYPES.get(kind)
    if table_type is None:
        kind = kind[:40]
        fail("prism-table-type", f"Prism {kind} tables are not read.", type=kind or "?")
        raise AssertionError  # ``fail`` always raises; this narrows the type.
    # Written only where a cell holds more than one value; a table of plain values has none.
    if table.attributes.get("YFormat", "replicates") != "replicates":
        fail("prism-summary", "The table holds means with errors, not the values themselves.")
    values = table.of("YColumn")
    # A column Prism keeps for the next data set has neither a title nor a value.
    while values and not values[-1].title:
        if any(text for cells in values[-1].subcolumns for text, _ in cells):
            break
        values.pop()
    fields = [cells for column in values for cells in column.subcolumns or [[]]]
    width = len(fields) + (table_type != "column")
    if width > LIMITS["columnsPerFile"]:
        fail("column-limit", "A table can have at most 128 columns.")
    height = max((at + 1 for s in fields for at, (text, _) in enumerate(s) if text), default=0)
    if not height:
        fail("prism-empty", "The table holds no values.")
    if height > LIMITS["aggregateRows"]:
        fail("row-limit", "The table exceeds 100,000 rows.")
    if (height + 1) * width > cells_left:
        fail("prism-unsafe", "The tables of the file hold too many cells.")
    titles = [cells for column in table.of("RowTitlesColumn") for cells in column.subcolumns[:1]]
    x_columns = table.of("XColumn")
    xs = x_columns[0].subcolumns[0] if x_columns and x_columns[0].subcolumns else []

    def at(cells: list[tuple[str, bool]], row: int) -> tuple[str, bool]:
        return cells[row] if row < len(cells) else ("", False)

    notes = []
    x_title = x_columns[0].title if x_columns else ""
    with_x = table_type in ("xy", "survival")
    with_rows = table_type in ("grouped", "contingency")
    header = headers_of(values, x_title if with_x else "")
    if any(len(title) > HEADER_LENGTH for title in header):
        fail("table-header-length", "Shorten each header to 255 characters or fewer.")
    body = []
    struck = []
    for row in range(height):
        cells = [at(cells, row) for cells in fields]
        lead: list[tuple[str, bool]] = []
        if with_x:
            text, out = at(xs, row)
            lead = [(number_text(text), out)]
        elif with_rows:
            title = LINE_BREAK.sub(" ", at(titles[0], row)[0]) if titles else ""
            # Prism names a row without a title by its number.
            lead = [(title or (f"Row {row + 1}" if any(text for text, _ in cells) else ""), False)]
        body.append([text for text, _ in lead] + [number_text(text) for text, _ in cells])
        # A point whose X is struck out is out with all its values.
        whole_row = any(out for _, out in lead)
        struck += [
            [row + 1, column + len(lead)]
            for column, (text, out) in enumerate(cells)
            if text and (out or whole_row)
        ]
    if not with_rows and any(text for cells in titles for text, _ in cells):
        notes.append("rowTitles")
    if with_x:
        if table.attributes.get("XFormat") == "date":
            notes.append("xDates")
        if x_columns and len(x_columns[0].subcolumns) > 1:
            notes.append("xError")
        header = [x_title, *header]
    elif with_rows:
        header = ["", *header]
    grid = {"tableType": table_type, "cells": [header, *body], "struck": struck, "notes": notes}
    if table_type == "contingency":
        return turned(grid)
    return subjects(grid, cells_left) if table_type == "survival" else grid


def read_prism(filename: str, payload: bytes) -> dict[str, Any]:
    """Every data table of the file: its grid, or the reason it is not read."""
    if len(payload) > LIMITS["singleFileBytes"]:
        fail("single-file-limit", f"{filename}: the file exceeds 50 MiB.", file=filename)
    if not filename.lower().endswith(".pzfx"):
        fail("prism-format", "Save the file from Prism as .pzfx first.")
    tables = []
    cells_left = MAX_CELLS
    for index, table in enumerate(parse(payload), 1):
        entry: dict[str, Any] = {"name": table.title or f"Data {index}", "refusal": None}
        try:
            entry |= grid_of(table, cells_left)
            cells_left -= len(entry["cells"]) * len(entry["cells"][0])
        except PreparationError as error:
            entry |= {"tableType": None, "cells": [], "struck": [], "notes": []}
            entry["refusal"] = error.body()
        tables.append(entry)
    if not tables:
        fail("prism-no-tables", "The file holds no data tables.")
    return {"file": filename, "tables": tables}
