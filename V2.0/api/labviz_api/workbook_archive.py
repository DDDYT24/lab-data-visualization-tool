"""What an Excel workbook is made of, checked before any reader builds it in memory.

A workbook is a ZIP of XML files written by someone else. Few bytes can unpack to millions of
elements, and openpyxl keeps some of them for every tag it meets. So every part is unpacked once
here as a stream, in which the tags are counted and the order of the rows and cells is checked.
"""

from __future__ import annotations

import codecs
import io
import re
import zlib
from collections.abc import Iterator
from itertools import chain
from typing import IO
from xml.parsers import expat
from zipfile import BadZipFile, ZipFile

from .engine.fit.errors import ProcessingError

MAX_XLSX_ENTRIES = 5_000
MAX_XLSX_UNCOMPRESSED_BYTES = 500 * 1024 * 1024
#: What is read at once of a workbook's part until its first tag.
XML_HEAD = 8_192
CHUNK = 1 << 20
#: Rows and merged ranges of one sheet, and comments, to bound the scan for the first two.
MAX_MARKS = 2_000_000
#: The rows of an Excel sheet.
MAX_SHEET_ROWS = 1_048_576
#: Opening and closing tags from the start of one row to the next, and before and after the rows.
#: The widest row Excel has holds 16,384 cells.
MAX_ROW_TAGS = 1_000_000
#: The same in the shared texts, about 1.5 million of them, and in any other part.
MAX_TEXT_TAGS = 6_000_000
MAX_PART_TAGS = 1_000_000
#: Bytes read at once without a tag. A cell holds at most 32,767 characters.
MAX_TEXT_RUN = 500_000
#: The first bytes of UTF-16 with a byte order mark, and of a "<" without one.
UTF_16 = {b"\xff\xfe": "utf-16", b"\xfe\xff": "utf-16", b"<\0": "utf-16-le", b"\0<": "utf-16-be"}
#: Comments, texts and instructions, in which a "<" is no markup.
NO_MARKUP = re.compile(rb"<!--|<!\[CDATA\[|<\?")
NO_MARKUP_ENDS = {b"<!--": b"-->", b"<![CDATA[": b"]]>", b"<?": b"?>"}
ROOT_TAG = re.compile(rb"<([\w.-]+:)?worksheet[\s>]")
ROW_NUMBER = re.compile(rb"""[^<>]*?\sr\s*=\s*["']([0-9]{1,18})["']""")
CELL_COLUMN = re.compile(rb"""<(?:[\w.-]+:)?c\s(?:[^<>]*?\s)?r\s*=\s*["']([A-Z]+)""")

EMPTY_FORMULA = re.compile(
    rb"<(?:[\w.-]+:)?c(\s[^<>]*)?>\s*<(?:[\w.-]+:)?f(?:\s[^<>]*)?(?:/>|>[^<>]*</(?:[\w.-]+:)?f>)\s*"
    rb"(?:<(?:[\w.-]+:)?v(?:\s*/>|>\s*</(?:[\w.-]+:)?v>)\s*)?</(?:[\w.-]+:)?c>"
)
CELL = re.compile(rb"""\sr\s*=\s*["']([A-Z]+([0-9]+))["']""")
#: A formula whose result is an empty text has the type of a text and no value.
EMPTY_TEXT = re.compile(rb"""\st\s*=\s*["']str["']""")


def unsafe(message: str) -> ProcessingError:
    return ProcessingError(message, "unsafe-workbook")


def uncounted() -> ProcessingError:
    """The parser would find tags in an encoding in which they are not found here."""
    return ProcessingError(
        "A part of the workbook is in an unusual encoding.", "unreadable-workbook"
    )


class _Root(Exception):
    """The name of a part's first tag, as soon as it is known."""


def root_of(part: IO[bytes]) -> str | None:
    """The first tag of an XML part without its prefix, or None for a part that is no XML.

    A DOCTYPE, the only place to declare entities that expand, stands before that tag and is
    refused. The parser is the one openpyxl reads the part with, so what this one does not
    understand, in whatever encoding, stops that one at the same place.
    """

    def declared(*_: object) -> None:
        raise unsafe("The workbook declares a document type; Excel writes none.")

    def started(tag: str, _: object) -> None:
        raise _Root(tag.rsplit(":", 1)[-1])

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = declared
    parser.StartElementHandler = started
    try:
        while chunk := part.read(XML_HEAD):
            parser.Parse(chunk, False)
        # A long comment can still be waiting for its end.
        parser.Parse(b"", True)
    except _Root as found:
        return str(found.args[0])
    except ProcessingError:
        raise
    except (expat.ExpatError, LookupError, ValueError):
        pass
    return None


def markup(source: IO[bytes]) -> Iterator[bytes]:
    """A sheet's XML in chunks that end between tags, without the parts that are no markup.

    UTF-16 becomes UTF-8. Other encodings are taken to have the tags in ASCII, as UTF-8 has.
    """
    start = source.read(CHUNK)
    codec = next((codec for mark, codec in UTF_16.items() if start.startswith(mark)), None)
    decoder = codecs.getincrementaldecoder(codec)("replace") if codec else None
    tail = b""
    closing = b""
    skipped = 0
    for read in chain([start], iter(lambda: source.read(CHUNK), b"")):
        chunk = tail + (decoder.decode(read).encode() if decoder else read)
        tail = b""
        kept = []
        at = 0
        # Nearly every chunk has neither, and a single byte is found far faster than the pattern.
        unusual = b"!" in chunk or b"?" in chunk
        while closing or unusual:
            if closing:
                end = chunk.find(closing, at)
                if end < 0:
                    break
                at, closing = end + len(closing), b""
            elif opened := NO_MARKUP.search(chunk, at):
                kept.append(chunk[at : opened.start()])
                at, closing = opened.end(), NO_MARKUP_ENDS[opened[0]]
                skipped += 1
                if skipped > MAX_MARKS:
                    raise unsafe("The sheet holds too many comments.")
            else:
                break
        rest = chunk[at:]
        if closing:
            # The mark that closes it may be cut in two.
            tail = rest[1 - len(closing) :]
        else:
            # So may a tag; no tag looked for is long.
            opening = rest.rfind(b"<")
            if opening > rest.rfind(b">"):
                rest, tail = rest[:opening], rest[opening:]
                if len(tail) > CHUNK:
                    tail = b""
            kept.append(rest)
        yield b"".join(kept)


def check_part(root: str, source: IO[bytes]) -> None:
    """Refuse a part with more tags than Excel writes, before a reader keeps something for each."""
    limit = MAX_TEXT_TAGS if root == "sst" else MAX_PART_TAGS
    tags = 0
    for chunk in markup(source):
        tags += chunk.count(b"<")
        if tags > limit:
            raise unsafe("A part of the workbook holds too many elements.")
        if root == "sst":
            check_text(chunk)
    if not tags:
        raise uncounted()


def check_text(chunk: bytes) -> None:
    if len(chunk) > MAX_TEXT_RUN and b"<" not in chunk:
        raise unsafe("A cell of the workbook holds more text than Excel allows.")


def check_sheet(source: IO[bytes]) -> None:
    """Refuse a worksheet whose rows are wider or more than Excel's, or not in their order.

    openpyxl builds a whole row before it hands it over, and what follows the rows as well. It
    gives a row for every number a sheet leaves out, and passes over, without a word, a row that
    comes after a later one and a cell that comes after the last column of its row.
    """
    row = rows = tags = 0
    column = b""
    row_tag: re.Pattern[bytes] | None = None
    for chunk in markup(source):
        check_text(chunk)
        if row_tag is None and (found := ROOT_TAG.search(chunk)):
            # With the prefix of the sheet: the place of a button is an ``xdr:row``.
            row_tag = re.compile(b"<" + re.escape(found[1] or b"") + rb"row(?=[\s/>])")
        for index, piece in enumerate(row_tag.split(chunk) if row_tag else [chunk]):
            if index:
                number = ROW_NUMBER.match(piece)
                following = int(number[1]) if number else row + 1
                if following <= row:
                    raise unsafe("The rows of a sheet are not in their order.")
                row, tags, column = following, 0, b""
                rows += 1
                if rows > MAX_SHEET_ROWS:
                    raise unsafe("A sheet has more rows than Excel allows.")
            tags += piece.count(b"<")
            if tags > MAX_ROW_TAGS:
                raise unsafe("A part of the workbook holds too many elements.")
            for letters in CELL_COLUMN.findall(piece):
                if (len(letters), letters) <= (len(column), column):
                    raise unsafe("The cells of a row are not in their order.")
                column = letters
    if row_tag is None:
        raise uncounted()


def unsaved_formula(source: IO[bytes], first_row: int) -> str | None:
    """The first cell from that row on with a formula and no result, which reads as empty.

    Programs that do not calculate write their formulas like this.
    """
    rest = b""
    for chunk in markup(source):
        text = rest + chunk
        for found in EMPTY_FORMULA.finditer(text):
            attributes = found[1] or b""
            cell = CELL.search(attributes)
            if not EMPTY_TEXT.search(attributes) and (cell is None or int(cell[2]) >= first_row):
                return cell[1].decode() if cell else "A cell"
        # The last cell may go on in the next chunk.
        rest = text[max(0, *(text.rfind(end) for end in (b"</c>", b":c>", b"<row", b":row"))) :]
    return None


def validate_xlsx_archive(payload: bytes) -> None:
    """Refuse a workbook that would take too much to read, before any part of it is parsed."""
    try:
        with ZipFile(io.BytesIO(payload)) as archive:
            members = archive.infolist()
            if len(members) > MAX_XLSX_ENTRIES:
                raise unsafe("The workbook contains too many internal files.")
            if sum(member.file_size for member in members) > MAX_XLSX_UNCOMPRESSED_BYTES:
                raise unsafe("The expanded workbook is too large to process safely.")
            for member in members:
                try:
                    with archive.open(member) as part:
                        root = root_of(part)
                    if root is None:
                        continue
                    with archive.open(member) as part:
                        if root == "worksheet":
                            check_sheet(part)
                        else:
                            check_part(root, part)
                except (BadZipFile, RuntimeError, OSError, EOFError, zlib.error):
                    # Damaged or protected: reading the workbook says so, if it needs this part.
                    continue
    except BadZipFile as exc:
        raise ProcessingError(
            "The workbook is unreadable or password protected.", "unreadable-workbook"
        ) from exc
