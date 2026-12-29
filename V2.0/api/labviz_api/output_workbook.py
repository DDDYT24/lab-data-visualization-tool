"""The source data of a package as an Excel workbook, written in the export process."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any


def xlsx_row(sheet: Any, values: Iterable[Any]) -> None:
    # openpyxl takes a quarter of a second to load, so it is imported where it is used: the
    # service starts without it.
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    row = []
    for value in values:
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if isinstance(value, str):
            safe = ILLEGAL_CHARACTERS_RE.sub(lambda match: repr(match[0])[1:-1], value)
            if len(safe) > 32767:
                safe = safe[:32735] + "… [see CSV or analysis JSON]"
            cell = WriteOnlyCell(sheet, value=safe)
            cell.data_type = "s"
            value = cell
        row.append(value)
    sheet.append(row)


def workbook_bytes(sheets: Sequence[tuple[str, Iterable[Iterable[Any]]]], created_at: str) -> bytes:
    from openpyxl import Workbook
    from openpyxl.writer.excel import ExcelWriter

    workbook = Workbook(write_only=True)
    for name, rows in sheets:
        sheet = workbook.create_sheet(name)
        for values in rows:
            xlsx_row(sheet, values)
    # Fix metadata and member times so the preview and frozen file have the same digest.
    timestamp = datetime.fromisoformat(created_at).replace(tzinfo=None)
    workbook.properties.created = workbook.properties.modified = timestamp
    raw = io.BytesIO()
    ExcelWriter(workbook, zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED)).save()
    output = io.BytesIO()
    with zipfile.ZipFile(raw) as source_zip, zipfile.ZipFile(output, "w") as archive:
        for name in source_zip.namelist():
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, source_zip.read(name))
    return output.getvalue()
