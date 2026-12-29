"""The rows below the names of a pasted table: units, comments, or data.

Laboratories write such rows in more ways than rules can know, and a wrong guess averages two
samples. So the guess is only shown: which row is what, the name each column gets and which columns
are one group. Nothing is drawn of the table before the user has confirmed or corrected it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .refusals import PreparationError
from .table_proposal import (
    TableProposal,
    known_units,
    labels_below,
    named_by,
    one_name_each,
    propose_table,
    says_quantity,
)
from .table_rules import MAX_LABELS, LabelRole, canonical, is_number, is_value, no_value

#: The values of a column are known from so many rows below all labels.
KNOWN_BY = 200


class Reading(NamedTuple):
    #: What each row directly below the names is; the last one is the first row of data.
    roles: list[LabelRole]
    #: The name of each column, by these roles or as the user wrote them.
    names: list[str]
    #: The columns of each group, by their places.
    groups: list[tuple[str, list[int]]]
    #: False where the labels do not tell which columns are repeats: each has a name of its own.
    clear: bool
    proposal: TableProposal
    refusal: dict[str, Any] | None


def _blank(cell: str) -> bool:
    return not cell or no_value(cell)


def label_rows(rows: list[list[str]]) -> list[int]:
    """Which rows near the names may be labels, by their places; none in an ordinary table."""
    rows = [[cell.strip() for cell in row] for row in rows[: 1 + MAX_LABELS + KNOWN_BY]]
    body = rows[1:]
    if len(body) < 2:
        return []
    # Below all labels, or in the last third where there are few rows.
    tail = body[MAX_LABELS:] if len(body) >= 3 * MAX_LABELS else body[-max(1, len(body) // 3) :]
    columns = list(zip(*tail, strict=True))
    numeric = [
        any(map(is_number, said)) and all(map(is_value, said))
        for said in ([cell for cell in column if cell] for column in columns)
    ]
    named = any(cell and not is_value(cell) for cell in columns[0])
    # Nothing above an X or a name; a first group can lack a value, so it is asked.
    filled = any(columns[0])
    found: list[int] = []
    for at, row in enumerate(body[:MAX_LABELS], 1):
        if not any(row):
            continue
        numbers = any(map(is_number, row[1:]))
        words = any(
            number and not is_value(cell) and any(map(str.isalpha, cell))
            for cell, number in zip(row, numeric, strict=True)
        ) and not (row[0] and is_value(row[0]))
        without_x = numbers and not row[0] and filled
        if not (words or without_x or (numbers and named and says_quantity(row[0]))):
            # Below the first row of data there are no labels.
            break
        found.append(at)
    # The table is no table if nothing is left.
    return found if any(numeric) and found and found[-1] < len(body) else []


def _plain(row: list[str]) -> list[str]:
    cells = ["" if _blank(cell.strip()) else cell.strip() for cell in row]
    while cells and not cells[-1]:
        cells.pop()
    return cells


def unread_labels(rows: list[list[str]], data_rows: list[list[str]]) -> bool:
    """Whether a row may be a label that the user has not said is data."""
    known = [_plain(row) for row in data_rows]
    return any(_plain(rows[at]) not in known for at in label_rows(rows))


def labels_in_files(raw: dict[str, Any], data_rows: list[list[str]] | None) -> list[dict[str, Any]]:
    """The files of an import that have rows near their names which may be labels, and those rows
    with the first row of data below them."""
    names = [name for name in raw["columns"] if not name.startswith("__labviz_")]
    near: dict[str, list[list[str]]] = {}
    for row in raw["rows"]:
        rows = near.setdefault(row["cells"]["__labviz_source"], [names])
        if len(rows) <= MAX_LABELS + KNOWN_BY:
            rows.append([row["cells"][name] for name in names])
    return [
        {"file": file, "rows": rows[1 : label_rows(rows)[-1] + 1]}
        for file, rows in near.items()
        if unread_labels(rows, data_rows or [])
    ]


def refuse_labels(raw: dict[str, Any], data_rows: list[list[str]] | None) -> None:
    """Files are drawn only once the user has said what such rows are, as a pasted table is."""
    if labels_in_files(raw, data_rows):
        raise PreparationError(
            "table-labels-open",
            "Say what the rows below the names are.",
            files=len(raw["sources"]),
        )


def _guess(rows: list[list[str]], count: int) -> list[LabelRole]:
    found = labels_below(rows)
    known = found[1] if found else 0
    body = [rows[0], *rows[1 + count :]]
    with_x = propose_table(body).table_type != "column"
    roles: list[LabelRole] = []
    for at, row in enumerate(rows[1 : 1 + count], 1):
        if "unit" not in roles and known_units(row):
            roles.append("unit")
        elif at <= known or not any(map(is_number, row)):
            roles.append("comment")
        elif _blank(row[0]) or not is_number(row[0]):
            roles.append("comment" if with_x else "data")
        else:
            roles.append("data")
    return roles


def _told_apart(names: list[str], units: list[list[str]], others: list[list[str]]) -> list[str]:
    """A name for each column that no other has, of all that is said above it."""
    bracketed = [[cell and f"({cell})" for cell in row] for row in units]
    whole = [
        " ".join(filter(None, cells)) for cells in zip(names, *bracketed, *others, strict=True)
    ]
    return [
        name if whole.count(name) == 1 else f"{name} [{at}]".strip()
        for at, name in enumerate(whole)
    ]


def read_labels(
    rows: list[list[str]], roles: list[LabelRole] | None = None, names: list[str] | None = None
) -> Reading | None:
    """How a table with labels below its names is read: by the program's guess, or by what the
    user says of the rows and the names. None for an ordinary table."""
    rows = [[cell.strip() for cell in row] for row in rows]
    found_at = label_rows(rows)
    if not found_at:
        return None
    count = found_at[-1]
    if roles is None or len(roles) != count + 1:
        roles = [*_guess(rows, count), "data"]
    below = rows[1 : 1 + len(roles)]
    others = [row for row, role in zip(below, roles, strict=True) if role == "comment"]
    units = [row for row, role in zip(below, roles, strict=True) if role == "unit"]
    data = [row for row, role in zip(below, roles, strict=True) if role == "data"]
    body = [*data, *rows[1 + len(roles) :]]
    clear = True
    if names is None or len(names) != len(rows[0]):
        found = named_by(rows[0], units, others)
        clear = found is not None
        names = found or _told_apart(rows[0], units, others)
        if clear and (repeats := one_name_each([names, *body])):
            names = repeats
    proposal = propose_table([names, *body])
    groups: list[tuple[str, list[int]]] = []
    refusal = None
    if proposal.table_type in ("column", "grouped", "xy"):
        try:
            headers, _, blocks = canonical(
                proposal.table_type, names, None, proposal.replicates or "experimental_units"
            )
            groups = [
                (block.label, [headers.index(column) for column in block.columns])
                for block in blocks
            ]
        except PreparationError as error:
            refusal = error.body()
    return Reading(roles, names, groups, clear, proposal, refusal)
