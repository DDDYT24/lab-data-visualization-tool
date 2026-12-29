"""The rules a table is read by, whether it comes from a file, a paste or a workbook.

How a header row names its columns, what a cell reads as, and what makes a counts or survival
table. The browser has quick copies of three of them (``table-draft.ts``); both are held to
``contracts/table-reading-cases.json``.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, get_args
from uuid import NAMESPACE_URL, uuid5

from pydantic import Field

from .dates import means_date
from .engine.stats.methods.contingency import count_matrix
from .engine.stats.methods.survival import survival_rows
from .refusals import PreparationError, RefusalCode
from .research_contract import ResearchModel

LIMITS = json.loads(
    (Path(__file__).resolve().parents[2] / "contracts/v23-workflow-v1.json").read_text()
)["limits"]


#: The groups or data sets of one table.
MAX_BLOCKS = 128
#: A group's label is its first column's header (``TableBlock.label``).
HEADER_LENGTH = 255


#: The source name of a pasted table; the browser shows it as "Pasted table".
PASTED_NAME = "pasted-table.tsv"


#: The header of the row column when the table leaves it blank and the request names none.
ROW_HEADERS = {"grouped": "Factor B", "xy": "X"}


#: What a row directly below the names of a table is.
LabelRole = Literal["unit", "comment", "data"]
#: How far below the names labels are looked for.
MAX_LABELS = 12
#: How many of them the user can say are data, in the files of one import.
MAX_DATA_ROWS = LIMITS["filesPerImport"] * (MAX_LABELS + 1)
LabelCells = Annotated[
    list[Annotated[str, Field(max_length=2000)]], Field(max_length=LIMITS["columnsPerFile"])
]
#: What ``table_to_long`` writes for each value, in this order.
TABLE_FIELDS = ("group", "sample", "unit", "repeat", "value")
#: Those a table of means adds.
GIVEN_FIELDS = ("error", "n")


#: A line break inside a cell would move every later row to another line of the TSV, so
#: lineage and refusals would no longer name the grid's rows.
LINE_BREAK = re.compile(r"\r\n|\r|\n")


NUMERIC_HEADER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


#: What the values beside each other in a table are. ``paired_rows``: a row of a column table is
#: one unit, read once in each of the two columns.
#: The last three: a group is its mean, the error of it that is named, and n where it is known.
Replicates = Literal[
    "experimental_units",
    "technical_repeats",
    "repeated_units",
    "paired_rows",
    "mean_sd",
    "mean_sem",
    "mean_ci95",
]
ErrorKind = Literal["mean_sd", "mean_sem", "mean_ci95"]
ERROR_KINDS: tuple[ErrorKind, ...] = get_args(ErrorKind)
#: Headers of an error beside a mean, by what they say it is, and of how many values it has.
ERROR_WORDS = {
    "mean_sd": re.compile(
        r"±?\s*(s\.?d\.?|std?\.?\s*dev\.?|standard deviation|标准差)", re.IGNORECASE
    ),
    "mean_sem": re.compile(
        # Se beside As is selenium.
        r"(?!(?-i:Se)$)±?\s*"
        r"(s\.?e\.?(m\.?)?|std?\.?\s*err(or)?\.?|standard error( of the mean)?|标准误差?)",
        re.IGNORECASE,
    ),
    "mean_ci95": re.compile(r"±?\s*(95\s*%\s*)?(c\.?i\.?|置信区间)", re.IGNORECASE),
}
#: Words that do not say which error. "Std" may be a standard as well, so it proposes nothing.
_ERROR = re.compile(r"±|err(or)?\.?|std?\.?|误差", re.IGNORECASE)
_COUNT = re.compile(r"n\s*=?|counts?|例数|样本数|样本量", re.IGNORECASE)
#: What the mean is called beside the name of its group: "WT mean".
_MEAN = re.compile(r"(?<=\S)[\s_.-]*[(（]?(mean|avg|average|均值|平均值?)[)）]?$", re.IGNORECASE)


class TableBlock(ResearchModel):
    """One group of a table: its label and its columns, replicates in order."""

    label: Annotated[str, Field(min_length=1, max_length=255)]
    columns: Annotated[list[str], Field(min_length=1, max_length=128)]


ChartTableType = Literal["contingency", "survival"]


#: Cells struck out in Prism, as [row, column] of a table whose row 0 is its header.
StruckCells = Annotated[
    list[Annotated[list[int], Field(min_length=2, max_length=2)]],
    Field(max_length=LIMITS["aggregateRows"]),
]


class ChartTableStep(ResearchModel):
    """A grid kept for its own chart, without deriving measurement observations."""

    kind: Literal["chart_table"]
    table_type: ChartTableType
    headers: Annotated[
        list[Annotated[str, Field(max_length=255)]], Field(min_length=3, max_length=128)
    ]
    replicates: Literal["experimental_units", "technical_repeats", "repeated_units"] = (
        "experimental_units"
    )
    #: The table is kept with these values and given back with them struck out.
    struck: StruckCells = Field(default_factory=list, exclude_if=lambda value: not value)


#: One for all calls: `json.dumps` makes a new encoder for each value of a table.
_identity = json.JSONEncoder(ensure_ascii=False).encode


def stable_id(namespace: str, *parts: str) -> str:
    return uuid5(NAMESPACE_URL, _identity([namespace, *parts])).hex


def fail(code: RefusalCode, message: str, **params: str | int) -> None:
    raise PreparationError(code, message, **params)


def plain_number(value: str) -> float:
    if "_" in value:
        raise ValueError
    return float(value)


def short(text: str) -> str:
    """A cell as a refusal shows it."""
    return text if len(text) <= 40 else text[:39] + "\u2026"


def is_number(text: str) -> bool:
    try:
        return math.isfinite(plain_number(text))
    except ValueError:
        return False


#: What people and programs write where there is no value. Words that can mean a result ("none",
#: "nd") and Excel's other errors are not among them.
NO_VALUE = frozenset(
    {"na", "n/a", "n.a.", "#n/a", "nan", "null", "missing", *"-.\u2013\u2014", "--"}
)


def no_value(text: str) -> bool:
    return text.strip().casefold() in NO_VALUE


DecimalSign = Literal[".", ","]
#: What spreadsheets put between thousands, beside a point or a comma.
SPACES = " \u00a0\u2009\u202f'\u2019"
_NUMBER = {
    decimal: re.compile(
        rf"([+-]?)\s*([1-9][0-9]{{0,2}}(?P<by>[{other}{SPACES}])[0-9]{{3}}(?:(?P=by)[0-9]{{3}})*"
        rf"|[0-9]*)(?:{re.escape(decimal)}([0-9]*))?([eE][+-]?[0-9]+)?"
    )
    for decimal, other in ((".", ","), (",", "."))
}


PERCENT = "%\uff05"


def _is_sign(char: str) -> bool:
    return char in PERCENT or unicodedata.category(char) == "Sc"


def shown_number(text: str, decimal: DecimalSign) -> str | None:
    """The number of a cell written as people do ("$1,200", "12 %", "1.234,5"), as a plain one.

    None when it is no such number with this decimal sign. The percent sign is only taken away:
    12% is written as 12, as its reader sees it.
    """
    digits = text.strip()
    if len(digits) > 64:
        return None
    found = _NUMBER[decimal].fullmatch(digits)
    if not found:
        signs = [at for at, char in enumerate(digits) if _is_sign(char)]
        if len(signs) > 1 or any(
            re.search("[0-9]", digits[:at]) and re.search("[0-9]", digits[at:]) for at in signs
        ):
            return None
        digits = "".join(char for char in digits if not _is_sign(char)).replace("\u2212", "-")
        digits = digits.strip()
        found = _NUMBER[decimal].fullmatch(digits)
    if not found:
        return None
    sign, whole, by, decimals, power = found.groups()
    if not whole and not decimals:
        return None
    plain = sign + (whole.replace(by, "") if by else whole)
    return plain + (f".{decimals}" if decimals else "") + (power or "")


def _means_number(text: str) -> bool:
    return shown_number(text, ".") is not None or shown_number(text, ",") is not None


def refuse_no_value(cell: str, column: str, row: int, values: Iterable[str]) -> None:
    """Refuse a cell that holds a word for "no value", with how many of the values do."""
    if no_value(cell):
        fail(
            "table-no-value",
            f"Row {row}, {column}: {cell} stands for no value.",
            row=row,
            column=column,
            cell=cell,
            count=sum(map(no_value, values)),
        )


def refuse_cell(text: str, column: str, row: int, others: Iterable[str], *, x: bool) -> None:
    """Refuse a cell that is no number, with the numbers it may mean when it only looks like one.

    ``others`` are the cells the table reads as numbers. A comma is the decimal sign in all of
    them or in none, so one cell can settle what another leaves open.
    """
    cell = text.strip()
    signed = (shown_number(cell, "."), shown_number(cell, ","))
    if signed == (None, None):
        if x:
            fail("table-invalid-x", f"Row {row}: X must be a number.", row=row)
        fail(
            "table-invalid-number",
            f"Row {row}, {column}: expected a number.",
            row=row,
            column=column,
        )
    points = commas = True
    example = None
    signs: set[str] = set()
    for other in others:
        if "." not in other and "," not in other and is_number(other):
            continue
        signs.update(filter(_is_sign, other))
        found = (shown_number(other.strip(), "."), shown_number(other.strip(), ","))
        if found == (None, None):
            continue
        points &= found[0] is not None
        commas &= found[1] is not None
        if example is None and found[0] != found[1] and not is_number(other):
            example = (other.strip(), *found)
    # Without a cell that the two signs read differently, one offer says it all.
    shown, point, comma = example or (cell, *signed)
    commas &= example is not None or not points
    if len(signs) > 1:
        # Dollars beside euros, or beside percentages, are no numbers of one kind.
        points = commas = False
    fail(
        "table-signs",
        f"Row {row}, {column}: {cell} is written with more than a number.",
        row=row,
        column=column,
        cell=cell,
        example=shown if points and commas else cell,
        point=(point if commas else signed[0]) or "" if points else "",
        comma=(comma if points else signed[1]) or "" if commas else "",
    )


def _are_records(rows: list[dict[str, Any]], fields: list[str], numbers: list[str]) -> bool:
    """Whether the rows can be read with all their columns, as a file: one column per group would
    leave a dose or the subject behind. A file needs a name of its own for each column, and plain
    numbers; signs are settled first."""
    named = not any(field.endswith((" (2)", " (3)")) for field in fields)
    cells = (row["cells"][field].strip() for row in rows for field in numbers)
    return len(fields) > 2 and named and all(is_number(c) for c in cells if c and not no_value(c))


def refuse_names(rows: list[dict[str, Any]], fields: list[str], line: int) -> None:
    """Refuse a column of words beside columns of numbers: the names of the rows, or their groups.

    Names that stand once each in the first column make a grouped table. Names that repeat make
    a long table, as R and SPSS keep it: one row per value, its group beside it.
    """
    words: dict[str, list[str]] = {}
    numbers: list[str] = []
    for field in fields:
        filled = [cell for row in rows if (cell := row["cells"][field].strip())]
        said = [cell for cell in filled if not no_value(cell)]
        if said and not any(map(_means_number, said)):
            # Among names, NA is one too: Na beside K.
            words[field] = filled
        elif not all(map(_means_number, said)):
            return
        elif filled:
            numbers.append(field)
    if not numbers:
        return
    first = words[fields[0]] if list(words) == fields[:1] else []
    dates = [cell for cell in first if means_date(cell)]
    # One cell that is no date does not make them names; it is told once they are X.
    dated = 2 * len(dates) > len(first)
    repeated = [field for field, said in words.items() if len(set(said)) < len(said)]
    names = not repeated and len(first) > 1
    values, nameless = ([], []) if names else _long_values(rows, fields, words, repeated, numbers)
    if nameless and not dated:
        fail(
            "table-group-empty",
            f"Row {nameless[0]} has a value and no {repeated[0]}.",
            column=repeated[0],
            row=nameless[0],
            count=len(nameless),
        )
    # A button for each of the first columns of numbers.
    value1, value2, value3, value4 = [*values, "", "", "", ""][:4]
    if dated:
        # Days can also be the names of the rows, or their groups.
        fail(
            "table-dates-first",
            f"Row {line}: {fields[0]} holds dates.",
            column=fields[0],
            cell=dates[0].strip(),
            names="yes" if names else "",
            value1=value1,
            value2=value2,
            value3=value3,
            value4=value4,
        )
    if names:
        fail(
            "table-names-first",
            f"Row {line}: {fields[0]} holds names, not numbers.",
            column=fields[0],
            cell=short(first[0]),
        )
    if values:
        fail(
            "table-long",
            f"{repeated[0]} names a group in every row.",
            column=repeated[0],
            cell=short(words[repeated[0]][0]),
            more="yes" if _are_records(rows, fields, numbers) else "",
            value1=value1,
            value2=value2,
            value3=value3,
            value4=value4,
        )


def _long_values(
    rows: list[dict[str, Any]],
    fields: list[str],
    words: dict[str, list[str]],
    repeated: list[str],
    numbers: list[str],
) -> tuple[list[str], list[int]]:
    """The numbers a long table can be read by, and the rows that lack only their group.

    None can be read while a row lacks it. Sorts `repeated`, so that its group is first.
    """
    # Of two columns that repeat, the one that names more may be the subjects read in each group.
    repeated.sort(key=lambda field: len(set(words[field])))
    counts = [len(set(words[field])) for field in repeated]
    subjects = len(repeated) == 2 and counts[0] < counts[1]
    if not (len(repeated) == 1 or subjects) or counts[0] < 2:
        return [], []
    group = repeated[0]
    at = fields.index(group)
    nameless = [
        row["origins"][fields[0]][0]["row"]
        for row in rows
        if not row["cells"][group].strip() and any(row["cells"][name].strip() for name in numbers)
    ]
    # A few forgotten groups; a column that is mostly empty holds notes.
    if 2 * len(nameless) > len(rows):
        return [], []
    body = [
        [row["cells"][field] for field in fields] for row in rows if row["cells"][group].strip()
    ]
    if any(map(states_limit, words[group])) or (
        subjects and not _names_subjects(body, at, fields.index(repeated[1]))
    ):
        return [], []
    keys = subject_columns(body, at)
    values = [
        name
        for name in numbers
        if [fields.index(name)] != keys and by_group(fields, body, at, fields.index(name))
    ]
    # 1, 2, 3 ... down the rows count them, where there is another column that was measured.
    measured = [
        name
        for name in values
        if not all(
            cell.strip() == str(at)
            for at, cell in enumerate((row[fields.index(name)] for row in body), 1)
        )
    ]
    values = measured or values
    return ([], nameless) if values and nameless else (values, [])


#: What is written for a value beyond what an instrument can tell. It names no group.
_LIMITS_SAID = frozenset(
    {"nd", "n.d.", "bd", "bdl", "bql", "blq", "lod", "loq", "lloq", "uloq", "oor"}
)


def is_value(text: str) -> bool:
    """Whether a cell can stand for a measurement, though it may have to be written otherwise."""
    return is_number(text) or _means_number(text) or no_value(text) or states_limit(text)


def states_limit(text: str) -> bool:
    return text.startswith(("<", ">", "\u2264", "\u2265")) or text.casefold() in _LIMITS_SAID


def _names_subjects(body: list[list[str]], group: int, column: int) -> bool:
    """Whether a column names what was read in each group: once in a group, mostly in several."""
    seen: dict[str, set[str]] = {}
    for row in body:
        name, subject = row[group].strip(), row[column].strip()
        if not name:
            continue
        if not subject or no_value(subject) or name in seen.setdefault(subject, set()):
            return False
        seen[subject].add(name)
    return 2 * sum(len(groups) > 1 for groups in seen.values()) >= max(1, len(seen))


def subject_columns(body: list[list[str]], group: int, value: int | None = None) -> list[int]:
    """The columns of a long table that may say which rows of its groups belong together.

    Names come before numbers: a column of whole numbers may be ids or a second measurement.
    """
    width = len(body[0]) if body else 0
    found = [
        at for at in range(width) if at not in (group, value) and _names_subjects(body, group, at)
    ]
    numbers = [at for at in found if all(is_number(row[at]) for row in body if row[group].strip())]
    names = [at for at in found if at not in numbers]
    whole = [
        at for at in numbers if all(row[at].strip().isdigit() for row in body if row[group].strip())
    ]
    return names or whole


class ByGroup(NamedTuple):
    rows: list[list[str]]
    #: Where the value of each row of the long table went: its row there, then row and column here.
    moved: dict[int, tuple[int, int]]


def by_group(header: list[str], body: list[list[str]], group: int, value: int) -> ByGroup | None:
    """A long table as one column per group, in the order the groups appear, its cells unchanged.

    Where a column names the subjects, the values of one stand in one row, so that the rows can
    be read as pairs. None when it holds no number, a value has no group, two columns may name
    the subjects, or the columns would not be read back as those groups.
    """
    subjects = subject_columns(body, group, value)
    if len(subjects) > 1:
        return None
    names: dict[str, int] = {}
    filled: Counter[str] = Counter()
    lines: dict[str, int] = {}
    moved: dict[int, tuple[int, int]] = {}
    for line, row in enumerate(body, 1):
        name = row[group].strip()
        if not name:
            if row[value].strip():
                return None
            continue
        column = names.setdefault(name, len(names))
        filled[name] += 1
        if subjects:
            at = lines.setdefault(row[subjects[0]].strip(), len(lines) + 1)
        else:
            at = filled[name]
        moved[line] = (at, column)
    height = max((at for at, _ in moved.values()), default=0)
    # One long group beside many short ones would be a grid of blanks.
    if len(names) > MAX_BLOCKS or len(names) * height > 10 * LIMITS["aggregateRows"]:
        return None
    if not any(_means_number(body[line - 1][value]) for line in moved):
        return None
    try:
        blocks = canonical("column", list(names))[2]
    except PreparationError:
        return None
    if [block.columns for block in blocks] != [[name] for name in names]:
        return None
    rows = [list(names), *([""] * len(names) for _ in range(height))]
    for line, (at, column) in moved.items():
        rows[at][column] = body[line - 1][value]
    return ByGroup(rows, moved)


def with_points(rows: list[list[str]]) -> list[list[str]]:
    """The values of a file separated by semicolons: "1,5" is 1.5 there, and "1.234" is 1234.

    As they are when nothing has a decimal comma, when a number with a decimal point says that
    the comma is none, or when "1.234" stands beside "1,234" and nothing settles which is which.
    """
    commas = thousands = settled = False
    for cell in (cell for row in rows for cell in row if "," in cell or "." in cell):
        if shown_number(cell, ",") is None:
            if shown_number(cell, ".") is not None:
                return rows
        elif "," in cell:
            commas = True
            settled = settled or shown_number(cell, ".") is None
        else:
            thousands = True
    if not commas or (thousands and not settled):
        return rows
    return [
        [
            cell
            if ("," not in cell and "." not in cell)
            or any(map(_is_sign, cell))
            or (shown := shown_number(cell, ",")) is None
            else shown
            for cell in row
        ]
        for row in rows
    ]


def without_signs(
    rows: list[list[str]], decimal: DecimalSign, first: int
) -> tuple[list[list[str]], list[bool | None]]:
    """The cells below the header, from column ``first`` on, as plain numbers.

    Beside them, for each column, whether all of its values were percentages; None without any.
    """
    percent = [
        all(any(char in PERCENT for char in cell) for cell in cells) if cells else None
        for cells in (
            [row[at] for row in rows[1:] if _means_number(row[at])] for at in range(len(rows[0]))
        )
    ]
    body = [
        [
            shown
            if at >= first
            and (decimal == "," or not is_number(cell))
            and (shown := shown_number(cell, decimal)) is not None
            else cell
            for at, cell in enumerate(row)
        ]
        for row in rows[1:]
    ]
    return [rows[0], *body], percent


def numbered(columns: list[str]) -> list[str]:
    """``WT, WT`` as ``WT, WT (2)``: the names the table entry gives the replicates of a group."""
    named: list[str] = []
    for index, column in enumerate(columns):
        run = 1
        while run <= index and columns[index - run] == column:
            run += 1
        named.append(column if run == 1 else f"{column} ({run})")
    return named


def canonical(
    table_type: str,
    header: list[str],
    row_header: str | None = None,
    replicates: Replicates = "experimental_units",
) -> tuple[list[str], str | None, list[TableBlock]]:
    """Name every column. A blank header, or the one to its left repeated, continues a block.

    So does the name this gives that column (``WT (2)`` after ``WT``), so a canonical table,
    shown in the grid and read again, keeps its blocks. A real group named ``WT (2)`` right
    after ``WT`` is therefore read as a replicate of WT.

    In a table of means the columns after a mean are its error and its n. Their headers are
    blank, or a word for them ("SD", "WT SD", "n"), which the name they get keeps.
    """
    given = replicates if replicates in ERROR_KINDS else None
    labels = [cell.strip() for cell in header]
    if any(len(label) > HEADER_LENGTH for label in labels):
        fail("table-header-length", "Shorten each header to 255 characters or fewer.")
    row_field = None
    if table_type != "column":
        row_field = labels.pop(0) or row_header or ROW_HEADERS[table_type]
        if row_field in (*TABLE_FIELDS, *(GIVEN_FIELDS if given else ())):
            fail("reshape-collision", "A column is named like a field the table writes.")
    blocks: list[tuple[str, list[str]]] = []
    for label in labels:
        if given and blocks and (word := beside_mean(blocks[-1][0], label)) is not None:
            name, columns = blocks[-1]
            at = len(columns)
            # Another word than the one its place has would turn an n into an error.
            wrong = word and bool(_COUNT.fullmatch(word)) != (at == 2)
            if at > 2 or wrong:
                fail(
                    "table-given-columns",
                    f"{name}: its mean, its error and its n stand side by side, in this order.",
                    group=name,
                )
            if any(kind != given and p.fullmatch(word) for kind, p in ERROR_WORDS.items()):
                fail(
                    "table-given-kind",
                    f"{label} is not the error that the table is read with.",
                    column=label,
                )
            named = label.casefold().startswith(name.casefold()) and label != name
            columns.append(label if named else f"{name} ({word or ('error', 'n')[at - 1]})")
            continue
        following = f"{blocks[-1][0]} ({len(blocks[-1][1]) + 1})" if blocks else None
        if blocks and label in ("", blocks[-1][0], following):
            blocks[-1][1].append(str(following))
        elif not label:
            fail("table-block-label", "Name the first column of each group in the header row.")
        elif any(name == group_of(label, given) for name, _ in blocks):
            fail(
                "table-duplicate-block",
                f"{label} appears twice; keep its columns next to each other.",
                block=label,
            )
        else:
            blocks.append((group_of(label, given), [label]))
    if not blocks:
        fail("table-block-label", "Name the first column of each group in the header row.")
    headers = ([row_field] if row_field else []) + [
        column for _, columns in blocks for column in columns
    ]
    if len(set(headers)) != len(headers) or any(name.startswith("__labviz_") for name in headers):
        fail("invalid-columns", "Headers must be non-empty, unique and not reserved.")
    return headers, row_field, [TableBlock(label=name, columns=columns) for name, columns in blocks]


def group_of(label: str, given: str | None) -> str:
    """The name of a group: in a table of means without the word for its mean."""
    if not given:
        return label
    unit = found[0] if (found := _BRACKETS.search(label)) else ""
    if unit and not _MEAN.search(label):
        # Of "WT mean (mV)" the unit stays.
        name = label[: -len(unit)].rstrip()
        return f"{_MEAN.sub('', name).rstrip(',;，；')} {unit}" if _MEAN.search(name) else label
    return _MEAN.sub("", label).rstrip(",;，；") or label


#: What stands in brackets at the end of a header.
_BRACKETS = re.compile(r"[(（][^()（）]+[)）]$")


def beside_mean(name: str, label: str) -> str | None:
    """What the header of a column says it is beside the mean of ``name``: a word for an error or
    an n, "" where it says nothing, None where it names something else."""
    if label in ("", name, f"{name} (2)", f"{name} (3)"):
        return ""
    if unit := _BRACKETS.search(name):
        # The unit of the mean said again, "Control (mV)", "SD (mV)", or left out: "Control n".
        name, label = name[: unit.start()].rstrip(), label.removesuffix(unit[0]).rstrip()
    word = label
    if label.casefold().startswith(name.casefold()):
        word = label[len(name) :].strip(" _-.,;，；")
        if word[:1] in ("(", "（") and word[-1:] in (")", "）"):
            word = word[1:-1].strip()
    words = (*ERROR_WORDS.values(), _ERROR, _COUNT)
    return word if any(pattern.fullmatch(word) for pattern in words) else None


def given_error(header: Sequence[str]) -> ErrorKind | None:
    """The kind of error that stands beside the means of a table, where its headers say so."""
    found = {
        kind
        for name, label in itertools.pairwise(cell.strip() for cell in header)
        if name and (word := beside_mean(group_of(name, "mean"), label))
        for kind, pattern in ERROR_WORDS.items()
        if pattern.fullmatch(word)
    }
    return next(kind for kind in ERROR_KINDS if kind in found) if len(found) == 1 else None


def struck_values(
    rows: list[list[str]], struck: Sequence[Sequence[int]], first: int
) -> list[tuple[int, int]]:
    """The named cells below the header, from column ``first`` on, that hold a value."""
    return sorted(
        {
            (row, column)
            for row, column in struck
            if 1 <= row < len(rows)
            and first <= column < len(rows[row])
            and rows[row][column].strip()
        }
    )


def without_struck_counts(
    rows: list[list[str]], struck: Sequence[Sequence[int]]
) -> list[list[str]]:
    """The count table as if its struck counts were not there.

    A group or an outcome whose every count is struck out is gone as a whole, and the table of
    the others is a table of its own. A single struck count is unknown: a zero would claim that
    nothing was observed, and leaving out its group or its outcome would drop counts nobody
    struck and test another question. Such a table is refused.
    """
    out = struck_values(rows, struck, 1)
    if not out:
        return rows
    kept = {
        (row, column)
        for row, cells in enumerate(rows)
        for column, cell in enumerate(cells)
        if row and column and cell.strip()
    }.difference(out)
    gone_rows = {row for row, _ in out} - {row for row, _ in kept}
    gone_columns = {column for _, column in out} - {column for _, column in kept}
    for row, column in out:
        if row not in gone_rows and column not in gone_columns:
            group, outcome = rows[0][column].strip() or "?", rows[row][0].strip() or "?"
            fail(
                "contingency-struck",
                f"The count of {outcome} in {group} is struck out; the test needs every count.",
                group=group,
                outcome=outcome,
            )
    return [
        [cell for column, cell in enumerate(cells) if column not in gone_columns]
        for row, cells in enumerate(rows)
        if row not in gone_rows
    ]


def count_table(
    rows: list[list[str]], row_header: str | None, struck: Sequence[Sequence[int]] = ()
) -> dict[str, Any]:
    """M3 grid columns are groups (A), and rows are outcomes (B)."""
    entered = rows
    rows = without_struck_counts(rows, struck)
    if len(rows) < 2 or not any(cell.strip() for row in rows[1:] for cell in row[1:]):
        fail("contingency-empty", "Enter counts before running a test.")
    headers = [cell.strip() for cell in rows[0]]
    if any(len(header.strip()) > HEADER_LENGTH for header in entered[0]):
        fail("table-header-length", "Shorten each header to 255 characters or fewer.")
    groups = headers[1:]
    if not all(groups) or len(set(groups)) != len(groups):
        fail("invalid-columns", "Group headers must be non-empty and unique.")
    body = rows[1:]
    outcomes = [row[0].strip() for row in body]
    for row_number, row in enumerate(entered[1:], start=2):
        if not row[0].strip():
            fail("table-row-label", "Enter an outcome in the first column.", row=row_number)
    if len(set(outcomes)) != len(outcomes):
        fail("contingency-outcomes", "Each outcome must have a unique label.")
    counts = count_matrix(tuple(zip(*(row[1:] for row in body), strict=True)))
    corner, *names = (cell.strip() for cell in entered[0])
    return {
        "cells": [
            [corner or row_header or ROW_HEADERS["grouped"], *names],
            *([row[0].strip(), *row[1:]] for row in entered[1:]),
        ],
        "table": {"groups": groups, "outcomes": outcomes, "counts": counts},
        "refusal": None,
    }


def survival_table(rows: list[list[str]], struck: Sequence[Sequence[int]] = ()) -> dict[str, Any]:
    """Each row describes one subject followed to an event or a censoring time.

    A subject with a struck value is left out whole, from the number at risk on: without its
    time or its event it says nothing, and kept as censored it would claim a follow-up.
    """
    if not rows:
        fail("empty-input", "No measurement rows were found.")
    header = [cell.strip().lower() for cell in rows[0]]
    if len(header) != 3 or set(header) != {"time", "event", "group"}:
        fail("survival-columns", "Use three columns named time, event and group.")
    time, event, group = (header.index(name) for name in ("time", "event", "group"))
    out = {row for row, _ in struck_values(rows, struck, 0)}
    kept = [number for number in range(1, len(rows)) if number not in out]
    subjects = [(rows[number][time], rows[number][event], rows[number][group]) for number in kept]
    try:
        values = survival_rows(subjects)
    except PreparationError as error:
        # The method counts the rows it was given; the grid shows the struck ones as well.
        if "row" in error.params:
            error.params["row"] = kept[int(error.params["row"]) - 2] + 1
        raise
    return {"cells": [header, *rows[1:]], "table": {"rows": values}, "refusal": None}


def read_chart_grid(
    cells: list[list[str]],
    kind: ChartTableType,
    row_header: str | None = None,
    struck: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    if kind == "contingency":
        return count_table(cells, row_header, struck)
    return survival_table(cells, struck)


def chart_columns(width: int) -> list[str]:
    # The first count-table heading may coincide with a group label.
    return [f"column_{index + 1}" for index in range(width)]


def source_cells(raw: dict[str, Any], columns: list[str]) -> list[list[str]]:
    return [[row["cells"][column] for column in columns] for row in raw["rows"]]


def validate_chart_source(raw: dict[str, Any], step: ChartTableStep) -> None:
    columns = chart_columns(len(step.headers))
    if raw["columns"][:-2] != columns or [source["name"] for source in raw["sources"]] != [
        PASTED_NAME
    ]:
        detail = "Save the chart table from its grid."
        fail("invalid-research-plan", detail, detail=detail)
    cells = [step.headers, *source_cells(raw, columns)]
    read_chart_grid(cells, step.table_type, struck=step.struck)
