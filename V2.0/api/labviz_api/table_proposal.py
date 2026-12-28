"""What a table seems to be, before anybody said so: the one place that proposes how a new table
is read and which chart is drawn first, for a paste, a workbook and a file.

It only proposes. No statistical test follows from it, a table that says nothing clear stays the
plain table of groups, and the next thing the user chooses takes its place.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, NamedTuple

from .dates import means_date
from .engine.layers import first_chart
from .table_rules import is_number, no_value

ProposedTable = Literal["column", "xy", "grouped", "contingency", "survival"]


class TableProposal(NamedTuple):
    table_type: ProposedTable
    #: The kind of the first chart; None where the table has one of its own.
    kind: str | None = None


class Roles(NamedTuple):
    """The columns of a file that hold one record in each row."""

    value: str
    kind: str
    group: str | None = None
    x: str | None = None


#: Rows that are looked at: what a table is shows in its first ones.
ROWS = 5000
#: More groups than this are subjects or labels, not groups of a first chart.
GROUPS = 12
#: A curve needs so many places on its X axis.
PLACES = 4
#: Points stop to be told apart; the shape of so many values shows more.
CROWDED = 200
#: The rows of a table of counts; longer ones are measurements that happen to be whole.
OUTCOMES = 20
#: One column of fewer values is shown as points, not as a distribution.
FEW = 20

#: Headers of what is set or passes by itself, not measured: the X of a chart.
_X = re.compile(
    r"\b(x|time|times|hours?|hrs?|h|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|yrs"
    r"|dates?|ages?|dose|doses|dosage|conc|concs|concentrations?|dilutions?|temperatures?|temp"
    r"|wavelength|frequency|voltage|cycles?|speed|latitude|longitude|lat|long|lon)\b"
    r"|时间|日期|天数|小时|分钟|年份|年龄|剂量|浓度|温度|波长|频率|电压|循环",
    re.IGNORECASE,
)
#: Of these, what runs on by itself: a chart follows it, however many places it has.
_TIME = re.compile(
    r"\b(time|times|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|dates?)\b"
    r"|时间|日期|天数|小时|分钟",
    re.IGNORECASE,
)
#: Headers of numbers that only tell records apart.
_ID = re.compile(
    r"\b(ids?|pid|uid|geoid|nr|number|index|idx|rows?|obs|observation|case|record|serial|sample"
    r"|subjects?|patients?|animals?|participants?|zip|zipcode|postcode|phone|code|barcode"
    r"|stratum|strata|blocks?|plots?|lots?|batch|sites?|wafers?|runs?)\b|\bno\.|#"
    r"|编号|序号|样本|样品|病人|患者|受试者",
    re.IGNORECASE,
)
#: Headers of the number or name of a reading among its like.
_REPEAT = re.compile(r"\b(replicates?|reps?|repeats?|repetition)\b|重复|平行", re.IGNORECASE)
#: Headers of measured quantities: two of them side by side are no two groups.
_QUANTITY = re.compile(
    r"\b(length|width|height|weight|mass|area|volume|perimeter|girth|size|rooms|income|price|cost"
    r"|sales|gdp|salinity|pressure|density|yield|count|rate|ratio|score|concentration|absorbance"
    r"|intensity|activity|energy|power|flow|discharge|ph|od|osmolarity|growth|level)\b"
    r"|长度|宽度|高度|重量|质量|面积|体积|压力|密度|产量|收入|价格|强度|活性|吸光度",
    re.IGNORECASE,
)
#: A unit in brackets at the end of a header.
_UNIT = re.compile(r"[(\[（]([^()\[\]（）]+)[)\]）]\s*$")
_WORDS = re.compile(r"[_.\s]+|(?<=[a-z])(?=[A-Z])")


def _says(pattern: re.Pattern[str], header: str) -> bool:
    return bool(pattern.search(" ".join(_WORDS.split(_UNIT.sub("", header)))))


@dataclass(frozen=True)
class Column:
    header: str
    cells: list[str]

    @cached_property
    def said(self) -> list[str]:
        return [cell for cell in self.cells if cell and not no_value(cell)]

    @cached_property
    def numeric(self) -> bool:
        return bool(self.said) and all(map(is_number, self.said))

    @cached_property
    def names(self) -> bool:
        """Words, or dates: nothing that could be a measurement."""
        return bool(self.said) and not any(map(is_number, self.said))

    @cached_property
    def numbers(self) -> list[float]:
        return [float(cell) for cell in self.said]

    @cached_property
    def levels(self) -> int:
        return len(set(self.said))

    @cached_property
    def whole(self) -> bool:
        return self.numeric and all(number.is_integer() for number in self.numbers)

    @cached_property
    def rising(self) -> bool:
        return self.numeric and all(a <= b for a, b in itertools.pairwise(self.numbers))

    @property
    def unit(self) -> str | None:
        found = _UNIT.search(self.header)
        return found[1].strip().casefold() if found else None

    @cached_property
    def counts_rows(self) -> bool:
        """1, 2, 3 ... : the number of the row."""
        numbers = self.numbers if self.whole else []
        return len(numbers) > 2 and numbers == [numbers[0] + at for at in range(len(numbers))]

    @cached_property
    def identifies(self) -> bool:
        """Tells records apart and says nothing of them."""
        if _says(_X, self.header):
            return False
        if _says(_REPEAT, self.header):
            return self.levels > 1
        if self.names:
            alone = self.levels == len(self.said) and _says(_ID, self.header)
            return alone or self.levels > max(GROUPS, len(self.said) / 2)
        return (self.whole and _says(_ID, self.header)) or (self.counts_rows and not self.header)

    @cached_property
    def codes(self) -> bool:
        """A few numbers that come again and again were set, not measured: 0 and 1, or a dose."""
        return self.numeric and 2 <= self.levels <= GROUPS and self.levels * 4 <= len(self.said)

    @cached_property
    def x(self) -> bool:
        return (self.numeric or self.dated) and _says(_X, self.header)

    @cached_property
    def dated(self) -> bool:
        return self.names and all(map(means_date, self.said[:20]))


def _columns(rows: list[list[str]]) -> list[Column]:
    header, body = rows[0], rows[1 : ROWS + 1]
    return [
        Column(name.strip(), [row[at].strip() if at < len(row) else "" for row in body])
        for at, name in enumerate(header)
    ]


def _series(header: list[str]) -> int:
    """How many names stand above the columns; replicates repeat theirs or leave it blank."""
    return len({name for name in header if name})


def propose_table(rows: list[list[str]]) -> TableProposal:
    """How a grid of values with a header row is read, and its first chart."""
    if len(rows) < 3 or len(rows[0]) < 1:
        return TableProposal("column", first_chart("groups"))
    if sorted(cell.strip().lower() for cell in rows[0]) == ["event", "group", "time"]:
        return TableProposal("survival")
    first, *others = _columns(rows)
    values = [column for column in others if column.said]
    if not values or not all(column.numeric for column in values):
        return _groups([first, *others])
    header = [column.header for column in others]
    replicates = _series(header) < len(others)
    unique = first.levels == len(first.cells)
    if first.names and not first.dated:
        if (
            unique
            and not replicates
            and not _says(_X, first.header)
            and len(values) > 1
            and len(first.cells) <= OUTCOMES
            and all(c.whole and min(c.numbers) >= 0 and len(c.said) == len(c.cells) for c in values)
        ):
            return TableProposal("contingency")
        if len(values) < 2 and unique:
            return TableProposal("grouped", first_chart("one value each"))
        cells = first.levels * _series(header)
        single = sum(len(column.said) for column in values) <= cells
        return TableProposal(
            "grouped", first_chart("matrix" if single and first.levels > 6 else "conditions")
        )
    if first.dated:
        return TableProposal("xy", first_chart("curve"))
    if not first.numeric or len(first.said) < len(first.cells):
        return _groups([first, *others])
    if first.whole and not first.x and replicates and unique and first.levels < PLACES:
        # A few treatments by number.
        return TableProposal("grouped", first_chart("conditions"))
    if first.identifies:
        return TableProposal("grouped", first_chart("groups"))
    if _is_x(first, values, replicates and unique and first.rising):
        return TableProposal("xy", first_chart("curve"))
    return _groups([first, *others])


def _is_x(first: Column, values: list[Column], replicates: bool) -> bool:
    """Whether the first column is where the others were read, and not a group beside them."""
    if replicates or first.x:
        return True
    if any(len(column.said) < len(column.cells) for column in values):
        # Groups differ in size.
        return False
    units = {column.unit for column in values}
    if first.unit and units != {first.unit}:
        return True
    if first.rising and first.levels > PLACES and (first.levels == len(first.cells)):
        return True
    if len(values) > 1:
        return False
    other = values[0]
    if other.unit or (_says(_QUANTITY, first.header) or _says(_QUANTITY, other.header)):
        return True
    low, high = sorted((_middle(first), _middle(other)))
    return other.rising and other.levels > PLACES or (low > 0 and high / low > 5)


def _follows(column: Column, subject: Column) -> bool:
    """Whether one says no more than which subject the row is of."""
    told: dict[str, str] = {}
    return all(
        told.setdefault(name, cell) == cell
        for name, cell in zip(subject.cells, column.cells, strict=True)
    )


def _middle(column: Column) -> float:
    ordered = sorted(map(abs, column.numbers))
    return ordered[len(ordered) // 2]


def _groups(columns: list[Column]) -> TableProposal:
    crowded = max((len(column.said) for column in columns), default=0) > CROWDED
    return TableProposal("column", first_chart("crowded" if crowded else "groups"))


def propose_roles(rows: list[list[str]]) -> Roles | None:
    """Which columns of a file hold the value, its group and its X; None where nothing says so."""
    columns = _columns(rows)
    use = [column for column in columns if column.said and not column.identifies]
    # A letter among numbers is told where it stands; the column is still one of numbers.
    numeric = [c for c in use if c.numeric]
    named = [c for c in use if c.names and not c.dated and 2 <= c.levels <= GROUPS]
    codes = [c for c in numeric if c.codes]
    xs = [c for c in use if c.x and c.levels >= PLACES]
    xs.sort(key=lambda column: not _says(_TIME, column.header))
    # What is the same in all rows of a subject describes it, and was not read in each row.
    subjects = [c for c in columns if c.identifies and c.levels < len(c.said)]
    fixed = [c for c in numeric if any(_follows(c, subject) for subject in subjects)]
    xs = [c for c in xs if c not in fixed]
    free = [c for c in numeric if c not in fixed and c not in xs[:1]]
    # Where all of them were set or scored, the one with the most steps says most.
    measured = [c for c in free if c not in codes and not c.x] or sorted(
        free, key=lambda column: -column.levels
    )
    if not measured:
        return Roles(numeric[0].header, first_chart("values")) if numeric else None
    value = measured[0]
    x = next((c for c in xs if c is not value), None)
    # The weight of a subject is no group; its treatment, a whole number, is one.
    several = named + [c for c in codes if c.whole or c not in fixed]
    groups = [c for c in several if c is not value and c is not x]
    if x and groups and x.levels > GROUPS and not _says(_TIME, x.header):
        # Every record has its own age or temperature: the groups say more.
        x = None
    group = groups[0].header if groups else None
    if x is not None:
        return Roles(value.header, first_chart("curve"), group, x.header)
    if group is None:
        second = next((c for c in measured if c is not value), None)
        if second is None:
            # A few values show themselves; their distribution needs more of them.
            many = len(value.said) > FEW
            return Roles(value.header, first_chart("values" if many else "groups"))
        if not any(c.identifies or c.unit or _says(_QUANTITY, c.header) for c in columns) and (
            propose_table(rows).table_type == "column"
        ):
            # Each column may be a group of its own, which no roles can say.
            return None
        return Roles(second.header, first_chart("curve"), x=value.header)
    crowded = len(value.said) > CROWDED * groups[0].levels
    return Roles(value.header, first_chart("crowded" if crowded else "groups"), group)


def proposed_roles(raw: dict[str, Any]) -> dict[str, str] | None:
    """The proposal for files that were read, by the names of the roles in their plan."""
    names = [name for name in raw["columns"] if not name.startswith("__labviz_")]
    body = [[row["cells"][name] for name in names] for row in raw["rows"][:ROWS]]
    found = propose_roles([names, *body])
    return found and {role: name for role, name in found._asdict().items() if name is not None}
