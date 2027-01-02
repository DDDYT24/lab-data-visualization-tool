"""What a table seems to be, before anybody said so: the one place that proposes how a new table
is read and which chart is drawn first, for a paste, a workbook and a file.

It only proposes. No statistical test follows from it, a table that says nothing clear stays the
plain table of groups, and the next thing the user chooses takes its place.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, NamedTuple

from .dates import means_date
from .engine.layers import first_chart
from .refusals import PreparationError
from .table_rules import (
    ErrorKind,
    beside_mean,
    canonical,
    given_error,
    group_of,
    is_number,
    is_value,
    no_value,
    states_limit,
)

ProposedTable = Literal["column", "xy", "grouped", "contingency", "survival"]


class TableProposal(NamedTuple):
    table_type: ProposedTable
    #: The kind of the first chart; None where the table has one of its own.
    kind: str | None = None
    #: What the columns beside each other are, where the headers say so.
    replicates: ErrorKind | None = None


class Roles(NamedTuple):
    """The columns of a file that hold one record in each row."""

    value: str
    kind: str
    group: str | None = None
    x: str | None = None


#: Rows that are looked at: what a table is shows in its first ones.
ROWS = 2000
# Of a longer file, as many rows again from this many places.
SPOTS = 20
#: More groups than this are subjects or labels, not groups of a first chart.
GROUPS = 12
#: A curve needs so many places on its X axis.
PLACES = 4
#: Points stop to be told apart; the shape of so many values shows more.
CROWDED = 200
#: The rows of a table of counts; longer ones are measurements that happen to be whole.
OUTCOMES = 20
#: Rows of labels below the names: units, comments and one more.
LABEL_ROWS = 3
#: One column of fewer values is shown as points, not as a distribution.
FEW = 20

#: Headers of what is set or passes by itself, not measured: the X of a chart.
_X = re.compile(
    r"\b(x|time|times|timestamps?|hours?|hrs?|h|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|yrs"
    r"|dates?|ages?|dose|doses|dosage|conc|concs|concentrations?|dilutions?|temperatures?|temp"
    r"|wavelength|frequency|voltage|cycles?|passages?|generations?|speed|latitude|longitude|lat"
    r"|long|lon)\b|时间|日期|天数|小时|分钟|年份|年龄|剂量|浓度|温度|波长|频率|电压|循环|代数",
    re.IGNORECASE,
)
#: Of these, what runs on by itself: a chart follows it, however many places it has.
_TIME = re.compile(
    r"\b(time|times|timestamps?|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|dates?)\b"
    r"|时间|日期|天数|小时|分钟",
    re.IGNORECASE,
)
#: Of a dose or a time, which one it is: "High dose" and "Day 7" name a group and no axis.
_DEGREE = re.compile(r"\b(low|mid|middle|medium|high)\b|[低中高]|\d", re.IGNORECASE)
#: Headers of numbers that only tell records apart.
_ID = re.compile(
    r"\b(ids?|pid|uid|geoid|nr|number|index|idx|rows?|obs|observation|case|record|serial|sample"
    r"|subjects?|patients?|animals?|participants?|zip|zipcode|postcode|phone|code|barcode"
    r"|stratum|strata|blocks?|plots?|lots?|batch|sites?|wafers?|runs?)\b|\bno\.|#"
    r"|编号|序号|样本|样品|病人|患者|受试者",
    re.IGNORECASE,
)
#: Headers of what is numbered where there are many of them, and may be the lines of a curve where
#: there are few.
_SUBJECT = re.compile(
    r"\b(mouse|mice|rats?|trees?|students?|respondents?|persons?|donors?|specimens?|users?"
    r"|tags?|chips?|members?|employees?|customers?|accounts?|orders?|invoices?|mrn|ssn|tel|telephone|mobile"
    r"|postal|(patient|subject|sample|animal|mouse|student|user|customer|case|record|donor)ids?)\b"
    r"|小鼠|大鼠|动物|学生|个体|电话|手机|邮编|身份证|学籍|耳标|号$",
    re.IGNORECASE,
)
#: Headers of the number or name of a reading among its like.
_REPEAT = re.compile(r"\b(replicates?|reps?|repeats?|repetition)\b|重复|平行", re.IGNORECASE)
#: A reading among its like, with what was read in front of it: rep1, WT_rep 2, 对照重复1.
_REPEATED = re.compile(
    r"(?:(?P<series>.*?)[\s_.-]+)?(?P<word>replicates?|reps?|repeats?)[\s_.#-]*\d+"
    r"|(?P<named>.*?)[\s_.-]*(?P<said>重复|平行)[\s_.#-]*\d+",
    re.IGNORECASE,
)
#: Headers of measured quantities: two of them side by side are no two groups.
_QUANTITY = re.compile(
    r"\b(length|width|height|weight|mass|area|volume|perimeter|girth|size|rooms|income|price|cost"
    r"|sales|gdp|salinity|pressure|density|yield|count|rate|ratio|score|concentration|absorbance"
    r"|intensity|activity|energy|power|flow|discharge|ph|od|osmolarity|growth|level|salary"
    r"|population)\b|长度|宽度|高度|重量|质量|面积|体积|压力|密度|产量|收入|价格|强度|活性|吸光度|工资|人口",
    re.IGNORECASE,
)
#: Headers of what was measured in several ways or on several things: no kinds of cases.
_MEASURED = re.compile(
    r"\b(wt|ko|wild ?type|knock ?outs?|mutants?|ctrl|controls?|vehicle|treated|untreated|drug"
    r"|before|after|pre|post|baseline|raters?|readers?|observers?|judges?|operators?|readings?"
    r"|measurements?|trials?|tests?|wells?|dmso|saline|pbs)\b"
    r"|对照|处理前|处理后|测量|读数",
    re.IGNORECASE,
)
#: Headers of things that are measured in whole numbers, a row for each.
_SOURCE = re.compile(
    r"\b(genes?|proteins?|clones?|items?|strains?|lines?)\b|基因|蛋白|克隆|菌株|细胞系",
    re.IGNORECASE,
)
#: What can become of a case: these words say that cases were counted.
_OUTCOME = re.compile(
    r"\b(outcomes?|results?|improved|unimproved|cured|healed|relapsed?|alive|dead|died|survived"
    r"|infected|uninfected|positive|negative|yes|no|present|absent|success|failure|responders?"
    r"|cases?|events?|healthy|diseased?|cancer)\b"
    r"|结果|结局|疗效|存活|死亡|阳性|阴性|有效|无效|治愈|好转|感染|患病|健康",
    re.IGNORECASE,
)
#: What stands in brackets at the end of a header, and what of it is a unit: "Drug (10 mg/kg)" and
#: "WT (male)" name groups.
_UNIT = re.compile(r"[(\[（]([^()\[\]（）]+)[)\]）]\s*$")
_ONE = (
    r"(?:%|‰|\$|°[CFK]?|[pnuµμmckMG]?(?:M|mol|g|l|L|m|s|V|A|W|J|N|Pa|Hz|bar|eV|OD|U|B)|[cmk]?m[23]"
    r"|[CFK]|h|hrs?|hours?|min|minutes?|sec|seconds?|days?|d|weeks?|months?|years?|yrs?|y|ppm|ppb"
    r"|mmHg|bpm|rpm|kb|bp|kDa|AU|a\.u\.|IU|miles?|mph|mpg|ft|feet|in|inch|inches|lbs?|pounds?|oz"
    r"|dollars?|USD|EUR|小时|分钟|秒|天|周|月|年|毫克|微克|克|毫升|升|厘米|毫米|米|元|摄氏度)"
    r"(?:\^-?\d|-\d|[²³⁻¹])*"
)
_KNOWN = re.compile(rf"{_ONE}(?:\s*[/·*\s]\s*{_ONE})*")
_WORDS = re.compile(r"[_.\s]+|(?<=[a-z])(?=[A-Z])")


#: The number at the end of a name in a row of them: Rep1, Day 7.
_NUMBERED = re.compile(r"[\s_.-]*\d+$")
#: A name that stands above several columns, as the grid shows it from the second on.
_AGAIN = re.compile(r"(.+) \(\d+\)")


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
        # Some headers are a unit and nothing else.
        said = found[1].strip() if found else self.header
        # A single letter is the name of a group.
        return said if _KNOWN.fullmatch(said) and (found or len(said) > 1) else None

    @cached_property
    def numbered(self) -> bool:
        """1, 2, 3 ..., in any order, each as often as the others: the numbers of something."""
        if not self.whole or self.levels < 3:
            return False
        often = Counter(self.numbers)
        first = min(often)
        in_turn = all(first + at in often for at in range(len(often)))
        return first in (0, 1) and in_turn and len(set(often.values())) == 1

    @cached_property
    def spaced(self) -> bool:
        """Rises by the same step or the same factor, as only what was set does."""
        numbers = self.numbers if self.numeric else []
        if len(numbers) <= PLACES or not all(a < b for a, b in itertools.pairwise(numbers)):
            return False
        steps = [b - a for a, b in itertools.pairwise(numbers)]
        # A dilution begins at 0 now and then.
        above = [number for number in numbers if number > 0]
        factors = [b / a for a, b in itertools.pairwise(above)]
        # Any sorted values lie near a factor of 1.
        diluted = numbers[0] >= 0 and len(factors) > 2 and min(factors) >= 1.5
        return _alike(steps) or (diluted and _alike(factors))

    @cached_property
    def tells_apart(self) -> bool:
        """Whole numbers that never come twice and no word calls a quantity: a telephone number."""
        return (
            self.whole
            and len(self.said) > PLACES
            and self.levels == len(self.said)
            and not (self.unit or _says(_X, self.header) or _says(_QUANTITY, self.header))
        )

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
        many = self.levels > GROUPS or self.levels == len(self.said)
        return self.whole and (_says(_ID, self.header) or (many and _says(_SUBJECT, self.header)))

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


def _differ_in_kind(columns: list[Column]) -> bool:
    """Whether columns of numbers hold different quantities: their units differ, or some are an
    age, a time or a dose and the others none. "0 h" and "High dose" are names of groups."""
    if len({column.unit for column in columns} - {None}) > 1:
        return True
    counted = [column.x and not _DEGREE.search(_UNIT.sub("", column.header)) for column in columns]
    return any(counted) and not all(counted)


def unlike_units(names: list[str]) -> list[str]:
    """The names, where they are of quantities that have no axis in common: "Length (cm)" beside
    "Mass (g)", or beside a name without a unit.

    One letter is a unit only behind a quantity of its own: "Mice (F)" and "Weight (F)" beside
    "Weight (M)" are females."""
    plain = [_UNIT.sub("", name).strip() for name in names]
    units = set()
    for name, word in zip(names, plain, strict=True):
        unit = Column(name, []).unit if word != name.strip() else None
        quantity = plain.count(word) == 1 and (_says(_X, word) or _says(_QUANTITY, word))
        units.add(unit if unit and (len(unit) > 1 or quantity) else None)
    return names if len(units) > 1 else []


def _alike(numbers: list[float]) -> bool:
    return max(numbers) <= 1.25 * min(numbers)


#: A number as much of Europe writes it. Which sign is meant is asked before it is read.
_COMMA = re.compile(r"[+-]?\d*,\d+")


def _columns(rows: list[list[str]], count: int | None = ROWS) -> list[Column]:
    header, body = rows[0], rows[1:] if count is None else rows[1 : count + 1]
    return [
        Column(name.strip(), [_plain(row[at].strip()) if at < len(row) else "" for row in body])
        for at, name in enumerate(header)
    ]


def _plain(cell: str) -> str:
    return cell.replace(",", ".") if _COMMA.fullmatch(cell) else cell


def _as_pasted(header: list[str]) -> list[str]:
    """The names without the numbers the grid gives to those that come again."""
    names: list[str] = []
    for label in map(str.strip, header):
        again = _AGAIN.fullmatch(label)
        names.append(again[1] if again and names and names[-1] == again[1] else label)
    return names


def _series(header: list[str]) -> int:
    """How many names stand above the columns; replicates repeat theirs or leave it blank."""
    return len({name for name in header if name})


_LETTERED = re.compile(r"(?<=\S)[\s_-][A-Za-z]$")


def _one_of_them(first: Column, header: list[str]) -> bool:
    """Whether the first column is a replicate as the others are: its name comes again, or stands
    above the next too, as another name does further on (``WT | | KO |``), or all are numbered in
    the same way, as Run 1, Run 2, Run 3, or Plot A, Plot B."""
    if first.header and first.header in header:
        return True
    measured = not (first.x or first.identifies or first.numbered)
    if first.header and measured and not header[0] and any(header):
        return True
    names = [_UNIT.sub("", name).strip() for name in (first.header, *header)]
    stems = {_LETTERED.sub("", _NUMBERED.sub("", name)) for name in names}
    return len(stems) == 1 and stems != {""} and stems != {names[0]}


def _curve(error: ErrorKind | None = None) -> TableProposal:
    return TableProposal("xy", first_chart("curve"), error)


def _above_x(rows: list[list[str]]) -> TableProposal | None:
    """The proposal for a table with rows that have numbers and nothing in the first column: doses
    below the names, as a comment that is a number, or means below the values. Read as groups they
    would be measured values. Such a table is read as it would be without them, which refuses a
    row without X."""
    without = [not row[0].strip() or no_value(row[0]) for row in rows]
    rest = [rows[0], *(row for row, blank in zip(rows[1:], without[1:], strict=True) if not blank)]
    if not any(without[1:]) or len(rest) < 2:
        return None
    # A group that is smaller than the others ends before them; only a name tells X from it.
    if not without[1] and not _columns(rest)[0].x:
        return None
    found = propose_table(rest)
    if found.table_type != "column":
        return found
    first, *others = _columns(rest)
    header = [column.header for column in others]
    # A first group may lack a value itself, but columns of one name would become one with doses.
    joined = first.numeric and _series(header) < len(header) and not _one_of_them(first, header)
    return _curve() if joined else None


def propose_table(rows: list[list[str]]) -> TableProposal:
    """How a grid of values with a header row is read, and its first chart."""
    if rows:
        rows = [_as_pasted(rows[0]), *rows[1:]]
    if len(rows) == 2 and (error := given_error(rows[0])) and (found := _means(rows, error)):
        return found
    if len(rows) < 3 or len(rows[0]) < 1:
        return TableProposal("column", first_chart("groups"))
    if sorted(cell.strip().lower() for cell in rows[0]) == ["event", "group", "time"]:
        return TableProposal("survival")
    if (error := given_error(rows[0])) and (found := _means(rows, error)):
        return found
    if error and any(a == b and given_error(["mean", a]) for a, b in itertools.pairwise(rows[0])):
        # Two columns of errors in a row are of two means: read as given means, that is refused.
        return _curve(error)
    if above := _above_x(rows):
        return above
    if parted := _parted(_columns(rows, None)):
        group, value = parted
        named: dict[str, list[str]] = {}
        for name, cell in zip(group.cells, value.cells, strict=True):
            named.setdefault(name, []).append(cell)
        return _groups([Column(name, cells) for name, cells in named.items()])
    first, *others = _columns(rows)
    values = [column for column in others if column.said]
    if not values or not all(column.numeric for column in values):
        return _groups([first, *others])
    header = [column.header for column in others]
    replicates = _series(header) < len(others)
    unique = first.levels == len(first.cells)
    if first.names and not first.dated:
        if unique and not replicates and _counts(first, values):
            return TableProposal("contingency")
        if len(values) < 2:
            if not unique:
                # Names that come again too seldom to be groups for certain.
                return _groups(values)
            return TableProposal("grouped", first_chart("one value each"))
        cells = first.levels * _series(header)
        single = sum(len(column.said) for column in values) <= cells
        return TableProposal(
            "grouped", first_chart("matrix" if single and first.levels > 6 else "conditions")
        )
    if first.dated:
        return _curve()
    if not first.numeric or len(first.said) < len(first.cells):
        return _groups([first, *others])
    if _one_of_them(first, header):
        return _groups([first, *others])
    if first.whole and not first.x and replicates and unique and first.levels < PLACES:
        # A few treatments by number.
        return TableProposal("grouped", first_chart("conditions"))
    if first.identifies or (first.numbered and not first.header):
        # 1, 2, 3 under the name of a group may be its values.
        return TableProposal("grouped", first_chart("groups"))
    if _is_x(first, values, replicates and unique and first.rising):
        return _curve()
    return _groups([first, *others])


def _repeats(cells: list[str]) -> list[tuple[str, str]] | None:
    """The series and the number of each name where all of them only number repeats: WT rep1 is
    the first of WT, and rep1 alone of no series that it names. None where one says more."""
    found = [_REPEATED.fullmatch(cell) for cell in cells]
    series = [
        (match["series"] or match["named"] or "").rstrip(" ,;，；") for match in found if match
    ]
    if len(series) < len(cells):
        return None
    numbers = [_NUMBERED.search(cell)[0].strip(" _-.#") for cell in cells]  # type: ignore[index]
    # Repeats are counted from one on: CAG repeat 20, 45 and 72 are three lengths.
    if any(int(number) > 2 * len(cells) for number in numbers):
        return None
    return list(zip(series, numbers, strict=True))


def _one_series(names: list[str], told: list[Any]) -> bool:
    """Whether columns that get one name are repeats of one sample: they stand side by side, and
    nothing said of them comes twice, as rep1 does where a second sample begins."""
    blocks = [name for name, _ in itertools.groupby(names)]
    if len(blocks) != len(set(blocks)):
        return False
    return all(told[a] != told[b] for a, b in _of_one_name(names))


def _of_one_name(names: list[str]) -> Iterator[tuple[int, int]]:
    return (
        (a, b)
        for a, b in itertools.combinations(range(len(names)), 2)
        if names[a] and names[a] == names[b]
    )


def _series_of(names: list[str], found: list[tuple[str, str]]) -> list[str]:
    """What the repeats are called together: WT for WT rep1, and rep for rep1."""
    return [
        series or _NUMBERED.sub("", name) for (series, _), name in zip(found, names, strict=True)
    ]


def one_name_each(rows: list[list[str]]) -> list[str] | None:
    """The header with the same name above all repeats of a series, where the names only number
    them: rep1, rep2, rep3, or WT rep1, WT rep2, KO rep1. As they stand, each would be a group.

    Beside a first column that is no repeat itself, and where its rows are few enough to be the
    places or conditions of a chart: of many rows, the repeats are compared with each other.
    """
    if len(rows) < 3 or len(rows[0]) < 3:
        return None
    first, *others = map(str.strip, rows[0])
    if _REPEATED.fullmatch(first) or (_columns(rows)[0].names and len(rows) - 1 > GROUPS):
        return None
    if (found := _repeats(others)) is None:
        return None
    names = _series_of(others, found)
    # One reading each repeats nothing.
    if len(set(names)) == len(names) or not _one_series(names, found):
        return None
    return [rows[0][0], *names]


def _has_values(row: list[str]) -> bool:
    """Whether a row below the names holds measurements, though some may be written otherwise:
    "0,5", or "<LOQ". A share alone, as 10 %, can also be a dose that names a sample."""
    cells = [cell.strip() for cell in row]
    return is_value(cells[0]) or any(
        is_number(cell) or no_value(cell) or states_limit(cell) or _COMMA.fullmatch(cell)
        for cell in cells
    )


def _letters(row: list[str]) -> bool:
    """M and F below the names of columns are as likely the sex as units: one letter each, not all
    the same, and none for the first column."""
    said = {cell for cell in row if cell}
    return not row[0] and len(said) > 1 and all(len(cell) == 1 and cell.isupper() for cell in said)


def _without_numbers(row: list[str], found: list[tuple[str, str]] | None) -> list[str]:
    """What labels say besides the numbers of repeats."""
    series = iter(found or ())
    return [next(series)[0] if cell else "" for cell in row] if found else row


def _split(names: list[str], units: list[str], said: list[bool]) -> list[tuple[str, str]]:
    """Each name without its unit, and the unit in brackets. A long name stands once above the
    columns it belongs to; one without a name that a row of labels says something of is one of
    them. One of which nothing is said stays blank and repeats the column before it."""
    found: list[tuple[str, str]] = []
    for at, (name, unit) in enumerate(zip(names, units, strict=True)):
        own = f" ({unit})" if unit else ""
        if name and (inside := _UNIT.search(name)):
            found.append((name[: inside.start()].rstrip(), f" {inside[0].strip()}"))
        elif name:
            # The unit of a long name can stand once above its columns as well.
            same = at > 1 and found[-1][0] == name
            found.append((name, own or (found[-1][1] if same else "")))
        elif said[at] and at and found[-1][0] and (at > 1 or (said[0] and found[0][1] == own)):
            # The first column is one of them only where the labels speak of it as well.
            found.append((found[-1][0], own or found[-1][1]))
        else:
            found.append(("", own))
    return found


def _means_of(names: list[str]) -> list[int] | None:
    """The columns that a row of labels names: all but the errors, which are found by their own
    names beside the mean they belong to. None where errors stand in another order.

    N beside C is nitrogen and counts are measured too: only where each mean has the same words
    beside it, and one of them says which error, are they no samples of their own.
    """
    means: list[int] = [0]
    beside: list[list[str]] = [[]]
    for index, name in enumerate(names[1:], 1):
        if word := beside_mean(group_of(names[means[-1]], "mean"), name):
            beside[-1].append(word.casefold())
        else:
            means.append(index)
            beside.append([])
    if not given_error(names):
        return list(range(len(names)))
    # The first column is X, or a mean as the others are.
    told = beside if beside[0] else beside[1:]
    alike = all(words == told[0] for words in told)
    return means if alike and len(set(told[0])) == len(told[0]) else None


def _differ(row: list[str], a: int, b: int, names: list[str]) -> bool:
    """Whether a row of labels tells two columns apart, or names others of the same long name and
    says nothing of these two."""
    if row[a] != row[b]:
        return True
    return not row[a] and any(
        cell for cell, name in zip(row, names, strict=True) if name == names[a]
    )


class LabelNames(NamedTuple):
    #: One for each column; None where the labels leave open which columns are repeats of one
    #: sample: a mean over two samples would look like any other.
    names: list[str] | None
    #: What all columns beside X hold, where one long name and one unit stand above them. It is the
    #: title of their axis, so the names say only what tells the columns apart.
    measure: str | None = None


def _only_number(name: str) -> bool:
    return is_number(name) or bool(_COMMA.fullmatch(name))


def _measure(heads: list[tuple[str, str]], means: list[int]) -> str | None:
    found = {heads[at] for at in means}
    if len({unit for _, unit in found}) != 1:
        return None
    (name, unit), *others = found
    # "rep1" and "Mean" are no quantities: of these the unit says all.
    counted = all(_REPEATED.fullmatch(name) for name, _ in found)
    if others and not counted:
        return None
    if counted or group_of(f"x {name}", "mean") == "x":
        name = ""
    return (name + unit).strip() if name else unit.strip(" ()") or None


def _told_apart(heads: list[tuple[str, str]], rows: list[list[str]]) -> LabelNames:
    """One name for each column, by its long name and what the rows of labels say of it. Origin
    has one long name above all samples and tells them apart in the comments, which then are the
    names. Where there are several long names each keeps its own, or two groups would become one.
    """
    names = [plain + unit for plain, unit in heads]
    if (means := _means_of([plain for plain, _ in heads])) is None:
        return LabelNames(None)
    if len(means) > 1 and heads[0][0] != heads[means[1]][0]:
        # The X of the others.
        del means[0]
    measure = _measure(heads, means)
    units = [heads[at][1] for at in means]
    said = [[row[at] for at in means] for row in ([plain for plain, _ in heads], *rows)]
    numbers = [_repeats([cell for cell in row if cell]) for row in said]

    def told(rows: list[list[str]], on_axis: bool) -> list[str]:
        several = len(set(rows[0]) - {""}) > 1
        result = []
        for column, name in enumerate(rows[0]):
            same = [index for index, other in enumerate(rows[0]) if other == name]
            words = [row[column] for row in rows[1:] if len({row[at] for at in same}) > 1]
            words, unit = list(filter(None, words)), units[column]
            if words and on_axis:
                unit = ""
            elif any(map(_only_number, words)):
                # A dose of 5: the unit is that of what was measured.
                words.insert(0, name + unit if name else unit.strip(" ()"))
                unit = ""
            elif name and (several or not words):
                words.insert(0, name)
            word = ", ".join(filter(None, words))
            # A unit alone is the name of a column that has no other.
            result.append(word + unit if word else unit.strip(" ()"))
        return result

    shared = [_without_numbers(row, found) for row, found in zip(said, numbers, strict=True)]
    if (found := numbers[0]) and all(said[0]):
        shared[0] = _series_of(said[0], found)
    on_axis = measure is not None
    result = told(shared, on_axis)
    if any(numbers):
        columns = list(zip(*said, strict=True))
        if not _one_series(result, columns):
            result = told(said, on_axis)
            if any(columns[a] == columns[b] for a, b in _of_one_name(result)):
                return LabelNames(None, measure)
            shared = said
    if any(_differ(row, a, b, said[0]) for a, b in _of_one_name(result) for row in shared):
        return LabelNames(None, measure)
    if all(map(_only_number, result)) and (0 in means or _only_number(names[0])):
        # A row of nothing but numbers would be taken for values.
        result = told(shared, False)
    elif on_axis:
        # An error is in the unit of its mean, and is found by a name like that of the mean.
        names[means[0] :] = [
            plain if plain and unit == units[0] else plain + unit
            for plain, unit in heads[means[0] :]
        ]
    for at, name in zip(means, result, strict=True):
        names[at] = name
    return LabelNames(names, measure)


def labels_below(rows: list[list[str]]) -> tuple[list[str], int] | None:
    """The header with the units that stand in a row of their own below it, and how many rows of
    labels there are: Origin copies long names, units and comments below each other.

    Only above columns of nothing but numbers, and only where one of the rows says units: a word
    above numbers may as well be a value that is missing.
    """
    filled = [any(cell.strip() for cell in column) for column in zip(*rows, strict=True)]
    texts = itertools.takewhile(
        lambda row: any(map(str.strip, row)) and not _has_values(row), rows[1:]
    )
    labels = [list(map(str.strip, row)) for row in itertools.islice(texts, LABEL_ROWS + 1)]
    body = rows[1 + len(labels) :]
    if not 1 <= len(labels) <= LABEL_ROWS or len(body) < 3 or sum(filled) < 2:
        return None
    columns = _columns([rows[0], *body])
    measured = (
        any(map(is_number, column.said)) and all(map(is_value, column.said))
        for column, some in zip(columns, filled, strict=True)
        if some
    )
    if not all(measured):
        return None
    known = [row for row in labels if all(_KNOWN.fullmatch(cell) for cell in row if cell)]
    units = next((row for row in known if not _letters(row)), None)
    # Of two rows of units neither is a comment.
    if units is None or any(row[0] and row != units for row in known):
        return None
    names = named_by(rows[0], [units], [row for row in labels if row is not units]).names
    return (names, len(labels)) if names else None


def known_units(row: list[str]) -> bool:
    return any(row) and all(_KNOWN.fullmatch(cell) for cell in row if cell) and not _letters(row)


def says_quantity(cell: str) -> bool:
    """Whether a cell names a quantity that is set, such as a dose or a time."""
    return _says(_X, cell)


def named_by(header: list[str], units: list[list[str]], comments: list[list[str]]) -> LabelNames:
    """The names of the columns with the labels below them, and what all of them hold. Units of a
    second row are read as a comment."""
    comments = [*units[1:], *comments]
    unit = units[0] if units else [""] * len(header)
    # The words for a mean and its error end a name: "WT, Mean" beside "WT, SD".
    others = sorted(
        comments,
        key=lambda row: any(group_of(f"x {cell}", "mean") == "x" for cell in row if cell),
    )
    said = [any(cells) for cells in zip(unit, *others, strict=True)]
    return _told_apart(_split([cell.strip() for cell in header], unit, said), others)


def _parted(columns: list[Column]) -> tuple[Column, Column] | None:
    """The group and the value of a table that holds nothing but these two in each row."""
    columns = [column for column in columns if column.header or any(column.cells)]
    names = [column for column in columns if column.names and not column.dated]
    values = [column for column in columns if column.numeric]
    if len(columns) != 2 or len(names) != 1 or len(values) != 1:
        return None
    group, value = names[0], values[0]
    again = 1 < group.levels <= GROUPS and 2 * group.levels <= len(group.said)
    return (group, value) if again else None


def names_and_values(rows: list[list[str]]) -> dict[str, str] | None:
    """The two columns of a table that loses nothing when it is parted into its groups, by the
    names they are read with: two columns can share one."""
    if len(rows) < 3:
        return None
    columns = _columns(rows, None)
    if (found := _parted(columns)) is None:
        return None
    try:
        names = canonical("column", rows[0])[0]
    except PreparationError:
        return None
    group, value = (names[columns.index(column)] for column in found)
    return {"group": group, "value": value}


def are_records(rows: list[list[str]]) -> bool:
    """Whether a table holds one reading in each row, as R keeps them.

    One column has the names of the groups; among groups beside each other it would be none.
    Columns of different quantities are no groups either: an age and a concentration have no axis
    in common, so one of them is drawn and the others can be chosen.
    Of numbers alone, a time or a dose stands further on than in the first column, and another
    column crosses it, each pair of the two once. These are the subjects and their times; read as
    groups they would be measurements."""
    if len({name.strip() for name in rows[0]} - {""}) < max(3, len(rows[0])):
        return False
    roles = propose_roles(rows) if len(rows) > 2 else None
    if roles and any(c.header == roles.group and c.names for c in _columns(rows)):
        # Of several columns of numbers beside one of names, each can be a group of its own, with
        # a word about each row. No header tells for certain, so the person says what they are.
        measured = [
            c
            for c in _columns(rows)
            if c.numeric
            and not c.identifies
            and (
                _DEGREE.search(_UNIT.sub("", c.header))
                or not (c.header == roles.x or (c.x and c.codes))
            )
        ]
        return len(measured) == 1 or _differ_in_kind(measured)
    if len(rows) < 13:
        return False
    first, *others = _columns(rows)
    xs = [column for column in others if column.x]
    if len(xs) != 1 or first.x or not all(column.numeric for column in (first, *others)):
        return False
    times, count = xs[0], len(first.cells)
    return (
        "" not in times.cells
        and times.levels >= 3
        and any(
            subject.whole
            and "" not in subject.cells
            and subject.levels >= 3
            # Some subjects can lack some of the times; scores of a few steps cross by chance.
            and 2 * times.levels * subject.levels <= 3 * count
            and len(set(zip(times.cells, subject.cells, strict=True))) == count
            for subject in (first, *others)
            if subject is not times
        )
    )


def _means(rows: list[list[str]], error: ErrorKind) -> TableProposal | None:
    """The proposal for means beside their errors: how they are read follows from the means."""
    columns = _columns(rows)
    names: list[Column] = []
    #: How many columns stand beside each.
    beside: list[int] = []
    for column in columns:
        if not names or beside_mean(group_of(names[-1].header, error), column.header) is None:
            names.append(column)
            beside.append(0)
        elif column.said and not column.numeric:
            return None
        else:
            beside[-1] += 1
    first, *means = names
    if not all(beside[1:]):
        # A series without an error: what looks like one beside another may be a series too.
        return None
    if not means or columns[1] is not means[0]:
        # The first column is a mean itself: one row, a group for each name.
        return TableProposal("column", first_chart("means"), error) if len(rows) == 2 else None
    if not all(column.numeric for column in means):
        return None
    if first.names and not first.dated:
        return TableProposal("grouped", first_chart("one value each"), error)
    # Of doses that nobody named, the means tell as much as single values would.
    return _curve(error) if first.numeric or first.dated else None


def _counts(first: Column, values: list[Column]) -> bool:
    """Whether cases were counted: whole numbers alone may be cells or beats as well."""
    names = [_NUMBERED.sub("", column.header) for column in values]
    if (
        len(values) < 2
        or len(first.cells) > OUTCOMES
        or not all(c.whole and min(c.numbers) >= 0 and len(c.said) == len(c.cells) for c in values)
        or any(_says(pattern, first.header) for pattern in (_X, _REPEAT, _ID, _SUBJECT))
        or any(_says(pattern, name) for pattern in (_X, _REPEAT) for name in names)
    ):
        return False
    if any(_says(_OUTCOME, name) for name in (first.header, *names, *first.said)):
        return True
    if _says(_SOURCE, first.header) or any(_says(_MEASURED, name) for name in names):
        return False
    rows = zip(*(column.numbers for column in values), strict=True)
    # Readings of the same thing lie close together in every row.
    return any(max(row) > 1.5 * min(row) for row in rows)


def _is_x(first: Column, values: list[Column], replicates: bool) -> bool:
    """Whether the first column is where the others were read, and not a group beside them."""
    named = _words(_X, first)
    if named and any(_words(_X, column) == named for column in values):
        # A low and a high dose, day 0 and day 7: groups.
        return False
    if replicates or first.x:
        return True
    if first.unit and {column.unit for column in values} != {first.unit}:
        return True
    if any(len(column.said) < len(column.cells) for column in values):
        # Groups differ in size.
        return False
    # A strong effect, or values that somebody sorted, make no group an axis.
    if first.spaced:
        return True
    if len(values) > 1:
        return False
    other = values[0]
    return _words(_QUANTITY, first) != _words(_QUANTITY, other)


def _words(pattern: re.Pattern[str], column: Column) -> set[str]:
    words = " ".join(_WORDS.split(_UNIT.sub("", column.header)))
    return {found[0].casefold() for found in pattern.finditer(words)}


def _follows(column: Column, subject: Column) -> bool:
    """Whether one says no more than which subject the row is of."""
    told: dict[str, str] = {}
    return all(
        told.setdefault(name, cell) == cell
        for name, cell in zip(subject.cells, column.cells, strict=True)
    )


def _groups(columns: list[Column]) -> TableProposal:
    crowded = max((len(column.said) for column in columns), default=0) > CROWDED
    return TableProposal("column", first_chart("crowded" if crowded else "groups"))


def propose_roles(rows: list[list[str]]) -> Roles | None:
    """Which columns of a file hold the value, its group and its X; None where nothing says so."""
    columns = _columns(rows)
    use = [column for column in columns if column.said and not column.identifies]
    # A letter among numbers is told where it stands; the column is still one of numbers.
    numeric = [c for c in use if c.numeric]
    apart = [
        c
        for c in numeric
        if (c.numbered and c.levels > GROUPS)
        or (c.tells_apart and (c is columns[0] or c.numbered or min(c.numbers) > 9999))
    ]
    if any(not (c in apart or (c.codes and c.whole) or c.x) for c in numeric):
        # Beside a measurement, numbers that only tell records apart are none: 1, 2, 3 ..., what
        # never comes twice in the first column, and long ones anywhere.
        numeric = [c for c in numeric if c not in apart]
    named = [c for c in use if c.names and not c.dated and 2 <= c.levels <= GROUPS]
    codes = [c for c in numeric if c.codes]
    xs = [c for c in use if c.x and c.levels >= PLACES]
    xs.sort(key=lambda column: not _says(_TIME, column.header))
    # What is the same in all rows of a subject describes it, and was not read in each row.
    subjects = [c for c in columns if c.identifies and c.levels < len(c.said)]
    fixed = [c for c in numeric if any(_follows(c, subject) for subject in subjects)]
    xs = [c for c in xs if c not in fixed]
    free = [c for c in numeric if c not in fixed and c not in xs[:1]]
    # Where all of them were set or scored, the one with the most steps says most. Two steps are
    # an answer, yes or no, and no measurement.
    measured = [c for c in free if c not in codes and not c.x] or sorted(
        (c for c in free if c.levels > 2), key=lambda column: -column.levels
    )
    if not measured and len(numeric) == 1 and numeric[0] in xs and numeric[0] not in codes:
        # With nothing read at it, a concentration or a temperature is what was measured.
        measured, xs = numeric, []
    if not measured:
        return Roles(numeric[0].header, first_chart("values")) if len(numeric) == 1 else None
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
    rows = raw["rows"]

    def propose(chosen: list[dict[str, Any]]) -> Roles | None:
        return propose_roles([names, *([row["cells"][name] for name in names] for row in chosen)])

    found = propose(rows[:ROWS])
    if found and found.group is None and len(rows) > ROWS:
        # A file in the order of its groups begins with many rows of the first. Rows that stand
        # together are kept together, for groups that take turns.
        starts = [(len(rows) - ROWS // SPOTS) * at // (SPOTS - 1) for at in range(SPOTS)]
        spread = propose([row for start in starts for row in rows[start : start + ROWS // SPOTS]])
        if spread and spread.group and {spread.value, spread.x} <= {found.value, found.x, None}:
            found = spread
    return found and {role: name for role, name in found._asdict().items() if name is not None}
