"""What a newer version of a table changed, and where each cell of the older one is now.

A row is found again by a column that identifies it, else by what it holds. Where that does not say
which row is which, the rows are named as unclear: nothing here takes the likelier of two.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .dates import date_text, read_date

#: Changed cells, rows and choices that are listed; the others are counted.
LISTED = 50
#: The share of its cells a row or column must have kept to be taken for the same one.
KEPT = 0.5
#: Pairs of rows compared one by one between two known rows. Beyond it they are unclear.
MOST_PAIRS = 40_000
#: Text that reads as a number but is a name: "007" is not "7".
CODE = re.compile(r"[+-]?0\d")

Row = tuple[Any, ...]


@dataclass
class Table:
    """The cells of a table; rows and columns are named by their place."""

    #: What each column is called, no name twice.
    names: list[str]
    rows: list[list[str]]
    #: The number of each row where the user sees it.
    lines: list[int]
    #: Columns that may tell the rows apart, alone or together, the surest first.
    keys: list[tuple[str, ...]] = field(default_factory=list)
    #: Columns of measurements, which never do.
    measured: set[str] = field(default_factory=set)
    #: Replicate columns side by side. Only the first has a name of its own, the others are counted.
    blocks: list[list[str]] = field(default_factory=list)
    #: The first column names the rows, whatever it is called.
    row_names: bool = False


@dataclass
class Changes:
    #: The place of each row and column of the old table in the new one, where that is certain.
    rows: dict[int, int] = field(default_factory=dict)
    columns: dict[int, int] = field(default_factory=dict)
    renamed: list[tuple[str, str]] = field(default_factory=list)
    columns_added: list[str] = field(default_factory=list)
    columns_removed: list[str] = field(default_factory=list)
    columns_moved: bool = False
    #: The columns the rows were found by; None when by what they hold.
    by: list[str] | None = None
    #: Cells of the new table that hold another value than before.
    cells: list[tuple[int, int]] = field(default_factory=list)
    added: list[int] = field(default_factory=list)
    inserted: list[int] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)
    #: The same rows in another order, and the column they are sorted by, if by one.
    reordered: bool = False
    sorted_by: str | None = None
    descending: bool = False
    #: Rows of either table of which it is not certain what they are in the other.
    unclear_before: list[int] = field(default_factory=list)
    unclear_after: list[int] = field(default_factory=list)
    #: Rows that held the same as others, of which fewer are left, and those that are left.
    twins: dict[int, list[int]] = field(default_factory=dict)

    @property
    def unclear(self) -> bool:
        return bool(self.unclear_before or self.unclear_after)

    @property
    def nothing(self) -> bool:
        return not (
            self.renamed
            or self.columns_added
            or self.columns_removed
            or self.columns_moved
            or self.cells
            or self.added
            or self.inserted
            or self.removed
            or self.reordered
            or self.unclear
        )


def plain(cell: str) -> str | float:
    """The cell as it is compared: 5.10 typed here is the 5.1 that Excel keeps,
    and 2026/4/4 the 2026-04-04 that a table is read as."""
    text = cell.strip()
    if text and "_" not in text and not CODE.match(text):
        try:
            number = float(text)
        except ValueError:
            day = read_date(text)
            return text if day is None else date_text(day)
        if math.isfinite(number):
            return number
    return text


def filled(rows: list[Row]) -> list[int]:
    return [at for at, row in enumerate(rows) if any(cell != "" for cell in row)]


def shares(old: Row, new: Row) -> float:
    """The share of the cells filled in either row that are the same in both."""
    used = [(a, b) for a, b in zip(old, new, strict=True) if a != "" or b != ""]
    return sum(a == b for a, b in used) / len(used) if used else 0.0


def best_pairs(scores: dict[tuple[int, int], float]) -> dict[int, int]:
    """Pairs of which each is the other's only best."""
    best: dict[tuple[int, int], tuple[float, int]] = {}
    for (old, new), score in scores.items():
        for side in ((0, old), (1, new)):
            top, count = best.get(side, (0.0, 0))
            if score > top:
                best[side] = (score, 1)
            elif score == top:
                best[side] = (top, count + 1)
    return {
        old: new
        for (old, new), score in scores.items()
        if best[0, old] == (score, 1) and best[1, new] == (score, 1)
    }


def match_columns(before: Table, after: Table) -> dict[int, int]:
    """By name; a column whose name is gone is the new one that holds most of its values.

    A replicate put between two others changes the names of those behind it, so the columns of a
    block that grew or shrank are found by their values first. One of as many columns as before
    keeps them in their places: alike values say nothing where no column came or went.
    """
    found = {0: 0} if before.row_names and after.row_names else {}
    old_places = {name: at for at, name in enumerate(before.names)}
    places = {name: at for at, name in enumerate(after.names)}
    new_blocks = {names[0]: names for names in after.blocks}
    counted = set()
    for names in before.blocks:
        others = new_blocks.get(names[0], [])
        if len(names) > 1 or len(others) > 1:
            counted |= {*names, *others}
            if len(names) == len(others):
                continue
            left, new = [old_places[name] for name in names], [places[name] for name in others]
            found |= same_values(before, after, left, new)
    for by_count in (False, True):
        taken = set(found.values())
        found |= {
            at: places[name]
            for name, at in old_places.items()
            if (name in counted) == by_count
            and at not in found
            and name in places
            and places[name] not in taken
        }
    taken = set(found.values())
    left = [at for at in range(len(before.names)) if at not in found]
    new = [at for at in range(len(after.names)) if at not in taken]
    return found | same_values(before, after, left, new)


def same_values(before: Table, after: Table, left: list[int], new: list[int]) -> dict[int, int]:
    """Pairs of columns that hold mostly the same values."""
    if not left or not new:
        return {}

    def values(table: Table, column: int) -> Counter[str | float]:
        cells = (plain(row[column]) for row in table.rows)
        return Counter(cell for cell in cells if cell != "")

    old_values = {at: values(before, at) for at in left}
    new_values = {at: values(after, at) for at in new}
    scores: dict[tuple[int, int], float] = {}
    for old in left:
        for at in new:
            most = max(old_values[old].total(), new_values[at].total())
            same = (old_values[old] & new_values[at]).total()
            # Two empty columns are the same one only where it stood.
            score = same / most if most else float(old == at)
            if score >= KEPT:
                # Of columns that hold the same, the one in its place.
                scores[old, at] = score + (1e-6 if old == at else 0)
    return best_pairs(scores)


def find_key(before: Table, after: Table, columns: dict[int, int]) -> list[int] | None:
    """The columns, by their old places, that tell the rows of both tables apart."""
    place = {name: at for at, name in enumerate(before.names)}
    declared = [[place[name] for name in key] for key in before.keys if set(key) <= place.keys()]
    # A column of names does it too. Numbers can differ from row to row by chance.
    named = [
        [at]
        for at, name in enumerate(before.names)
        if name not in before.measured
        and [at] not in declared
        and any(isinstance(plain(row[at]), str) and row[at].strip() for row in before.rows)
        and not any(isinstance(plain(row[at]), float) for row in before.rows)
    ]
    for key in declared + named:
        if not all(at in columns for at in key):
            continue
        sides = [
            [tuple(plain(row[at]) for at in places) for row in rows if any(c.strip() for c in row)]
            for rows, places in (
                (before.rows, key),
                (after.rows, [columns[at] for at in key]),
            )
        ]
        if any(len(set(side)) != len(side) or any("" in value for value in side) for side in sides):
            continue
        # Names that were all replaced say nothing of which row is which.
        if len(set(sides[0]) & set(sides[1])) >= KEPT * min(map(len, sides)) > 0:
            return key
    return None


def increasing(values: Sequence[int]) -> int:
    """How many of the values, at most, stand in rising order."""
    tails: list[int] = []
    for value in values:
        at = bisect_left(tails, value)
        tails[at : at + 1] = [value]
    return len(tails)


class RowMatch:
    """Finds the rows of one list in another by what they hold."""

    def __init__(self, old: list[Row], new: list[Row]) -> None:
        self.old, self.new = old, new
        self.pairs: dict[int, int] = {}
        self.unclear_old: set[int] = set()
        self.unclear_new: set[int] = set()
        old_rows, new_rows = filled(old), filled(new)
        places: dict[Row, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for side, rows in enumerate((old_rows, new_rows)):
            for at in rows:
                places[(old, new)[side][at]][side].append(at)
        for before, after in places.values():
            if len(before) == len(after) == 1:
                self.pairs[before[0]] = after[0]
        # The rows are in their order only if equal rows, that are all still there, are too: a
        # sorted column with ties can leave its few unique rows in rising order.
        kept = dict(self.pairs)
        for before, after in places.values():
            if len(before) == len(after) > 1:
                kept |= dict(zip(before, after, strict=True))
        order = [kept[at] for at in sorted(kept)]
        self.ordered = order == sorted(order)
        if self.ordered:
            self._between(old_rows, new_rows)
        else:
            # Rows that hold the same can stand for each other.
            for before, after in places.values():
                self.pairs |= dict(zip(before, after, strict=False))
            taken = set(self.pairs.values())
            self._alike(
                [at for at in old_rows if at not in self.pairs],
                [at for at in new_rows if at not in taken],
            )
        #: Rows that held the same as others of which some are gone: which ones, nobody can tell.
        self.twins = {
            at: after
            for before, after in places.values()
            if len(before) > len(after) > 0 and any(at not in self.pairs for at in before)
            for at in before
        }

    def _between(self, old_rows: list[int], new_rows: list[int]) -> None:
        """The rows between two that are known stand in for each other, in their order."""
        known = [*sorted(self.pairs.items()), (len(self.old), len(self.new))]
        old_at = new_at = 0
        for old_end, new_end in known:
            gap_old, gap_new = [], []
            while old_at < len(old_rows) and old_rows[old_at] < old_end:
                gap_old.append(old_rows[old_at])
                old_at += 1
            while new_at < len(new_rows) and new_rows[new_at] < new_end:
                gap_new.append(new_rows[new_at])
                new_at += 1
            old_at += 1
            new_at += 1
            self._gap(gap_old, gap_new, anchored=len(known) > 1)

    def _gap(self, before: list[int], after: list[int], *, anchored: bool) -> None:
        start = 0
        shortest = min(len(before), len(after))
        while start < shortest and self.old[before[start]] == self.new[after[start]]:
            self.pairs[before[start]] = after[start]
            start += 1
        end = 0
        while end < shortest - start and self.old[before[-1 - end]] == self.new[after[-1 - end]]:
            self.pairs[before[-1 - end]] = after[-1 - end]
            end += 1
        anchored = anchored or start + end > 0
        before = before[start : len(before) - end]
        after = after[start : len(after) - end]
        if len(before) == len(after) and before and self._in_place(before, after, anchored):
            self.pairs |= dict(zip(before, after, strict=True))
        else:
            self._alike(before, after)

    def _in_place(self, before: list[int], after: list[int], anchored: bool) -> bool:
        """Whether as many rows in the same place are the same rows, their cells changed."""
        own = [shares(self.old[a], self.new[b]) for a, b in zip(before, after, strict=True)]
        # Without a row that is known, or beside many others, the place alone does not say it.
        if not all(own) and (not anchored or len(before) * len(after) > MOST_PAIRS):
            return False
        if len(before) * len(after) > MOST_PAIRS:
            return True
        return not any(
            shares(self.old[a], self.new[b]) > max(own[i], own[j])
            for i, a in enumerate(before)
            for j, b in enumerate(after)
            if i != j
        )

    def _alike(self, before: list[int], after: list[int]) -> None:
        """Pairs the rows that kept most of their cells; the rest came, went, or is unclear."""
        if before and after and len(before) * len(after) <= MOST_PAIRS:
            scores = {
                (a, b): score
                for a in before
                for b in after
                # In another order no place speaks for a pair, so half is not enough.
                if (score := shares(self.old[a], self.new[b])) > KEPT
                or (self.ordered and score == KEPT)
            }
            found = best_pairs(scores)
            self.pairs |= found
            before = [at for at in before if at not in found]
            after = [at for at in after if at not in set(found.values())]
        if before and after:
            self.unclear_old |= set(before)
            self.unclear_new |= set(after)


def sorted_column(
    before: Table, after: Table, columns: dict[int, int], rows: dict[int, int]
) -> tuple[str | None, bool]:
    """The column the known rows stand in the order of now, when they did not before.

    Of several, the one with the fewest equal values says the most about the order.
    """

    def order(values: list[str | float]) -> str | None:
        ranked = [(isinstance(v, str), v.casefold() if isinstance(v, str) else v) for v in values]
        # Excel puts empty cells last, whatever the direction.
        ranked = [value for value in ranked if value != (True, "")]
        if len(set(ranked)) < 2:
            return None
        ways = {"up": sorted(ranked, key=_rank), "down": sorted(ranked, key=_rank, reverse=True)}
        return next((way for way, wanted in ways.items() if wanted == ranked), None)

    found = []
    for old, new in sorted(columns.items(), key=lambda pair: pair[1]):
        values = [plain(after.rows[at][new]) for at in sorted(rows.values())]
        way = order(values)
        if way and way != order([plain(before.rows[at][old]) for at in sorted(rows)]):
            found.append((-len(set(values)), new, way))
    if not found:
        return None, False
    _, column, way = min(found)
    return after.names[column], way == "down"


def _rank(value: tuple[bool, Any]) -> tuple[bool, float, str]:
    text, content = value
    return text, 0.0 if text else content, content if text else ""


def compare_tables(before: Table, after: Table) -> Changes:
    """What leads from one table to the other."""
    columns = match_columns(before, after)
    key = find_key(before, after, columns)
    shared = sorted(columns)
    old = [tuple(plain(row[at]) for at in shared) for row in before.rows]
    new = [tuple(plain(row[columns[at]]) for at in shared) for row in after.rows]
    found = Changes(columns=columns)
    if key is None:
        match = RowMatch(old, new)
        found.rows, found.twins = match.pairs, match.twins
        found.unclear_before = sorted(match.unclear_old)
        found.unclear_after = sorted(match.unclear_new)
    else:
        found.by = [after.names[columns[at]] for at in key]
        at_key = [shared.index(at) for at in key]
        places = {tuple(new[at][i] for i in at_key): at for at in filled(new)}
        for at in filled(old):
            place = places.get(tuple(old[at][i] for i in at_key))
            if place is not None:
                found.rows[at] = place
    _describe(found, before, after, old, new, shared)
    return found


def _describe(
    found: Changes, before: Table, after: Table, old: list[Row], new: list[Row], shared: list[int]
) -> None:
    columns = found.columns
    found.renamed = [
        (before.names[at], after.names[columns[at]])
        for at in shared
        if before.names[at] != after.names[columns[at]]
    ]
    found.columns_removed = [name for at, name in enumerate(before.names) if at not in columns]
    kept = set(columns.values())
    found.columns_added = [name for at, name in enumerate(after.names) if at not in kept]
    order = [columns[at] for at in shared]
    found.columns_moved = order != sorted(order)

    taken = {place: at for at, place in found.rows.items()}
    for place in sorted(taken):
        found.cells += [
            (place, columns[column])
            for i, column in enumerate(shared)
            if old[taken[place]][i] != new[place][i]
        ]
    old_rows = filled([tuple(cell.strip() for cell in row) for row in before.rows])
    new_rows = filled([tuple(cell.strip() for cell in row) for row in after.rows])
    unclear = set(found.unclear_before), set(found.unclear_after)
    found.removed = [at for at in old_rows if at not in found.rows and at not in unclear[0]]
    came = [at for at in new_rows if at not in taken and at not in unclear[1]]
    places = [found.rows[at] for at in sorted(found.rows)]
    found.reordered = increasing(places) != len(places)
    last = max(places, default=-1)
    # In another order a new row has no place of its own to be put into.
    found.added = [at for at in came if at > last or found.reordered]
    found.inserted = [at for at in came if at < last and not found.reordered]
    if found.reordered:
        found.sorted_by, found.descending = sorted_column(before, after, columns, found.rows)


@dataclass
class Placed:
    """What became of marked cells of the old table."""

    #: Old cell to new cell that holds the same value.
    found: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    #: Cells whose row, column or value is no longer there.
    gone: list[tuple[int, int]] = field(default_factory=list)
    #: Cells that may be any of several, or none, of the new table.
    unclear: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)


def place_cells(
    before: Table, after: Table, changes: Changes, marked: Iterable[tuple[int, int]]
) -> Placed:
    """Where marked cells are now; one that is not certain comes with the cells it may be."""
    placed = Placed()
    marked = set(marked)
    new_columns = [at for at, name in enumerate(after.names) if name in changes.columns_added]
    old_block = {name: names[0] for names in before.blocks for name in names}
    new_block = {name: names[0] for names in after.blocks for name in names}

    def same_block(column: int, other: int) -> bool:
        """Whether an old column and a new one are replicates of the same group."""
        block = old_block.get(before.names[column])
        return block is not None and block == new_block.get(after.names[other])

    twins: dict[int, list[int]] = defaultdict(list)
    for at, rows in changes.twins.items():
        twins[id(rows)].append(at)
    # Where each value stands among the cells that changed or came, by column.
    came = [*changes.added, *changes.inserted]
    stands: dict[tuple[int, str | float], set[int]] = defaultdict(set)
    for at, place in changes.cells:
        stands[place, plain(after.rows[at][place])].add(at)
    for place in new_columns:
        for at in changes.rows.values():
            stands[place, plain(after.rows[at][place])].add(at)
    for at in [*came, *changes.unclear_after]:
        for place, text in enumerate(after.rows[at]):
            stands[place, plain(text)].add(at)
    for cell in sorted(marked):
        row, column = cell
        value = plain(before.rows[row][column])
        columns = [changes.columns[column]] if column in changes.columns else new_columns
        left = changes.twins.get(row)
        if left is not None and not all((at, column) in marked for at in twins[id(left)]):
            choices = [(at, to) for to in columns for at in left]
            placed.unclear[cell] = choices[:LISTED]
            continue
        if row in changes.rows and column in changes.columns:
            to = changes.rows[row], columns[0]
            now = plain(after.rows[to[0]][to[1]])
            # The value stands in another cell that was changed as well: cells were moved in the
            # column, and the mark may belong to the value or to the place.
            moved = []
            if now != value:
                moved = [(at, to[1]) for at in stands[to[1], value] if at != to[0]]
                # Or in another column of its row, a replicate or a new one.
                moved += [
                    (to[0], other)
                    for other in range(len(after.names))
                    if other != to[1]
                    and to[0] in stands[other, value]
                    and (other in new_columns or same_block(column, other))
                ]
            if moved:
                rest = [to] if now != "" else []
                placed.unclear[cell] = [*sorted(moved), *rest][:LISTED]
            elif now == "":
                placed.gone.append(cell)
            elif now != value:
                # Its value is gone and another stands in its cell: typed over, or moved in from
                # a neighbour. Whether the reason still holds for it only the user knows.
                placed.unclear[cell] = [to]
            else:
                placed.found[cell] = to
            continue
        rows = (
            [changes.rows[row]]
            if row in changes.rows
            else changes.unclear_after
            if row in changes.unclear_before
            else []
        )
        offered = {(at, to) for to in columns for at in rows if after.rows[at][to].strip()}
        if row not in changes.rows and value != "":
            # Its row is gone or unclear, and its value may stand in a cell that changed or came:
            # that row under another name, or the value moved. One that stayed is another value.
            offered |= {(at, to) for to in columns for at in stands[to, value]}
        choices = sorted(offered)
        # The likelier first; none is taken.
        choices.sort(key=lambda at: plain(after.rows[at[0]][at[1]]) != value)
        if choices:
            placed.unclear[cell] = choices[:LISTED]
        else:
            placed.gone.append(cell)
    return placed
