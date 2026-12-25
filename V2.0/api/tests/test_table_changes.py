"""What a newer table changed: each kind of change by its name, and no guess where it is unclear."""

from __future__ import annotations

import pytest

from labviz_api.table_changes import Changes, Placed, Table, compare_tables, place_cells

NAMES = ["Animal", "WT", "KO"]
KEYED = [
    ["m1", "5.1", "7.2"],
    ["m2", "4.8", "6.9"],
    ["m3", "5.5", "7.7"],
    ["m4", "5.0", "7.1"],
    ["m5", "4.6", "8.0"],
]
#: The same measurements without a column that names the animals.
BARE = [row[1:] for row in KEYED]


def table(rows: list[list[str]], names: list[str] | None = None, *, key: bool = True) -> Table:
    names = names or (NAMES if len(rows[0]) == 3 else NAMES[1:])
    return Table(
        names=names,
        rows=rows,
        lines=list(range(2, len(rows) + 2)),
        keys=[(names[0],)] if key and names[0] == "Animal" else [],
        measured={name for name in names if name != "Animal"},
    )


def compare(before: list[list[str]], after: list[list[str]]) -> Changes:
    return compare_tables(table(before), table(after))


def placed(
    before: list[list[str]], after: list[list[str]], *marked: tuple[int, int]
) -> tuple[Changes, Placed]:
    old, new = table(before), table(after)
    changes = compare_tables(old, new)
    return changes, place_cells(old, new, changes, marked)


def kinds(changes: Changes) -> set[str]:
    """Every kind of change that is told."""
    told = {
        "cells": changes.cells,
        "added": changes.added,
        "inserted": changes.inserted,
        "removed": changes.removed,
        "renamed": changes.renamed,
        "columns_added": changes.columns_added,
        "columns_removed": changes.columns_removed,
        "columns_moved": changes.columns_moved,
        "reordered": changes.reordered,
        "unclear": changes.unclear,
    }
    return {name for name, found in told.items() if found}


both = pytest.mark.parametrize("rows", [KEYED, BARE], ids=["by a column", "by content"])


@both
def test_the_same_table_has_no_changes(rows: list[list[str]]) -> None:
    changes = compare(rows, [[f" {cell}0 " if "." in cell else cell for cell in r] for r in rows])
    assert changes.nothing and kinds(changes) == set()


@both
def test_three_changed_cells(rows: list[list[str]]) -> None:
    after = [list(row) for row in rows]
    last = len(rows[0]) - 1
    after[0][last], after[2][last - 1], after[4][last] = "9.9", "3.3", "2.2"
    changes, marks = placed(rows, after, (0, last), (1, last))
    assert kinds(changes) == {"cells"}
    assert changes.cells == [(0, last), (2, last - 1), (4, last)]
    # A mark stays with its value; whether it holds for a number typed over it only the user knows.
    assert marks.found == {(1, last): (1, last)}
    assert marks.unclear == {(0, last): [(0, last)]} and not marks.gone


@both
def test_an_added_and_an_inserted_row(rows: list[list[str]]) -> None:
    new = ["m6", "4.1", "6.6"][-len(rows[0]) :]
    changes, marks = placed(rows, [*rows, new], (3, 1))
    assert (kinds(changes), changes.added) == ({"added"}, [5])
    assert marks.found == {(3, 1): (3, 1)}

    changes, marks = placed(rows, [*rows[:2], new, *rows[2:]], (1, 1), (3, 1))
    assert (kinds(changes), changes.inserted) == ({"inserted"}, [2])
    assert marks.found == {(1, 1): (1, 1), (3, 1): (4, 1)}


@both
def test_a_removed_row_takes_its_marks_along(rows: list[list[str]]) -> None:
    changes, marks = placed(rows, [*rows[:1], *rows[2:]], (1, 1), (4, 1))
    assert (kinds(changes), changes.removed) == ({"removed"}, [1])
    assert marks.gone == [(1, 1)] and marks.found == {(4, 1): (3, 1)}


@both
@pytest.mark.parametrize("descending", [False, True])
def test_a_sorted_table(rows: list[list[str]], descending: bool) -> None:
    last = len(rows[0]) - 1
    after = sorted(rows, key=lambda row: float(row[last]), reverse=descending)
    changes, marks = placed(rows, after, (0, last), (4, last))
    assert kinds(changes) == {"reordered"}
    assert (changes.sorted_by, changes.descending) == ("KO", descending)
    for (old, _), (new, _) in marks.found.items():
        assert after[new] == rows[old]
    assert len(marks.found) == 2


def test_of_two_columns_in_order_the_one_that_says_more_is_named() -> None:
    names = ["Animal", "group", "value"]
    rows = [["a1", "WT", "4.4"], ["a2", "WT", "4.1"], ["b1", "KO", "6.2"], ["b2", "KO", "7.1"]]
    after = sorted(rows, key=lambda row: float(row[2]), reverse=True)
    changes = compare_tables(table(rows, names), table(after, names))
    # The groups stand in order too, but only because their values do.
    assert (changes.sorted_by, changes.descending) == ("value", True)


def test_rows_in_another_order_that_is_no_sorting() -> None:
    changes = compare(BARE, [BARE[i] for i in (3, 0, 4, 1, 2)])
    assert kinds(changes) == {"reordered"} and changes.sorted_by is None


@both
def test_a_renamed_column(rows: list[list[str]]) -> None:
    before = table(rows)
    after = table(rows, [*before.names[:-1], "Knock-out"])
    changes = compare_tables(before, after)
    assert kinds(changes) == {"renamed"} and changes.renamed == [("KO", "Knock-out")]
    last = len(rows[0]) - 1
    assert place_cells(before, after, changes, [(1, last)]).found == {(1, last): (1, last)}


def test_two_columns_that_changed_places_are_moved_not_renamed() -> None:
    before = table(BARE)
    after = table([row[::-1] for row in BARE], ["KO", "WT"])
    changes = compare_tables(before, after)
    assert kinds(changes) == {"columns_moved"}
    assert place_cells(before, after, changes, [(1, 0)]).found == {(1, 0): (1, 1)}


def test_a_column_with_other_values_is_new_and_the_old_one_is_gone() -> None:
    after = table([[row[0], str(i + 20)] for i, row in enumerate(BARE)], ["WT", "Rescue"])
    changes = compare_tables(table(BARE), after)
    assert kinds(changes) == {"columns_added", "columns_removed"}
    assert (changes.columns_removed, changes.columns_added) == (["KO"], ["Rescue"])


@both
def test_every_change_at_once(rows: list[list[str]]) -> None:
    last = len(rows[0]) - 1
    after = [list(row) for row in rows]
    after[1][last] = "6.0"
    new = ["m9", "4.1", "6.6"][-len(rows[0]) :]
    after = [after[0], new, *after[1:3], after[4], ["m10", "3.9", "6.1"][-len(rows[0]) :]]
    before = table(rows)
    newer = table(after, [*before.names[:-1], "Knock-out"])
    changes = compare_tables(before, newer)
    assert kinds(changes) == {"renamed", "cells", "inserted", "removed", "added"}
    assert changes.cells == [(2, last)]
    assert (changes.inserted, changes.removed, changes.added) == ([1], [3], [5])
    marks = place_cells(before, newer, changes, [(1, last), (3, last), (4, last)])
    assert marks.found == {(4, last): (4, last)}
    # Its value was typed over: whether the mark holds for the new one is asked.
    assert marks.unclear == {(1, last): [(2, last)]}
    assert marks.gone == [(3, last)]


def test_sorted_and_changed_by_the_identifying_column() -> None:
    after = sorted(([*row] for row in KEYED), key=lambda row: float(row[1]))
    at = next(i for i, row in enumerate(after) if row[0] == "m3")
    after[at][2] = "1.0"
    changes, marks = placed(KEYED, after, (2, 2))
    assert kinds(changes) == {"reordered", "cells"} and changes.by == ["Animal"]
    # Found by its animal; its value was typed over, so the mark is a question.
    assert marks.unclear == {(2, 2): [(at, 2)]} and not marks.found


def test_sorted_and_changed_beyond_recognition_is_unclear() -> None:
    """Without a name, a row with one value of two kept could be a new one just as well."""
    after = sorted(([*row] for row in BARE), key=lambda row: float(row[0]))
    at = next(i for i, row in enumerate(after) if row == BARE[2])
    after[at][1] = "1.0"
    changes, marks = placed(BARE, after, (2, 1), (0, 1))
    assert "unclear" in kinds(changes)
    assert (changes.unclear_before, changes.unclear_after) == ([2], [at])
    assert (0, 1) in marks.found and marks.unclear == {(2, 1): [(at, 1)]}


def test_blank_rows_are_no_change() -> None:
    spaced = [BARE[0], ["", ""], *BARE[1:3], [" ", ""], ["", ""], *BARE[3:]]
    changes, marks = placed(BARE, spaced, (0, 0), (4, 1))
    assert changes.nothing
    assert marks.found == {(0, 0): (0, 0), (4, 1): (7, 1)}
    assert compare(spaced, BARE).nothing


def test_duplicate_rows_that_all_stay_keep_their_marks() -> None:
    rows = [["1", "2"], ["1", "2"], ["3", "4"], ["1", "2"], ["5", "6"]]
    changes, marks = placed(rows, [*rows, ["7", "8"]], (1, 0), (3, 1))
    assert kinds(changes) == {"added"}
    assert marks.found == {(1, 0): (1, 0), (3, 1): (3, 1)}


def test_a_duplicate_that_is_gone_makes_only_its_own_marks_unclear() -> None:
    rows = [["1", "2"], ["1", "2"], ["3", "4"], ["5", "6"]]
    changes, marks = placed(rows, rows[1:], (1, 0), (2, 0))
    assert kinds(changes) == {"removed"}
    assert marks.unclear == {(1, 0): [(0, 0)]} and marks.found == {(2, 0): (1, 0)}


def test_marks_on_all_duplicates_need_no_answer() -> None:
    rows = [["1", "2"], ["1", "2"], ["3", "4"], ["5", "6"]]
    _, marks = placed(rows, rows[1:], (0, 0), (1, 0))
    assert not marks.unclear
    assert set(marks.found.values()) == {(0, 0)} and len(marks.gone) == 1


def test_a_table_that_holds_nothing_of_the_old_one_is_unclear() -> None:
    changes, marks = placed(BARE, [["91", "92"], ["93", "94"], ["95", "96"]], (0, 0))
    assert changes.unclear and not changes.rows
    assert list(marks.unclear) == [(0, 0)] and not marks.found


def test_cells_shifted_in_one_column_ask_about_the_mark() -> None:
    """A cell deleted with the ones below moved up: the mark means the value or the place."""
    after = [[a, b] for (a, _), b in zip(BARE, ["7.2", "7.7", "7.1", "8.0", ""], strict=True)]
    changes, marks = placed(BARE, after, (2, 1), (0, 1))
    assert kinds(changes) == {"cells"}
    assert marks.found == {(0, 1): (0, 1)}
    assert marks.unclear == {(2, 1): [(1, 1), (2, 1)]}


def test_an_excluded_value_deleted_with_shift_up_does_not_mark_its_neighbour() -> None:
    """Deleted in Excel with the cells below moved up: the value is gone, its cell holds another."""
    before = [["5.1", "7.2"], ["4.8", "6.9"], ["5.5", "19.9"], ["5.0", "7.1"], ["4.6", "8.0"]]
    after = [["5.1", "7.2"], ["4.8", "6.9"], ["5.5", "7.1"], ["5.0", "8.0"], ["4.6", ""]]
    changes, marks = placed(before, after, (2, 1))
    assert kinds(changes) == {"cells"}
    assert not marks.found and not marks.gone
    assert marks.unclear == {(2, 1): [(2, 1)]}


def test_an_emptied_cell_loses_its_mark() -> None:
    after = [["5.1", ""], *BARE[1:]]
    _, marks = placed(BARE, after, (0, 1))
    assert marks.gone == [(0, 1)] and not marks.found


def test_a_name_used_twice_identifies_no_row() -> None:
    twice = [["m1", *row[1:]] if row[0] == "m2" else row for row in KEYED]
    assert compare(KEYED, KEYED).by == ["Animal"]
    assert compare(KEYED, twice).by is None


def test_numbers_that_are_names_are_not_equal() -> None:
    changes = compare([["007", "1", "2"], ["8", "3", "4"]], [["7", "1", "2"], ["8", "3", "4"]])
    assert not changes.nothing


def test_a_long_table_is_compared_in_reasonable_time() -> None:
    rows = [[str(i), str(i * 7 % 1000)] for i in range(50_000)]
    after = [[a, str(int(b) + 1)] for a, b in rows]
    old, new = table(rows), table(after)
    changes = compare_tables(old, new)
    marks = place_cells(old, new, changes, [(i, 1) for i in range(0, 50_000, 10)])
    assert len(marks.found) + len(marks.gone) + len(marks.unclear) == 5000


def replicates(names: list[str], rows: list[list[str]]) -> Table:
    """A table of one group with its replicate columns, named as the grid names them."""
    return Table(
        names=names,
        rows=rows,
        lines=list(range(2, len(rows) + 2)),
        measured=set(names),
        blocks=[names],
    )


def test_a_replicate_put_between_two_others_does_not_take_their_marks() -> None:
    old = replicates(["WT", "WT (2)"], [["1", "11"], ["2", "12"], ["3", "13"], ["4", "14"]])
    rows = [["1", "21", "11"], ["2", "22", "12"], ["3", "23", "13"], ["4", "24", "14"]]
    new = replicates(["WT", "WT (2)", "WT (3)"], rows)
    changes = compare_tables(old, new)
    assert not changes.cells and len(changes.columns_added) == 1
    assert place_cells(old, new, changes, [(2, 1)]).found == {(2, 1): (2, 2)}


def test_a_value_that_moved_to_another_replicate_asks_about_its_mark() -> None:
    old = replicates(["WT", "WT (2)"], [["1", "11"], ["2", "12"], ["3", "13"], ["4", "14"]])
    new = replicates(["WT", "WT (2)"], [["1", "11"], ["2", "12"], ["13", "3"], ["4", "14"]])
    marks = place_cells(old, new, compare_tables(old, new), [(2, 1)])
    assert not marks.found and marks.unclear == {(2, 1): [(2, 0), (2, 1)]}


def test_a_sorted_column_with_equal_values_is_sorted_and_its_mark_follows_the_value() -> None:
    """Two values that happen to stay in order do not make the tied rows keep their places."""
    scores = ["4", "0", "7", "11", "3", "0", "11", "3", "12", "4"]
    old = table([[score] for score in scores], ["Score"])
    new = table([[score] for score in sorted(scores, key=float)], ["Score"])
    changes = compare_tables(old, new)
    assert kinds(changes) == {"reordered"} and changes.sorted_by == "Score"
    marks = place_cells(old, new, changes, [(1, 0)])
    assert not marks.gone and not marks.unclear
    assert [new.rows[at][0] for at, _ in marks.found.values()] == ["0"]


def test_a_value_that_left_its_row_for_a_changed_cell_asks_about_its_mark() -> None:
    """Dose 4 is gone, but its excluded 53.30 now stands at dose 3: not gone, a question."""
    doses = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    values = ["42.04", "63.61", "27.0", "53.30", "23.6", "-0", "47.0", "5.10", "95.10", "1,200"]
    later = ["1", "2", "3", "112", "5", "6", "7", "8", "9", "10"]
    moved = ["42.04", "63.61", "53.30", "27.0", "-0", "47.0", "5.10", "95.10", "1,200", ""]

    def xy(rows: list[list[str]]) -> Table:
        return Table(names=["Dose", "KO"], rows=rows, lines=list(range(2, 12)), keys=[("Dose",)])

    old = xy([list(row) for row in zip(doses, values, strict=True)])
    new = xy([list(row) for row in zip(later, moved, strict=True)])
    changes = compare_tables(old, new)
    assert changes.by == ["Dose"] and 3 not in changes.rows
    marks = place_cells(old, new, changes, [(3, 1)])
    assert not marks.gone and marks.unclear == {(3, 1): [(2, 1)]}


def test_a_value_in_a_row_told_as_added_is_offered_for_its_mark() -> None:
    names = ["KO", "Rescue", "WT"]
    old = table([["9", "3", "5"], ["4", "8", "8"], ["6", "9", "8"]], names)
    new = table([["9", "", "8"], ["6", "9", "8"], ["4", "8", ""]], names)
    changes = compare_tables(old, new)
    marks = place_cells(old, new, changes, [(1, 1)])
    assert not marks.gone and marks.unclear[1, 1][0] == (2, 1)


@both
def test_a_deleted_row_loses_its_mark_although_its_value_stands_elsewhere(
    rows: list[list[str]],
) -> None:
    """The same value unchanged in another row is not the excluded one: no question."""
    before = [rows[0], *rows[1:3], [*rows[3][:-1], rows[0][-1]], *rows[4:]]
    changes, marks = placed(before, before[1:], (0, len(rows[0]) - 1))
    assert kinds(changes) == {"removed"}
    assert marks.gone == [(0, len(rows[0]) - 1)] and not marks.unclear
