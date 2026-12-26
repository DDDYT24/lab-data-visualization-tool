"""Which rows of a line chart belong to one run, so that a line never joins two of them.

A run is a set of rows along which X goes one way, in the order of the table. Several runs of
the same measurement stand in one table in two ways: a column names them, or they follow one
another and X starts again. Where neither is so, the rows do not say where a line may go:
an X that stands twice in a row is two runs side by side, two that meet there or one value
measured again, and a line would have to guess which.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
else:
    np = scientific_module("numpy")
    pd = scientific_module("pandas")

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from .models import RunSource

#: Columns whose name alone says that they number the runs.
RUN_NAME = re.compile(
    r"(?:technical|biological|tech|bio)? ?(?:runs?|reps?|replicates?|repeats?|trials?)"
    r"(?: ?(?:id|no|nr|number|index))?(?: ?\d+)?"
    r"|(?:重复|平行|运行)(?:样|组)?(?:编号|序号|次数|号)?",
    re.IGNORECASE,
)
MAX_RUN_COLUMNS = 8
MAX_RUN_KEY = 3
#: X that starts again without repeating a value is a new run only after this many points.
UNREPEATED_RUN = 3


@dataclass(frozen=True)
class Runs:
    source: RunSource
    #: The columns that tell the runs apart; empty unless `source` is "columns".
    fields: list[str]
    count: int
    #: The run of each row, numbered from 0 in the order of the table.
    index: np.ndarray[Any, Any]


class GroupRuns:
    """The runs of the rows of one group, looked for once for all the series that draw them."""

    def __init__(self, rows: pd.DataFrame, x_field: str, used: set[str]) -> None:
        self.rows, self.x_field, self.used = rows, x_field, used
        self.every = find_runs(rows, x_field, used)

    def of(self, drawn: np.ndarray[Any, Any]) -> Runs:
        """The runs of the rows that one series draws, in their order.

        They are looked for in all rows: where the end of one run and the start of the next have
        no value, the rest looks like one run.
        """
        every = self.every
        if drawn.all():
            return every
        if every.source != "unknown":
            run = np.asarray(pd.factorize(every.index[drawn])[0])
            count = len(np.unique(run))
            if count < 2:
                return Runs("single", [], 1, run)
            return Runs(every.source, every.fields, count, run)
        # Rows without a value, as those not measured yet, can hide what the others tell.
        own = find_runs(self.rows[drawn], self.x_field, self.used)
        if own.source == "columns" or self.goes_on(np.flatnonzero(drawn), own.index):
            return own
        return Runs("unknown", [], 0, np.zeros(len(own.index), dtype=int))

    def goes_on(self, at: np.ndarray[Any, Any], run: np.ndarray[Any, Any]) -> bool:
        """Whether X never turns back in the rows left out between two rows of one run."""
        x = x_order(self.rows[self.x_field])
        ahead = np.sign(np.diff(x[at]))[:1]
        if not len(ahead):
            return True
        back = np.concatenate(([0], np.cumsum(np.sign(np.diff(x)) == -ahead)))[at]
        return not (np.diff(back)[np.diff(run) == 0]).any()


def find_runs(rows: pd.DataFrame, x_field: str, used: set[str]) -> Runs:
    """The runs these rows make; `used` are the columns the chart uses for something else."""
    size = len(rows)
    single = Runs("single", [], 1, np.zeros(size, dtype=int))
    if size < 2:
        return single
    x = x_order(rows[x_field])
    forward = one_way(x, np.zeros(size, dtype=int))
    _, at = np.unique(x, return_inverse=True)
    most = int(np.bincount(at).max())
    named, others = run_columns(rows, used, most)
    # Rows along which X goes one way are split only by a column whose name says that it should be.
    fields, index = run_key(x, at, most, named, {} if forward else others)
    if index is not None:
        return Runs("columns", fields, int(index.max()) + 1, index)
    if forward:
        return single
    index = restarts(x, repeated=most > 1)
    if index is not None:
        return Runs("order", [], int(index.max()) + 1, index)
    return Runs("unknown", [], 0, single.index)


def x_order(values: pd.Series[Any]) -> np.ndarray[Any, Any]:
    """X as numbers that keep its order; text has the order of its first appearance, as drawn."""
    if pd.api.types.is_numeric_dtype(values):
        return np.asarray(values, dtype=float)
    if pd.api.types.is_datetime64_any_dtype(values):
        return np.asarray(values, dtype="datetime64[ns]").astype("int64")
    return np.asarray(pd.factorize(values)[0])


def one_way(x: np.ndarray[Any, Any], run: np.ndarray[Any, Any]) -> bool:
    """Whether X only rises or only falls along each run."""
    order = np.argsort(run, kind="stable")
    steps, ordered = np.diff(x[order]), run[order]
    inside = ordered[1:] == ordered[:-1]
    count = int(run.max()) + 1
    rising = np.bincount(ordered[1:][inside & (steps > 0)], minlength=count) > 0
    falling = np.bincount(ordered[1:][inside & (steps < 0)], minlength=count) > 0
    return not (steps[inside] == 0).any() and not (rising & falling).any()


def run_columns(
    rows: pd.DataFrame, used: set[str], most: int
) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, np.ndarray[Any, Any]]]:
    """The columns that may tell runs apart: those named so, and those with few enough values."""
    named, others = {}, {}
    for column in rows.columns:
        if str(column) in used:
            continue
        codes, values = pd.factorize(rows[column])
        if len(values) < 2 or (codes < 0).any():
            continue
        if RUN_NAME.fullmatch(re.sub(r"[\s_.#-]+", " ", str(column)).strip()):
            named[str(column)] = np.asarray(codes)
        elif len(values) <= most:
            others[str(column)] = np.asarray(codes)
    return named, others


def run_key(
    x: np.ndarray[Any, Any],
    at: np.ndarray[Any, Any],
    most: int,
    named: dict[str, np.ndarray[Any, Any]],
    others: dict[str, np.ndarray[Any, Any]],
) -> tuple[list[str], np.ndarray[Any, Any] | None]:
    """The fewest columns that together name the runs, and among those the ones with fewest runs.

    Columns without a telling name count only when some X was measured once in every run they
    make; a column that happens to split the rows does not do that. Nor does one that changes
    halfway along X, as the operator or the stage does: its parts follow one another in one run.
    """
    columns = dict(list({**named, **others}.items())[:MAX_RUN_COLUMNS])
    fullest = at == np.bincount(at).argmax()
    for size in range(1, MAX_RUN_KEY + 1):
        best: tuple[list[str], np.ndarray[Any, Any]] | None = None
        for fields in combinations(columns, size):
            key = columns[fields[0]]
            for field in fields[1:]:
                key = key * (int(columns[field].max()) + 1) + columns[field]
            if len(np.unique(key[fullest])) < most:
                continue
            run = np.asarray(pd.factorize(key)[0])
            count = int(run.max()) + 1
            if count > len(x) // 2 or not (count == most or any(name in named for name in fields)):
                continue
            if not any(name in named for name in fields) and end_to_end(x, run):
                continue
            if (best is None or count < int(best[1].max()) + 1) and one_way(x, run):
                best = (list(fields), run)
        if best is not None:
            return best
    return [], None


def end_to_end(x: np.ndarray[Any, Any], run: np.ndarray[Any, Any]) -> bool:
    """Whether each run begins only where the one before it along X has ended."""
    count = int(run.max()) + 1
    first, last = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(first, run, x)
    np.maximum.at(last, run, x)
    order = np.lexsort((last, first))
    return bool((first[order][1:] >= last[order][:-1]).all())


def restarts(x: np.ndarray[Any, Any], *, repeated: bool) -> np.ndarray[Any, Any] | None:
    """Runs that follow one another: X goes one way, jumps back and goes the same way again."""
    steps = np.sign(np.diff(x))
    if (steps == 0).any():
        return None
    back = steps != steps[0]
    run = np.concatenate(([0], np.cumsum(back)))
    # A trace that turns round, as a loop does, leaves runs of single points here.
    if np.bincount(run).min() < (2 if repeated else UNREPEATED_RUN):
        return None
    if not repeated:
        # No value was measured again. Runs then begin about where the first did, and the order
        # is not that of one series sorted as text (1, 10, 12, 2, 4).
        starts = np.concatenate(([0], np.flatnonzero(back) + 1))
        ahead = x * steps[0]
        if ahead[starts].max() >= ahead[starts + 1].min() or sorted_as_text(x):
            return None
    return run


def sorted_as_text(x: np.ndarray[Any, Any]) -> bool:
    texts = [np.format_float_positional(value, trim="-") for value in x]
    return texts in (sorted(texts), sorted(texts, reverse=True))
