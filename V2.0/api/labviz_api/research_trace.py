"""Where the numbers of a drawn chart come from: the cell of each point, the rows of each result.

It reads a computed or a stored result and changes nothing in it: neither the plan nor a hash
knows of this.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from .chart_notes import bracket_label
from .dates import place_on_x
from .engine.layers import LAYERS
from .engine.stats.fit_comparison import METHOD_LABELS as EC50_METHODS
from .engine.stats.methods.base import WITHIN_GROUPS
from .plan_notes import chart_marks
from .research_tables import from_table, table_columns

#: The excluded values a draft names, as many as a page of a saved chart has rows.
EXCLUDED_SHOWN = 100

Cell = list[int]
Item = dict[str, Any]


def point_cells(prepared: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Where each point's value stands, as [source, row, column], and the first excluded ones.

    The row counts from the header, 0, as in the table's `excluded`; the column is an index into
    `columns`, which are those of the grid when the data are a table.
    """
    plan = prepared["plan"]
    names = table_columns(plan) if from_table(plan) else []
    columns = {name: index for index, name in enumerate(names)}
    sources = {source["id"]: index for index, source in enumerate(prepared["sources"])}

    def place(item: Item) -> Cell:
        cell = item["lineage"][0]
        column = columns.setdefault(cell["column"], len(columns))
        return [sources[cell["sourceId"]], cell["row"] - 1, column]

    cells = {point["observation"]["id"]: place(point["observation"]) for point in result["points"]}
    excluded = [
        {"cell": place(item), "text": item["reportedText"], "reason": item["exclusionReason"]}
        for item in result["excluded"][:EXCLUDED_SHOWN]
    ]
    return {"columns": list(columns), "cells": cells, "excludedCells": excluded}


def runs(cells: Iterable[Cell]) -> list[list[int]]:
    """Cells as [source, column, first row, last row]: a group is mostly one stretch of a column."""
    found: list[list[int]] = []
    for source, column, row in sorted((source, column, row) for source, row, column in cells):
        if found and found[-1][:2] == [source, column] and found[-1][3] >= row - 1:
            found[-1][3] = row
        else:
            found.append([source, column, row, row])
    return found


def traced(result: dict[str, Any], cells: dict[str, Cell]) -> list[dict[str, Any]]:
    """Each mean, curve and bracket of the chart: its marks, its numbers and the cells behind it.

    `marks` are ids of the plan's marks, `index` the place in them where a mark holds several.
    `bracket:n` is the plan's bracket n, counted from 0. Every number is one the result states.
    """
    spec = result["spec"]
    members: dict[Any, list[Item]] = defaultdict(list)
    for point in result["points"]:
        members[point["observation"]["group"]].append(point["observation"])

    def behind(labels: Iterable[Any], field: str = "", levels: Iterable[Any] = ()) -> Any:
        """The cells of these groups, or those of them at these levels of a field."""
        items = (item for label in labels for item in members[label])
        return runs(cells[i["id"]] for i in items if not field or i[field] in levels)

    def summary(cell: dict[str, Any], label: Any, at: Any, marks: list[str]) -> dict[str, Any]:
        lower, upper = cell.get("interval") or (None, None)
        return {
            "kind": "summary",
            "marks": marks,
            "index": None,
            "groups": [label],
            "at": at,
            "n": [cell["summaryN"]],
            "statistic": spec["summary"],
            "unit": spec["summaryUnit"],
            "estimate": cell["summary"],
            "lower": lower,
            "upper": upper,
        }

    out: list[dict[str, Any]] = []
    for group in result["groups"]:
        label, position = group["label"], group["position"]
        for cell in group.get("cells", [group]):
            if cell.get("summary") is None:
                continue
            level = cell["label"] if "cells" in group else None
            marks = [f"summary:{cell['position']}", f"interval:{cell['position']}"]
            rows = behind([label]) if level is None else behind([label], "factorB", [level])
            out.append(summary(cell, label, level, marks) | {"cells": rows})
        for index, cell in enumerate(group.get("xySummaries", [])):
            marks = [f"xy-mean:{position}", f"xy-error:{position}"]
            rows = behind([label], "xValue", [cell["x"]])
            at = place_on_x(result, cell["x"])
            out.append(summary(cell, label, at, marks) | {"index": index, "cells": rows})
    positions = {group["label"]: group["position"] for group in result["groups"]}
    if fits := result.get("fits"):
        out += [
            {
                "kind": "curve",
                "marks": [f"xy-fit:{positions[curve['group']]}"],
                "index": None,
                "groups": [curve["group"]],
                "at": None,
                "n": [len(members[curve["group"]])],
                "level": fits["confidence"],
                "parameters": [
                    {name: item[name] for name in ("name", "estimate", "lower", "upper")}
                    for item in curve["parameters"]
                ],
                "cells": behind([curve["group"]]),
            }
            for curve in fits["curves"]
        ]
    if result.get("analysis"):
        out += compared(result, members, behind)
    return out


def compared(
    result: dict[str, Any], members: dict[Any, list[Item]], behind: Callable[..., Any]
) -> list[dict[str, Any]]:
    """What the brackets, the line of a correlation and two curves say, from the stored test."""
    analysis = result["analysis"]
    test = analysis["result"]
    followed = test.get("comparisons")
    counts = {(item["group"], item.get("level")): item["n"] for item in analysis["groups"]}
    unit = analysis["analysisUnit"]
    followed_over = (analysis.get("design") or {}).get("within")

    def count(group: Any, level: Any) -> int | None:
        """How many values one side of a comparison is of.

        A test that follows its units counts those of the group, read at this level or not. Of a
        comparison at a level the n is that of the units read there, as Prism lists an N for each
        of the two means.
        """
        if level is None or not followed_over:
            return counts.get((group, level))
        key = "sampleId" if unit == "sample" else "experimentalUnit"

        def at(item: Item) -> Any:
            value = item[followed_over]
            return place_on_x(result, value) if followed_over == "xValue" else value

        return len({item[key] for item in members[group] if at(item) == level})

    def told(
        marks: list[str], groups: list[Any], at: Any, row: dict[str, Any] | None
    ) -> dict[str, Any]:
        """The numbers of one comparison, or those of the test when nothing followed it."""
        estimate = test["estimate"] or {}
        numbers = row or estimate | {"estimate": estimate.get("value"), "p": test["p"]}
        p = numbers["p"]
        return {
            "kind": "comparison",
            "marks": marks,
            "index": None,
            "groups": groups,
            "at": at,
            "unit": unit,
            "statistic": None if row else estimate.get("name"),
            "level": analysis["parameters"]["confidence"] if row else estimate.get("level"),
            **{name: numbers.get(name) for name in ("estimate", "lower", "upper")},
            "p": p,
            "pText": None if p is None else bracket_label(p, "p"),
        }

    out = []
    if result.get("xyRegression"):
        label = analysis["groups"][0]["group"]
        one = told(["xy-regression"], [label], None, None)
        out.append(one | {"n": [count(label, None)], "cells": behind([label])})
    if analysis["method"] in EC50_METHODS and test["p"] is not None:
        # Where two curves are not compared, the EC50 of each stands with the curve itself.
        places = {group["label"]: group["position"] for group in result["groups"]}
        labels = [item["group"] for item in analysis["groups"]]
        one = told([f"xy-fit:{places[label]}" for label in labels], labels, None, None)
        n = [count(label, None) for label in labels]
        out.append(one | {"n": n, "cells": behind(labels)})
    for index, note in enumerate(chart_marks(result, "chart")):
        marks, at = [f"bracket:{index}"], note.at
        if not followed:
            one = told(marks, note.pair, at, None)
        else:
            # In the order of the test, whose sign the estimate has.
            row = next(
                row
                for row in followed["rows"]
                if set(row["groups"]) == set(note.pair) and row.get("at") == at
            )
            one = told(marks, row["groups"], at, row)
        if LAYERS[result["spec"]["kind"]].x_axis == "pairTimes":
            n, rows = [count(at, None)], behind([at], "time", note.pair)
        elif followed and followed["method"] in WITHIN_GROUPS:
            n = [count(at, level) for level in one["groups"]]
            rows = behind([at], "factorB", note.pair)
        else:
            n = [count(group, at) for group in one["groups"]]
            rows = behind(note.pair) if at is None else behind(note.pair, "factorB", [at])
        out.append(one | {"n": n, "cells": rows})
    return out


def trace(prepared: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """The cells of a chart's points, and what stands behind its other marks."""
    found = point_cells(prepared, result)
    return {**found, "traced": traced(result, found["cells"])}
