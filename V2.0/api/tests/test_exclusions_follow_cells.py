"""A value left out by hand stays out while the table around it, or the value itself, changes."""

from __future__ import annotations

from typing import Any

import pytest
from test_chart_tables_beside_data import TABLES, Research, research, step

from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.table_rules import PASTED_NAME

__all__ = ["research"]

CELLS = [
    ["Control", "Control (2)", "Drug"],
    ["1", "2", "3"],
    ["4", "5", "60"],
    ["7", "8", "9"],
    ["10", "11", "12"],
]
#: The 60, and why it is out.
SPILLED = {"row": 2, "column": 2, "reason": "spilled"}


def out(view: dict[str, Any]) -> list[tuple[str, int, str, str]]:
    """The values left out: text, line of the table, column and reason."""
    return [
        (item["reportedText"], cell["row"], cell["column"], item["exclusionReason"])
        for item in view["data"]["observations"]
        if item["exclusionReason"]
        for cell in item["lineage"]
    ]


def edited(row: int, column: int, value: str) -> list[list[str]]:
    return [
        [value if (at, field) == (row, column) else cell for field, cell in enumerate(line)]
        for at, line in enumerate(CELLS)
    ]


NEW = ["20", "21", "22"]
EDITS = {
    "another cell": (edited(1, 0, "1.5"), 2, "60"),
    "the cell itself": (edited(2, 2, "6"), 2, "6"),
    "a header": (edited(0, 2, "Compound"), 2, "60"),
    "a row put in above": ([*CELLS[:1], NEW, *CELLS[1:]], 3, "60"),
    "a row put in below": ([*CELLS[:3], NEW, *CELLS[3:]], 2, "60"),
    "a row taken out above": ([*CELLS[:1], *CELLS[2:]], 1, "60"),
    "a row taken out below": ([*CELLS[:3], *CELLS[4:]], 2, "60"),
}


@pytest.mark.parametrize("name", EDITS)
def test_a_value_stays_out_through_an_edit_a_save_and_reopening(
    research: Research, name: str
) -> None:
    first = research.save("column", CELLS, excluded=[SPILLED])
    assert out(first) == [("60", 3, "Drug", "spilled")]
    opened = research.table(first["revisionId"])
    assert (opened["excluded"], "struck" in opened) == ([SPILLED], False)

    cells, row, text = EDITS[name]
    view = research.save("column", cells, excluded=[SPILLED | {"row": row}])
    assert view["revisionId"] != first["revisionId"]
    assert out(view) == [(text, row + 1, cells[0][2], "spilled")]
    # Read again from the store, and saved once more from what the grid is given.
    again = research.table(research.view()["revisionId"])
    assert (again["cells"], again["excluded"]) == (cells, [SPILLED | {"row": row}])
    same = research.save("column", again["cells"], excluded=again["excluded"])
    assert out(same) == out(view)


def test_a_deleted_row_takes_its_exclusion_with_it(research: Research) -> None:
    research.save("column", CELLS, excluded=[SPILLED, {"row": 1, "column": 0, "reason": "cold"}])
    # The grid names only the exclusions whose cells are still there.
    view = research.save(
        "column", [*CELLS[:2], *CELLS[3:]], excluded=[{"row": 1, "column": 0, "reason": "cold"}]
    )
    assert out(view) == [("1", 2, "Control", "cold")]


def test_a_value_stays_out_when_measurements_are_saved_over_a_table_they_were_undone_to(
    research: Research,
) -> None:
    research.save("contingency", TABLES["contingency"])
    research.save("column", CELLS, excluded=[SPILLED])
    assert step(research, "undo")["measurementsId"] is None
    view = research.save("column", edited(1, 0, "1.5"), excluded=[SPILLED])
    assert out(view) == [("60", 3, "Drug", "spilled")]
    assert research.table(view["revisionId"])["excluded"] == [SPILLED]


def read(kind: str = "column", cells: list[list[str]] | None = None, **table: Any) -> Any:
    request = {"tableType": kind, "cells": cells or CELLS, **table}
    return read_pasted(TableRequest.model_validate(request), "project")


def notice(*cells: list[int]) -> dict[str, Any]:
    return {"code": "exclusions-unplaced", "cells": list(cells)}


@pytest.mark.parametrize(
    ("kind", "at", "cells"),
    [
        ("column", [0, 2], CELLS),  # a header
        ("column", [9, 0], CELLS),  # outside the table
        ("column", [2, 2], edited(2, 2, " ")),  # nothing in it
        ("xy", [2, 0], CELLS),  # an X, once the table is read as another type
        ("contingency", [2, 2], CELLS),  # counts, which take no exclusions
    ],
)
def test_an_exclusion_whose_cell_holds_no_measurement_is_named(
    kind: str, at: list[int], cells: list[list[str]]
) -> None:
    row, column = at
    result = read(kind, cells, excluded=[{"row": row, "column": column, "reason": "spilled"}])
    assert result["refusal"] is None
    assert result["exclusionNotice"] == notice(at)
    assert (result.get("source") or result["table"])["plan"]["exclusions"] == []


def test_a_table_without_exclusions_by_hand_reads_as_before() -> None:
    plain = read()
    assert plain["table"]["plan"]["exclusions"] == [] and "exclusionNotice" not in plain
    assert "exclusionNotice" not in read(excluded=[SPILLED])
    struck = read(struck=[[1, 1], [2, 2]])["table"]["plan"]
    assert struck["steps"][0]["struckReason"] == "Excluded in Prism"
    assert [item["reason"] for item in struck["exclusions"]] == ["Excluded in Prism"] * 2


def test_a_struck_value_is_not_doubled_and_keeps_its_own_path(research: Research) -> None:
    struck = [[1, 1], [2, 2]]
    view = research.save("column", CELLS, struck=struck, excluded=[SPILLED])
    # The reason given by hand is the one kept; the other value is still struck out in Prism.
    assert out(view) == [
        ("2", 2, "Control (2)", "Excluded in Prism"),
        ("60", 3, "Drug", "spilled"),
    ]
    opened = research.table(view["revisionId"])
    assert (opened["struck"], opened["excluded"]) == ([[1, 1]], [SPILLED])
    again = research.save("column", CELLS, struck=opened["struck"], excluded=opened["excluded"])
    assert out(again) == out(view)
    # Only by hand: the table does not say that anything came from Prism.
    only = read(struck=[[2, 2]], excluded=[SPILLED])["table"]["plan"]
    assert "struckReason" not in only["steps"][0]


def points(cells: list[list[str]], *excluded: dict[str, Any]) -> dict[tuple[int, str], float]:
    table = read(cells=cells, excluded=list(excluded))["table"]
    raw = parse_sources("project", [(PASTED_NAME, table["text"].encode())])
    data = prepare(raw, PreparationPlan.model_validate(table["plan"]))
    spec = new_chart_spec(data, ScientificChartSpec.model_validate({"kind": "grouped_strip"}))
    return {
        (at["row"], at["column"]): point["x"]
        for point in compute_chart(data, spec)["points"]
        for at in point["observation"]["lineage"]
    }


def test_the_other_points_stay_where_they_are() -> None:
    before = points(CELLS)
    without = {at: x for at, x in before.items() if at != (3, "Drug")}
    assert len(without) == len(before) - 1
    assert points(CELLS, SPILLED) == without
    # Carried over an edit too, of another cell and of the one left out.
    assert points(edited(1, 0, "1.5"), SPILLED) == without
    assert points(edited(2, 2, "6"), SPILLED) == without
