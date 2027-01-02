"""A saved workbook against the data in LabViz: what changed, what it does to the result, and
what taking it over gives. Exclusions follow their cells or are asked about, never guessed."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_chart_tables_beside_data import TABLES, Research, research
from test_figure_layout import figure
from test_workbook_files import book

from labviz_api.chart_notes import bracket_label
from labviz_api.refusals import PreparationError
from labviz_api.workbook_changes import read_version

__all__ = ["research"]

COLUMN = [
    ["WT", "KO"],
    ["5.1", "7.2"],
    ["4.8", "6.9"],
    ["5.5", "7.7"],
    ["5.0", "7.1"],
    ["4.6", "8.0"],
]
XY = [["Dose", "WT", "KO"], ["1", "5.1", "7.2"], ["2", "4.8", "6.9"], ["4", "5.5", "7.7"]]
LONG = [
    ["animal", "group", "value"],
    *([f"m{at}", "WT" if at < 5 else "KO", str(value)] for at, value in
      enumerate([5.1, 4.8, 5.5, 5.0, 7.2, 6.9, 7.7, 8.0], 1)),
]  # fmt: skip
PLAN: dict[str, Any] = {
    "mapping": {
        "value": "value",
        "group": "group",
        "sample": "animal",
        "experimentalUnit": "animal",
    },
    "analysisUnit": "experimental_unit",
}
SPEC = {
    "kind": "grouped_strip",
    "title": "Kept",
    "summary": "mean_sd",
    "test": {"method": "welch_t"},
}
FOLDER = r"C:\Users\Someone\Secret folder"


def numbers(rows: list[list[str]]) -> list[list[Any]]:
    """The cells as Excel keeps them."""

    def cell(text: str) -> Any:
        try:
            return float(text)
        except ValueError:
            return text or None

    return [[cell(text) for text in row] for row in rows]


def workbook(rows: list[list[str]], *, above: int = 0, sheet: str = "Data") -> bytes:
    return bytes(book((sheet, [["Notes"]] * above + numbers(rows))))


class Linked:
    """A project whose data come from `experiment.xlsx`."""

    def __init__(self, research: Research) -> None:
        self.research = research

    def ask(
        self, payload: bytes, name: str = "experiment.xlsx", files: Any = (), **request: Any
    ) -> Any:
        body = json.dumps({"sheet": "Data", "headerRow": 1, "spec": SPEC} | request).encode()
        sent = [("file", (name, payload)), ("request", ("request.json", body))]
        sent += [("files", item) for item in files]
        return self.research.client.post(self.research.url + "/workbook/compare", files=sent)

    def grid(
        self,
        old: list[list[str]],
        new: list[list[str]],
        excluded: tuple[tuple[int, int], ...] = (),
        kind: str = "column",
        above: int = 0,
        **request: Any,
    ) -> dict[str, Any]:
        out = [{"row": r, "column": c, "reason": f"spilled {r}"} for r, c in excluded]
        table = {"tableType": kind, "cells": old, "excluded": out, **request.pop("table", {})}
        answer = self.ask(workbook(new, above=above), table=table, headerRow=above + 1, **request)
        assert answer.status_code == 200, answer.text
        return dict(answer.json())


@pytest.fixture
def linked(research: Research) -> Linked:
    return Linked(research)


def edited(rows: list[list[str]], **cells: str) -> list[list[str]]:
    """The rows with cells replaced: r2c1="9.9"."""
    out = copy.deepcopy(rows)
    for place, value in cells.items():
        row, column = place[1:].split("c")
        out[int(row)][int(column)] = value
    return out


def told(answer: dict[str, Any]) -> set[str]:
    """Every kind of change that the answer names."""
    changes = answer["changes"]
    found = {
        name
        for name in ("cells", "added", "inserted", "removed", "unclear")
        if changes[name]["total"]
    }
    return found | {
        name
        for name in ("reordered", "renamed", "columnsAdded", "columnsRemoved", "columnsMoved")
        if changes[name]
    }


def facts(answer: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [row for row in answer["result"]["difference"]["rows"] if row["kind"] == kind]


def test_three_changed_cells_with_n_estimate_and_p(linked: Linked) -> None:
    answer = linked.grid(COLUMN, edited(COLUMN, r1c0="5.3", r3c1="9.1", r5c1="6.0"), above=3)
    assert told(answer) == {"cells"} and not answer["same"]
    cells = answer["changes"]["cells"]["items"]
    # Excel's row numbers: three lines of notes and the names stand above.
    assert [(c["line"], c["column"], c["before"], c["after"]) for c in cells] == [
        (5, "WT", "5.1", "5.3"),
        (7, "KO", "7.7", "9.1"),
        (9, "KO", "8.0", "6"),
    ]
    assert [row["before"]["value"] for row in facts(answer, "n")] == [5, 5]
    [estimate], [p] = facts(answer, "estimate"), facts(answer, "p")
    assert estimate["change"] and p["before"]["value"] != p["after"]["value"]


def test_the_answer_is_what_a_save_of_the_same_cells_gives(linked: Linked) -> None:
    """The numbers of the notice are those of the chart after taking over."""
    new = edited(COLUMN, r2c1="9.9")
    answer = linked.grid(COLUMN, new, excluded=((4, 0),))
    table = answer["next"]
    [p] = facts(answer, "p")
    draft = linked.research.send(
        "POST",
        "/chart-drafts",
        params={"session": "s", "sequence": 1, "compare": True},
        json={
            "spec": SPEC,
            "table": {
                "tableType": "column",
                "cells": table["cells"],
                "excluded": table["excluded"],
                "workbook": answer["workbook"],
            },
        },
    )
    assert draft["chart"]["analysis"]["result"]["p"] == p["after"]["value"]


def test_an_added_and_an_inserted_row(linked: Linked) -> None:
    new = ["4.4", "6.1"]
    answer = linked.grid(COLUMN, [*COLUMN, new], excluded=((2, 1),))
    assert told(answer) == {"added"} and answer["changes"]["added"]["items"][0]["line"] == 7
    assert [row["change"] for row in facts(answer, "n")] == [1, 1]
    answer = linked.grid(COLUMN, [*COLUMN[:2], new, *COLUMN[2:]], excluded=((1, 0), (2, 1)))
    assert told(answer) == {"inserted"} and answer["changes"]["inserted"]["items"][0]["line"] == 3
    assert [(e["row"], e["column"], e["reason"]) for e in answer["next"]["excluded"]] == [
        (1, 0, "spilled 1"),
        (3, 1, "spilled 2"),
    ]


def test_a_sorted_table_gives_the_same_result(linked: Linked) -> None:
    new = [COLUMN[0], *sorted(COLUMN[1:], key=lambda row: float(row[1]))]
    answer = linked.grid(COLUMN, new, excluded=((3, 1),))
    assert told(answer) == {"reordered"}
    assert answer["changes"]["reordered"] == {"by": "KO", "descending": False}
    [excluded] = answer["next"]["excluded"]
    assert answer["next"]["cells"][excluded["row"]][excluded["column"]] == "7.7"
    assert {row["change"] for row in answer["result"]["difference"]["rows"]} == {0}


def test_a_renamed_group_keeps_its_steps_and_the_test(linked: Linked) -> None:
    new = [["WT", "Knock-out"], *COLUMN[1:]]
    keep = {"kind": "filter", "field": "group", "values": ["WT", "KO"], "keep": True}
    spec = SPEC | {"test": {"method": "welch_t", "groups": ["WT", "KO"]}}
    answer = linked.grid(COLUMN, new, excluded=((1, 1),), table={"steps": [keep]}, spec=spec)
    assert told(answer) == {"renamed"}
    assert answer["changes"]["renamed"] == [{"before": "KO", "after": "Knock-out"}]
    assert answer["next"]["groups"] == {"KO": "Knock-out"}
    assert answer["next"]["steps"][0]["values"] == ["WT", "Knock-out"]
    assert answer["next"]["excluded"] == [{"row": 1, "column": 1, "reason": "spilled 1"}]
    rows = answer["result"]["difference"]["rows"]
    assert rows and {row["change"] for row in rows} == {0}


def test_a_replicate_added_to_a_group_is_no_renaming(linked: Linked) -> None:
    old = [
        ["", "WT", "", "KO"],
        ["a", "1", "11", "5"],
        ["b", "2", "12", "6"],
        ["c", "3", "14", "8"],
    ]
    new = [
        ["", "WT", "", "", "KO"],
        *([row[0], row[1], str(20 + at), *row[2:]] for at, row in enumerate(old[1:])),
    ]
    answer = linked.grid(old, new, excluded=((2, 2),), kind="grouped", spec=None)
    assert told(answer) == {"columnsAdded"} and answer["next"]["groups"] == {}
    [excluded] = answer["next"]["excluded"]
    assert answer["next"]["cells"][excluded["row"]][excluded["column"]] == "12"


def test_changes_mixed_with_an_xy_table(linked: Linked) -> None:
    """Sorted by dose downwards, a cell changed, a row added and a data set renamed at once."""
    new = [["Dose", "WT", "Knock-out"], ["8", "6", "9"], ["4", "5.5", "7.7"], ["2", "4.8", "3.3"],
           ["1", "5.1", "7.2"]]  # fmt: skip
    answer = linked.grid(XY, new, excluded=((2, 2), (3, 1)), kind="xy", spec=None)
    assert told(answer) == {"reordered", "cells", "added", "renamed"}
    assert answer["changes"]["matchedBy"] == ["Dose"]
    [cell] = answer["changes"]["cells"]["items"]
    assert (cell["before"], cell["after"], cell["excluded"]) == ("6.9", "3.3", True)
    # The excluded 6.9 was typed over: the mark is asked about, the other one follows its row.
    [question] = answer["questions"]
    assert [(o["row"], o["column"], o["value"]) for o in question["options"]] == [(3, 2, "3.3")]
    assert answer["next"]["excluded"] == [{"row": 2, "column": 1, "reason": "spilled 3"}]


def test_blank_rows_are_kept_and_are_no_change(linked: Linked) -> None:
    new = [*COLUMN[:3], ["", ""], *COLUMN[3:]]
    answer = linked.grid(COLUMN, new, excluded=((4, 0),))
    assert answer["same"] and told(answer) == set()
    # The grid's rows stay Excel's rows.
    assert answer["next"]["cells"][3] == ["", ""]
    assert answer["next"]["excluded"] == [{"row": 5, "column": 0, "reason": "spilled 4"}]


def test_an_unclear_exclusion_is_asked_about_and_the_answer_is_kept(linked: Linked) -> None:
    """A value was deleted and the ones below moved up: the mark means the value or the place."""
    shifted = ["7.2", "7.7", "7.1", "8.0", ""]
    new = [COLUMN[0], *([row[0], b] for row, b in zip(COLUMN[1:], shifted, strict=True))]
    answer = linked.grid(COLUMN, new, excluded=((3, 1), (1, 0)))
    [question] = answer["questions"]
    assert (question["value"], question["reason"]) == ("7.7", "spilled 3")
    assert [(o["row"], o["value"]) for o in question["options"]] == [(2, "7.7"), (3, "7.1")]
    # Which numbers count is not known yet, so none are shown.
    assert answer["result"] is None
    assert [e["row"] for e in answer["next"]["excluded"]] == [1]

    at = {"row": question["row"], "column": question["column"]}
    settled = linked.grid(
        COLUMN, new, ((3, 1), (1, 0)), answers=[at | {"to": {"row": 2, "column": 1}}]
    )
    assert settled["questions"] == [] and settled["result"]["difference"]
    assert {(e["row"], e["reason"]) for e in settled["next"]["excluded"]} == {
        (1, "spilled 1"),
        (2, "spilled 3"),
    }
    dropped = linked.grid(COLUMN, new, ((3, 1), (1, 0)), answers=[at | {"to": None}])
    # Its value is still in the table: the exclusion is ended by the user, not lost with it.
    assert dropped["exclusions"]["gone"]["total"] == 0 and dropped["exclusions"]["ended"] == 1
    assert dropped["exclusions"]["kept"] == 1
    # Only what was offered can be chosen.
    wrong = at | {"to": {"row": 5, "column": 0}}
    table = {"tableType": "column", "cells": COLUMN,
             "excluded": [{"row": 3, "column": 1, "reason": "x"}]}  # fmt: skip
    refused = linked.ask(workbook(new), table=table, answers=[wrong])
    assert refused.json()["code"] == "unknown-exclusion"


def test_another_table_altogether_is_said_to_be_unclear(linked: Linked) -> None:
    new = [["WT", "KO"], ["91", "92"], ["93", "94"], ["95", "96"]]
    answer = linked.grid(COLUMN, new, excluded=((1, 1),))
    assert answer["changes"]["unclear"]["total"] == 3 and len(answer["questions"]) == 1


def test_a_removed_row_names_the_exclusion_that_goes_with_it(linked: Linked) -> None:
    answer = linked.grid(COLUMN, [*COLUMN[:3], *COLUMN[4:]], excluded=((3, 1),))
    assert told(answer) == {"removed"} and answer["next"]["excluded"] == []
    [gone] = answer["exclusions"]["gone"]["items"]
    assert (gone["value"], gone["reason"]) == ("7.7", "spilled 3")


def test_an_empty_grid_is_filled_without_a_comparison(linked: Linked) -> None:
    answer = linked.grid([["", ""], ["", ""]], COLUMN)
    assert answer["first"] and answer["changes"] is None
    assert [row[0] for row in answer["next"]["cells"]][:2] == ["WT", "5.1"]


def test_without_a_chart_the_answer_names_what_one_can_be_made_of(linked: Linked) -> None:
    answer = linked.grid(XY, edited(XY, r1c1="6"), kind="xy", spec=None)
    assert answer["result"] is None
    data = answer["data"]
    assert (data["groups"], data["mapping"]["x"]) == (["WT", "KO"], "Dose")


def test_files_that_were_never_chosen_are_taken_as_they_are(linked: Linked) -> None:
    empty = {"mapping": {"value": ""}}
    answer = linked.ask(workbook(LONG), plan=empty, spec=None).json()
    assert answer["first"] and answer["next"]["name"] == "experiment.xlsx [Data].tsv"
    assert answer["next"]["plan"]["workbook"]["file"] == "experiment.xlsx"


def test_data_that_cannot_be_drawn_say_why_beside_the_changes(linked: Linked) -> None:
    answer = linked.grid(COLUMN, edited(COLUMN, r2c0="broken"))
    assert told(answer) == {"cells"} and answer["result"]["difference"] is None
    assert answer["result"]["refusal"]["code"] == "table-invalid-number"


@pytest.mark.parametrize("kind", TABLES)
def test_count_and_survival_tables_compare_their_own_tests(linked: Linked, kind: str) -> None:
    old = TABLES[kind]
    new = copy.deepcopy(old)
    new[1][1 if kind == "contingency" else 0] = "7"
    answer = linked.grid(old, new, kind=kind, spec=None)
    assert told(answer) == {"cells"}
    [p] = facts(answer, "p")
    assert p["before"]["value"] != p["after"]["value"] and facts(answer, "n")


@pytest.mark.parametrize(
    ("method", "before", "after"),
    [
        # scipy.stats.fisher_exact([[9, 3], [3, 9]]) and [[10, 3], [3, 9]], two-sided.
        ("fisher_exact", 0.039125701327881963, 0.016931715477953198),
        # scipy.stats.chi2_contingency of the same tables, with Yates' correction.
        ("chi_square", 0.041226833337163815, 0.02812683226585893),
    ],
)
def test_a_count_table_is_compared_by_the_test_its_chart_uses(
    linked: Linked, method: str, before: float, after: float
) -> None:
    old = [["Outcome", "A", "B"], ["Yes", "9", "3"], ["No", "3", "9"]]
    answer = linked.grid(
        old, edited(old, r1c1="10"), kind="contingency", spec=None, countMethod=method
    )
    difference = answer["result"]["difference"]
    assert difference["before"]["method"] == difference["after"]["method"] == method
    [p] = facts(answer, "p")
    assert p["before"]["value"] == pytest.approx(before, rel=1e-9)
    assert p["after"]["value"] == pytest.approx(after, rel=1e-9)


def test_fisher_is_kept_for_a_two_by_two_table_only_as_in_the_chart(linked: Linked) -> None:
    """A third outcome: the chart offers Fisher's test no more, and draws the chi-square."""
    old = [["Outcome", "A", "B"], ["Yes", "9", "3"], ["No", "3", "9"]]
    new = [*old, ["Lost", "2", "2"]]
    answer = linked.grid(old, new, kind="contingency", spec=None, countMethod="fisher_exact")
    difference = answer["result"]["difference"]
    assert (difference["before"]["method"], difference["after"]["method"]) == (
        "fisher_exact",
        "chi_square",
    )
    assert difference["methodChanged"]
    [p] = facts(answer, "p")
    # scipy.stats.chi2_contingency([[9, 3], [3, 9], [2, 2]]).pvalue
    assert p["after"]["value"] == pytest.approx(0.04978706836786395, rel=1e-9)


def test_struck_values_of_a_chart_table_follow_their_cells(linked: Linked) -> None:
    old = TABLES["survival"]
    new = [old[0], ["9", "1", "B"], *old[1:]]
    answer = linked.grid(old, new, kind="survival", spec=None, table={"struck": [[2, 0]]})
    assert told(answer) == {"inserted"} and answer["next"]["struck"] == [[3, 0]]


def apply_long(linked: Linked, rows: list[list[str]], *excluded: int) -> dict[str, Any]:
    """The rows as a CSV file, applied with the values of these rows excluded."""
    research = linked.research
    text = "\n".join(",".join(row) for row in rows).encode()
    head = research.view()["revisionId"]
    form = {"plan": json.dumps(PLAN)} | ({"expectedRevision": head} if head else {})
    files = {"files": ("first.csv", text)}
    preview = research.send("POST", "/preview", data=form, files=files)
    plan = PLAN | {
        "exclusions": [
            {"observationId": preview["data"]["observations"][at]["id"], "reason": f"row {at}"}
            for at in excluded
        ]
    }
    preview = research.send("POST", "/preview", data=form | {"plan": json.dumps(plan)}, files=files)
    body = {"token": preview["token"], "expectedRevision": head}
    return dict(research.send("POST", "/apply", json=body))


def take_over(linked: Linked, answer: dict[str, Any], head: str) -> dict[str, Any]:
    new = answer["next"]
    preview = linked.research.send(
        "POST",
        "/preview",
        data={"plan": json.dumps(new["plan"]), "expectedRevision": head},
        files={"files": (new["name"], new["text"].encode())},
    )
    body = {"token": preview["token"], "expectedRevision": head}
    return dict(linked.research.send("POST", "/apply", json=body))


def test_files_are_matched_by_the_mapped_animals(linked: Linked) -> None:
    view = apply_long(linked, LONG, 1, 6)
    new = [["animal", "group", "reading"], *sorted(LONG[1:], key=lambda row: float(row[2]))]
    new.append(["m9", "KO", "7.4"])
    revision = view["revisionId"]
    plan = view["data"]["plan"]
    # Built once: a workbook holds the time it was written at.
    content = workbook(new)
    sent = linked.ask(content, plan=plan, revisionId=revision)
    assert sent.status_code == 200, sent.text
    answer = sent.json()
    assert told(answer) == {"reordered", "renamed", "added"}
    assert answer["changes"]["matchedBy"] == ["animal"]
    assert answer["changes"]["reordered"]["by"] == "reading"
    assert answer["exclusions"]["kept"] == 2
    assert answer["next"]["plan"]["mapping"]["value"] == "reading"
    [p] = facts(answer, "p")

    after = take_over(linked, answer, revision)
    out = {
        item["sampleLabel"]: item["exclusionReason"]
        for item in after["data"]["observations"]
        if item["exclusionReason"]
    }
    assert out == {"m2": "row 1", "m7": "row 6"}
    # The recorded source is the workbook, with the hash of the bytes that were read.
    workbook_of = after["data"]["plan"]["workbook"]
    assert (workbook_of["file"], workbook_of["sheet"]) == ("experiment.xlsx", "Data")
    assert workbook_of["sha256"] == hashlib.sha256(content).hexdigest()
    chart = linked.research.send(
        "POST", "/charts", json={"revisionId": after["revisionId"], "spec": SPEC}
    )
    assert chart["analysis"]["result"]["p"] == p["after"]["value"]


def test_files_that_are_not_applied_yet_are_compared_too(linked: Linked) -> None:
    text = "\n".join("\t".join(row) for row in LONG).encode()
    sent = linked.ask(
        workbook(edited(LONG, r1c2="6")), plan=PLAN, files=[("experiment.xlsx [Data].tsv", text)]
    )
    assert told(sent.json()) == {"cells"}


def test_the_grid_gives_its_workbook_back_and_a_template_does_not(linked: Linked) -> None:
    origin = {"file": "a.xlsx", "sheet": "Data", "headerRow": 2, "sha256": "0" * 64, "edited": True}
    view = linked.research.save("column", COLUMN, workbook=origin)
    assert linked.research.table(view["revisionId"])["workbook"] == origin
    chart = linked.research.chart(view["revisionId"])
    board = linked.research.send("POST", "/figure-boards", json=figure([chart["id"]], "A"))
    template = linked.research.send(
        "POST", "/templates", json={"boardId": board["id"], "name": "Again"}
    )
    file = linked.research.client.get(linked.research.url + f"/templates/{template['id']}")
    assert file.status_code == 200 and "a.xlsx" not in file.text and "0" * 64 not in file.text


def test_a_figure_is_drawn_again_as_a_draft_and_the_old_one_stays(linked: Linked) -> None:
    research = linked.research
    first = apply_long(linked, LONG, 1)["revisionId"]
    specs = [SPEC, SPEC | {"kind": "box_points", "title": "Boxes"}]
    charts = [
        research.send("POST", "/charts", json={"revisionId": first, "spec": spec})["id"]
        for spec in specs
    ]
    counts = research.send("POST", "/figure-sources/counts", json={"cells": TABLES["contingency"]})
    layout = figure([*charts, counts["id"]], "ABC", layout={"rows": 1, "cols": 3})
    board = research.send("POST", "/figure-boards", json=layout)
    stored = research.send("GET", f"/figure-boards/{board['id']}")
    svg = research.client.get(research.url + f"/figure-boards/{board['id']}/artifact/svg").content

    plan = research.view()["data"]["plan"]
    new = edited(LONG, r3c2="9.5")
    answer = linked.ask(workbook(new), plan=plan, revisionId=first).json()
    head = take_over(linked, answer, first)["revisionId"]
    body = {"figure": layout, "revisionId": head}
    redrawn = research.send("POST", "/figure-redraws", json=body)
    assert redrawn["redrawn"] == ["A", "B"]
    # A count panel is not drawn again, and it is not said to be of other data.
    kept = [(item["panels"], item["refusal"], item["redrawable"]) for item in redrawn["kept"]]
    assert kept == [(["C"], None, False)]
    drawn = [panel["layers"][0]["chartId"] for panel in redrawn["figure"]["panels"]]
    assert drawn[2] == counts["id"] and not {*drawn[:2]} & {*charts}
    listed = {item["id"]: item for item in research.send("GET", "/charts")["charts"]}
    assert all(listed[key]["revisionId"] == head for key in drawn[:2])
    # Asked again, the same charts are used.
    assert research.send("POST", "/figure-redraws", json=body)["figure"] == redrawn["figure"]

    assert research.send("GET", f"/figure-boards/{board['id']}") == stored
    same = research.client.get(research.url + f"/figure-boards/{board['id']}/artifact/svg").content
    assert same == svg
    assert len(research.send("GET", "/figure-boards")["boards"]) == 1


def test_a_figure_of_other_data_is_not_drawn_on_these(linked: Linked) -> None:
    research = linked.research
    first = apply_long(linked, LONG)["revisionId"]
    chart = research.send("POST", "/charts", json={"revisionId": first, "spec": SPEC})
    other = [LONG[0], *([f"x{at}", "WT" if at < 4 else "KO", str(at * 10)] for at in range(1, 8))]
    head = apply_long(linked, other)["revisionId"]
    body = {"figure": figure([chart["id"]], "A"), "revisionId": head}
    redrawn = research.send("POST", "/figure-redraws", json=body)
    assert redrawn["redrawn"] == [] and redrawn["kept"][0]["panels"] == ["A"]
    assert redrawn["kept"][0]["redrawable"]


def test_a_renamed_or_missing_sheet_and_a_damaged_file_say_so(linked: Linked) -> None:
    table = {"tableType": "column", "cells": COLUMN}
    gone = linked.ask(workbook(COLUMN, sheet="Run 2"), table=table)
    assert (gone.json()["code"], gone.json()["params"]) == (
        "workbook-sheet-gone",
        {"sheet": "Data"},
    )
    half = linked.ask(workbook(COLUMN)[:900], table=table)
    assert half.status_code == 422 and half.json()["code"] == "workbook-unreadable"
    # A value beside the table, or a column whose name was cleared: the cells are named.
    wide = [[*COLUMN[0]], *COLUMN[1:3], [*COLUMN[3], "99"]]
    beside = linked.ask(workbook(wide), table=table)
    assert (beside.json()["code"], beside.json()["params"]) == (
        "workbook-header-blank",
        {"cell": "C4", "header": "C1"},
    )
    unnamed = linked.ask(workbook([["WT", ""], *COLUMN[1:]]), table=table)
    assert (unnamed.json()["code"], unnamed.json()["params"]) == (
        "workbook-header-blank",
        {"cell": "B2", "header": "B1"},
    )
    below = linked.ask(workbook([["WT", ""], *COLUMN[1:]], above=2), table=table, headerRow=3)
    assert below.json()["params"] == {"cell": "B4", "header": "B3"}
    text = linked.ask(b"WT\n5.1,7.2\n", name="run.csv", table=table, sheet=None)
    assert (text.json()["code"], text.json()["params"]["row"]) == ("row-width", 2)


def test_text_files_are_read_too() -> None:
    read = read_version("run.csv", b"\nWT,KO\n1,2\n\n3,4\n", None, 1)
    assert (read.origin.header_row, read.origin.sheet) == (2, None)
    with pytest.raises(PreparationError) as refused:
        read_version("run.csv", b"\xff\xfe", None, 1)
    assert refused.value.code == "source-encoding"


def test_a_path_is_never_kept(linked: Linked, tmp_path: Path) -> None:
    path = FOLDER + r"\experiment.xlsx"
    table = {"tableType": "column", "cells": COLUMN}
    sent = linked.ask(workbook(edited(COLUMN, r1c1="9")), name=path, table=table)
    assert sent.status_code == 200 and "Secret folder" not in sent.text
    assert sent.json()["workbook"]["file"] == "experiment.xlsx"
    # Nor can one be written into a plan by hand.
    origin = {"file": path, "sheet": "Data", "headerRow": 1, "sha256": "0" * 64}
    refused = linked.research.client.post(
        linked.research.url + "/table", json=table | {"workbook": origin}
    )
    assert refused.status_code == 422
    kept = b"".join(file.read_bytes() for file in tmp_path.rglob("*") if file.is_file())
    assert b"Secret folder" not in kept


SHIFTED = [["WT", "KO"], ["5.1", "7.2"], ["4.8", "6.9"], ["5.5", "19.9"], ["5.0", "7.1"],
           ["4.6", "8.0"], ["5.2", "7.5"]]  # fmt: skip


def test_an_excluded_value_deleted_in_excel_does_not_exclude_its_neighbour(linked: Linked) -> None:
    """19.9 deleted with shift up: 7.1 moves into its cell and must not be excluded unasked."""
    new = [*SHIFTED[:3], ["5.5", "7.1"], ["5.0", "8.0"], ["4.6", "7.5"], ["5.2", ""]]
    answer = linked.grid(SHIFTED, new, excluded=((3, 1),))
    assert answer["exclusions"]["kept"] == 0 and answer["next"]["excluded"] == []
    [question] = answer["questions"]
    assert (question["value"], question["reason"]) == ("19.9", "spilled 3")
    assert [(o["row"], o["value"]) for o in question["options"]] == [(3, "7.1")]

    at = {"row": question["row"], "column": question["column"]}
    dropped = linked.grid(SHIFTED, new, ((3, 1),), answers=[at | {"to": None}])
    assert (dropped["exclusions"]["kept"], dropped["exclusions"]["placed"]) == (0, 0)
    assert dropped["exclusions"]["ended"] == 1 and dropped["exclusions"]["gone"]["total"] == 0
    assert dropped["next"]["excluded"] == []
    assert [(r["before"]["value"], r["after"]["value"]) for r in facts(dropped, "n")][1] == (5, 5)
    # Put on another value by the user, it is not said to stay with its own.
    chosen = linked.grid(SHIFTED, new, ((3, 1),), answers=[at | {"to": {"row": 3, "column": 1}}])
    assert (chosen["exclusions"]["kept"], chosen["exclusions"]["placed"]) == (0, 1)
    assert chosen["next"]["excluded"] == [{"row": 3, "column": 1, "reason": "spilled 3"}]


def direct(linked: Linked, cells: list[list[str]], spec: dict[str, Any]) -> dict[str, Any]:
    """The result of the same chart made by hand on the cells."""
    revision = linked.research.save("column", cells)["revisionId"]
    chart = linked.research.send("POST", "/charts", json={"revisionId": revision, "spec": spec})
    return dict(chart["analysis"]["result"])


def test_a_one_sided_test_keeps_its_direction(linked: Linked) -> None:
    spec = SPEC | {"test": {"method": "welch_t", "groups": ["KO", "WT"], "alternative": "greater"}}
    new = edited(COLUMN, r1c0="5.3")
    answer = linked.grid(COLUMN, new, spec=spec)
    [estimate], [p] = facts(answer, "estimate"), facts(answer, "p")
    assert estimate["before"]["value"] > 0 and estimate["after"]["value"] > 0
    result = direct(linked, new, spec)
    assert (estimate["after"]["value"], p["after"]["value"]) == (
        result["estimate"]["value"],
        result["p"],
    )
    assert p["after"]["value"] < 0.05


HET = ["Het", "9.1", "9.2", "9.3", "9.4", "9.5"]
THREE = [[*row, het] for row, het in zip(COLUMN, HET, strict=True)]


def test_a_lying_chart_still_lies_on_the_changed_data(linked: Linked) -> None:
    research = linked.research
    spec = SPEC | {"kind": "bar_points", "marks": {}, "orientation": "horizontal"}
    first = research.save("column", COLUMN)["revisionId"]
    chart = research.send("POST", "/charts", json={"revisionId": first, "spec": spec})
    new = edited(COLUMN, r1c0="5.3", r3c1="9.1")
    # The comparison is the one of the upright chart, and taking it over keeps the direction.
    asked = [spec, {**spec, "orientation": None}]
    lying, upright = (linked.grid(COLUMN, new, spec=one)["result"] for one in asked)
    assert lying == upright and lying["refusal"] is None
    head = research.save("column", new)["revisionId"]
    body = {"revisionId": head, "spec": chart["spec"]}
    again = research.send("POST", "/charts", json=body)
    [panel] = research.send("GET", f"/charts/{again['id']}/plan")["panels"]
    assert panel["orientation"] == "horizontal"
    [points] = [mark for mark in panel["marks"] if mark["kind"] == "points"][:1]
    assert 5.3 in points["y"] and 5.1 not in points["y"]
    [mark] = [note for note in panel["notes"] if note["kind"] == "bracket"]
    p = again["analysis"]["result"]["p"]
    assert p == direct(linked, new, SPEC)["p"] and mark["label"] == bracket_label(p, "p")


def test_two_chosen_of_three_groups_stay_chosen(linked: Linked) -> None:
    spec = SPEC | {"test": {"method": "welch_t", "groups": ["KO", "WT"]}}
    new = edited(THREE, r1c0="5.3")
    answer = linked.grid(THREE, new, spec=spec)
    assert answer["result"]["refusal"] is None
    [estimate] = facts(answer, "estimate")
    assert estimate["after"]["value"] == direct(linked, new, spec)["estimate"]["value"] > 0


def test_a_deleted_group_leaves_the_chosen_ones_or_says_it_is_gone(linked: Linked) -> None:
    spec = SPEC | {"test": {"method": "welch_t", "groups": ["KO", "WT"]}}
    without_het = [row[:2] for row in THREE]
    answer = linked.grid(THREE, without_het, spec=spec)
    [estimate] = facts(answer, "estimate")
    assert estimate["before"]["value"] == estimate["after"]["value"] > 0
    # A chosen group that is gone is not replaced by another one unsaid.
    without_wt = [row[1:] for row in THREE]
    answer = linked.grid(THREE, without_wt, spec=spec)
    assert answer["result"]["refusal"]["code"] == "stats-unknown-group"


@pytest.mark.parametrize("groups", [["KO", "WT"], ["WT", "KO"]])
def test_a_figure_redraw_keeps_the_groups_of_its_test(linked: Linked, groups: list[str]) -> None:
    research = linked.research
    for old in (COLUMN, THREE):
        spec = SPEC | {"test": {"method": "welch_t", "groups": groups}}
        first = research.save("column", old)["revisionId"]
        chart = research.send("POST", "/charts", json={"revisionId": first, "spec": spec})
        new = edited(old, r1c0="5.3")
        head = research.save("column", new)["revisionId"]
        body = {"figure": figure([chart["id"]], "A"), "revisionId": head}
        redrawn = research.send("POST", "/figure-redraws", json=body)
        assert redrawn["redrawn"] == ["A"], redrawn["kept"]
        [key] = [panel["layers"][0]["chartId"] for panel in redrawn["figure"]["panels"]]
        again = research.send("GET", f"/charts/{key}")["analysis"]["result"]
        assert again["estimate"]["value"] == direct(linked, new, spec)["estimate"]["value"]


@pytest.mark.parametrize("kind", ["column", "xy"])
def test_two_groups_saved_under_one_name_are_refused(linked: Linked, kind: str) -> None:
    old = COLUMN if kind == "column" else XY
    table = {"tableType": kind, "cells": old}
    refused = linked.ask(workbook([[*old[0][:-1], "WT"], *old[1:]]), table=table, spec=None)
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "workbook-same-name"


def test_a_file_name_too_long_is_refused(linked: Linked) -> None:
    table = {"tableType": "column", "cells": COLUMN}
    refused = linked.ask(workbook(COLUMN), name="x" * 300 + ".xlsx", table=table)
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "workbook-name-long"


SIGNALS = [["0", "1", "2", "3", "4"], ["5", "2", "3", "4", "6"], ["9", "3", "4", "6", "7"]]
LABELS = [["Time", "V", "V", "V", "V"], ["h", "mV", "mV", "mV", "mV"], ["", "5", "5", "10", "10"]]
READ = ["Time (h)", "5 (mV)", "5 (mV)", "10 (mV)", "10 (mV)"]
XY_SPEC = {"kind": "xy", "locale": "en"}


def confirmed() -> dict[str, Any]:
    """The link of a table whose label rows the user has said to be units and a comment."""
    labels = {"rows": LABELS, "roles": ["unit", "comment"], "names": READ}
    origin: dict[str, Any] = {
        "file": "experiment.xlsx",
        "sheet": "Data",
        "headerRow": 1,
        "sha256": "a" * 64,
    }
    return {"workbook": origin | {"labels": labels}}


def test_a_confirmed_reading_holds_for_the_next_version(linked: Linked) -> None:
    new = edited([*LABELS, *SIGNALS], r4c1="2.5")
    table = confirmed()
    answer = linked.grid([READ, *SIGNALS], new, (), "xy", 0, table=table, spec=XY_SPEC)
    # Only the cell has changed, and its line is that of the workbook.
    assert told(answer) == {"cells"}
    assert [item["line"] for item in answer["changes"]["cells"]["items"]] == [5]
    assert answer["next"]["cells"][0] == READ and answer["result"]["difference"]
    assert answer["workbook"]["labels"] == table["workbook"]["labels"]


def test_the_first_value_below_the_labels_can_change(linked: Linked) -> None:
    new = edited([*LABELS, *SIGNALS], r3c1="1.5")
    answer = linked.grid([READ, *SIGNALS], new, (), "xy", 0, table=confirmed(), spec=XY_SPEC)
    assert told(answer) == {"cells"} and answer["result"]["difference"]
    assert [item["line"] for item in answer["changes"]["cells"]["items"]] == [4]


def test_other_labels_are_asked_about_again_and_nothing_is_computed(linked: Linked) -> None:
    new = edited([*LABELS, *SIGNALS], r2c1="7")
    answer = linked.grid([READ, *SIGNALS], new, (), "xy", 0, table=confirmed(), spec=XY_SPEC)
    assert answer["result"] is None and "labels" not in answer["workbook"]
    # It can be taken over as it is; the grid then asks what the rows are.
    assert answer["next"]["cells"][:3] == new[:3]


def test_a_first_workbook_with_labels_can_be_taken_over(linked: Linked) -> None:
    answer = linked.grid([["A"]], [*LABELS, *SIGNALS], (), "column", 0, spec=XY_SPEC)
    assert answer["first"] and answer["next"]["cells"][:3] == LABELS
