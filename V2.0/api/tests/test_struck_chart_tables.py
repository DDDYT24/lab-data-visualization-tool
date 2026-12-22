"""Struck survival and count values: the result without them, or a refusal; never their use."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_prism_files import only_table, xml
from test_research_api import project, settings, unlock

from labviz_api.main import create_app
from labviz_api.prism_files import read_prism
from labviz_api.refusals import PreparationError
from labviz_api.research_count_chart import CountChartRequest, count_chart, count_source
from labviz_api.research_survival_chart import SurvivalChartRequest, survival_chart
from labviz_api.research_tables import TableRequest, read_pasted

SUBJECTS = [
    ["time", "event", "group"],
    ["3", "1", "A"],
    ["5", "0", "A"],
    ["8", "1", "A"],
    ["2", "1", "B"],
    ["6", "1", "B"],
    ["9", "0", "B"],
]
COUNTS = [
    ["", "Control", "Low", "High"],
    ["Better", "12", "20", "31"],
    ["Same", "9", "8", "7"],
    ["Worse", "14", "6", "3"],
]
#: A subject is struck by any of its values: its time, its event or its group.
STRUCK_SUBJECTS = [[2, 1], [4, 0], [6, 2]]


def survival(cells: list[list[str]], struck: list[list[int]] | None = None) -> dict[str, Any]:
    return survival_chart(
        SurvivalChartRequest(table_type="survival", cells=cells, struck=struck or [])
    )


def counts(cells: list[list[str]], struck: list[list[int]] | None = None) -> dict[str, Any]:
    return count_chart(CountChartRequest(cells=cells, struck=struck or []))


def refusal(call: Any, *arguments: Any) -> tuple[str, dict[str, Any]]:
    with pytest.raises(PreparationError) as refused:
        call(*arguments)
    return refused.value.code, refused.value.params


def test_a_struck_subject_is_not_in_the_result() -> None:
    absent = [row for at, row in enumerate(SUBJECTS) if at not in (2, 4, 6)]
    chart = survival(SUBJECTS, STRUCK_SUBJECTS)
    # The whole answer: curves, number at risk, medians, log-rank test and plan hash.
    assert chart == survival(absent)
    assert chart != survival(SUBJECTS)
    assert [curve["atRisk"][0] for curve in chart["analysis"]["curves"]] == [2, 1]


def test_a_group_whose_every_subject_is_struck_is_gone() -> None:
    chart = survival(SUBJECTS, [[4, 1], [5, 1], [6, 1]])
    assert chart == survival(SUBJECTS[:4])
    assert chart["logRank"] is None


def test_refusals_name_the_row_of_the_grid() -> None:
    # What is wrong in a struck subject does not matter; what is wrong in another one does.
    odd = [*SUBJECTS[:2], ["n/a", "1", "A"], *SUBJECTS[3:5], ["6", "2", "B"], SUBJECTS[6]]
    assert refusal(survival, odd, [[2, 1]]) == ("survival-event", {"row": 6})
    assert refusal(survival, SUBJECTS, [[row, 1] for row in range(1, 7)]) == ("empty-input", {})
    without_events = [[row, 1] for row in (1, 3, 4, 5)]
    assert refusal(survival, SUBJECTS, without_events) == ("survival-no-events", {})


@pytest.mark.parametrize(
    ("struck", "absent"),
    [
        ([[1, 2], [2, 2], [3, 2]], [[row[0], row[1], row[3]] for row in COUNTS]),
        ([[2, 1], [2, 2], [2, 3]], [COUNTS[0], COUNTS[1], COUNTS[3]]),
        (
            [[1, 3], [2, 3], [3, 3], [2, 1], [2, 2]],
            [COUNTS[0][:3], COUNTS[1][:3], COUNTS[3][:3]],
        ),
    ],
    ids=["group", "outcome", "both"],
)
def test_a_wholly_struck_group_or_outcome_is_not_in_the_result(
    struck: list[list[int]], absent: list[list[str]]
) -> None:
    chart = counts(COUNTS, struck)
    assert chart == counts(absent)
    assert chart != counts(COUNTS)


@pytest.mark.parametrize("struck", [[[1, 2]], [[1, 2], [2, 2], [3, 1]]])
def test_a_single_struck_count_refuses_the_table(struck: list[list[int]]) -> None:
    expected = {"group": "Low", "outcome": "Better"}
    assert refusal(counts, COUNTS, struck) == ("contingency-struck", expected)
    read = read_pasted(TableRequest(table_type="contingency", cells=COUNTS, struck=struck))
    # The grid still shows the table, to be corrected there.
    assert (read["table"], read["cells"]) == (None, COUNTS)
    assert read["refusal"]["code"] == "contingency-struck"


def test_too_little_left_is_refused_as_such() -> None:
    only_control = [[row, column] for row in (1, 2, 3) for column in (2, 3)]
    assert refusal(counts, COUNTS, only_control)[0] == "contingency-shape"
    everything = [[row, column] for row in (1, 2, 3) for column in (1, 2, 3)]
    assert refusal(counts, COUNTS, everything)[0] == "contingency-empty"


def test_marks_on_labels_blanks_and_cells_that_are_not_there_change_nothing() -> None:
    marks = [[0, 1], [1, 0], [40, 1], [1, 40], [-1, -1]]
    assert counts(COUNTS, marks) == counts(COUNTS)
    # A subject's blank value was never one that is struck out: it is refused as before.
    blank = [*SUBJECTS[:2], ["", "1", "A"], *SUBJECTS[3:]]
    assert refusal(survival, blank, [[2, 0]]) == ("survival-time", {"row": 3})


def test_a_figure_keeps_what_was_struck_and_older_ones_stay_as_they_were() -> None:
    struck = [[2, 1], [2, 2], [2, 3]]
    source = count_source(CountChartRequest(cells=COUNTS, struck=struck))
    absent = count_source(CountChartRequest(cells=[COUNTS[0], COUNTS[1], COUNTS[3]]))
    assert source["resultSha256"] == absent["resultSha256"]
    assert source["observations"] == absent["observations"] == 86
    request = source["countChart"]["request"]
    assert request["struck"] == struck
    # What reproduces a figure reads the stored request.
    again = count_source(CountChartRequest.model_validate(request))
    assert again == source
    assert "struck" not in absent["countChart"]["request"]


def test_a_prism_subject_struck_by_its_time_or_event_is_as_if_blank() -> None:
    def file(out: str, times: str) -> bytes:
        return xml(
            f"""<Table TableType="Survival"><Title>T</Title>
            <XColumn><Subcolumn>{times}</Subcolumn></XColumn>
            <YColumn><Title>A</Title><Subcolumn><d>1</d>{out}<d>1</d></Subcolumn></YColumn>
            <YColumn><Title>B</Title><Subcolumn><d/><d/><d/><d>1</d><d>1</d></Subcolumn></YColumn>
            </Table>"""
        )

    kept = "<d>5</d><d>6</d><d>7</d><d>4</d>"
    (struck,) = read_prism("a.pzfx", file('<d Excluded="1">1</d>', kept + '<d Excluded="1">9</d>'))[
        "tables"
    ]
    (blank,) = read_prism("a.pzfx", file("<d/>", kept))["tables"]
    absent = [row for row in blank["cells"] if row[0]]
    assert len(struck["struck"]) == 2
    assert survival(struck["cells"], struck["struck"]) == survival(absent)


@pytest.mark.parametrize(
    ("kind", "cells", "struck"),
    [
        ("survival", SUBJECTS, [[2, 1], [4, 0]]),
        ("contingency", [["Outcome", *COUNTS[0][1:]], *COUNTS[1:]], [[1, 2], [2, 2], [3, 2]]),
    ],
)
def test_a_saved_table_keeps_its_struck_values_struck(
    tmp_path: Path, kind: str, cells: list[list[str]], struck: list[list[int]]
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research"

        def save(marks: list[list[int]]) -> dict[str, Any]:
            body = {"tableType": kind, "cells": cells, "struck": marks}
            source = client.post(url + "/table", json=body).json()["source"]
            form = {"plan": json.dumps(source["plan"])}
            if head := client.get(url).json()["revisionId"]:
                form["expectedRevision"] = head
            preview = client.post(
                url + "/preview",
                data=form,
                files={"files": (source["name"], source["text"].encode())},
            )
            assert preview.status_code == 200, preview.text
            view = client.post(
                url + "/apply",
                json={"token": preview.json()["token"], "expectedRevision": head},
            ).json()
            saved = client.get(url + "/table", params={"revision": view["revisionId"]}).json()
            return {"plan": view["data"]["plan"], "table": saved["table"]}

        saved = save(struck)
        assert saved["table"]["cells"] == cells
        assert saved["table"]["struck"] == struck
        without = save([])
        assert "struck" not in without["table"]
        assert "struck" not in without["plan"]["steps"][0]

        style: dict[str, Any] = {"tableType": kind} if kind == "survival" else {}
        chart = client.post(url + "/table/chart", json={"cells": cells, "struck": struck} | style)
        assert chart.status_code == 200, chart.text
        whole = client.post(url + "/table/chart", json={"cells": cells} | style).json()
        assert chart.json()["plan"]["planHash"] != whole["plan"]["planHash"]


def test_a_measurement_table_opened_as_counts_brings_its_struck_values() -> None:
    table = only_table("struck_grouped.pzfx")
    read = read_pasted(
        TableRequest(table_type="contingency", cells=table["cells"], struck=table["struck"])
    )
    assert read["table"] is None and read["refusal"] is not None
