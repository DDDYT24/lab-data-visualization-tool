"""Rows of units and comments below the names: nothing is drawn before the user has said what they
are, whichever way the table came in."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from labviz_api.main import create_app
from labviz_api.research_tables import TableRequest, read_pasted, saved_table
from labviz_api.table_labels import read_labels

CURVES = [["0", "1", "2", "3", "4"], ["5", "2", "3", "4", "6"], ["9", "3", "4", "6", "7"]]
NAMES, UNITS = ["Time", "V", "V", "V", "V"], ["h", "mV", "mV", "mV", "mV"]
DOSES = ["", "5", "5", "10", "10"]


def refusal(cells: list[list[str]], **more: Any) -> str | None:
    read = read_pasted(TableRequest(table_type="xy", cells=cells, **more))
    return str(read["refusal"]["code"]) if read["refusal"] else None


@pytest.mark.parametrize(
    "rows",
    [
        [UNITS],
        [DOSES],
        [UNITS, DOSES],
        [["", "a", "a", "b", "b"]],
        [["Conc", *DOSES[1:]]],
        # Blank rows among them hide nothing.
        [["", "", "", "", ""], DOSES],
    ],
)
def test_rows_that_may_be_labels_are_asked_about(rows: list[list[str]]) -> None:
    cells = [NAMES, *rows, *CURVES]
    assert refusal(cells) == "table-labels-open"
    assert refusal(cells, data_rows=rows) is None
    # What was said holds for these cells only.
    changed = [[*row[:-1], "11"] for row in rows]
    assert refusal([NAMES, *changed, *CURVES], data_rows=rows) == "table-labels-open"


@pytest.mark.parametrize(
    "text",
    [
        "Time|A|B/0|1|2/1|2|3/2|3|4",
        "Control|Drug/1|2/2|3/3|4/|5",
        "Control|Drug/1|2/|3/3|4",
        "Strain|A|B/WT|1|2/KO|2|3",
        "group|value/a|1/b|2/a|3/b|4",
        "id|arm|weight/1|a|2/2|b|3/3|a|4",
        "A|B/1,5|2,5/3,1|4,2/2,2|1,9",
        "A|B/5%|6%/7%|8%/9%|1%",
        "A|B/1.2|high/2|3/3|4",
        "A|B/|/|",
    ],
)
def test_an_ordinary_table_has_no_step_more(text: str) -> None:
    cells = [line.split("|") for line in text.split("/")]
    assert read_labels(cells) is None
    assert refusal(cells) != "table-labels-open"


def test_the_user_says_what_the_rows_are_and_how_the_columns_are_named() -> None:
    cells = [NAMES, UNITS, ["0", "5", "5", "10", "10"], *CURVES]
    guess = read_labels(cells)
    # A row of numbers with a number first cannot be told from data; it is shown.
    assert guess and guess.roles == ["unit", "data"] and guess.groups == [("V (mV)", [1, 2, 3, 4])]
    said = read_labels(cells, ["unit", "comment"])
    assert said and [at for _, at in said.groups] == [[1, 2], [3, 4]]
    named = read_labels(cells, ["unit", "comment"], ["Time", "a", "b", "c", "d"])
    assert named and [label for label, _ in named.groups] == ["a", "b", "c", "d"]


def test_columns_that_the_labels_do_not_tell_apart_are_not_joined() -> None:
    reading = read_labels([NAMES, UNITS, ["", "rep1", "rep2", "rep1", "rep2"], *CURVES])
    assert reading and not reading.clear
    assert [at for _, at in reading.groups] == [[1], [2], [3], [4]]


def test_what_the_user_said_is_saved_with_the_table() -> None:
    request = TableRequest(table_type="xy", cells=[NAMES, DOSES, *CURVES], data_rows=[DOSES])
    plan = read_pasted(request)["table"]["plan"]
    assert plan["dataRows"] == [DOSES]
    assert (
        "dataRows"
        not in read_pasted(TableRequest(table_type="xy", cells=[NAMES, *CURVES]))["table"]["plan"]
    )
    raw = {
        "sources": [{"name": "pasted-table.tsv"}],
        "columns": [],
        "rows": [{"id": "a", "cells": {"__labviz_batch": ""}}],
    }
    saved = saved_table(raw, plan)
    assert saved and saved["dataRows"] == [DOSES]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("LABVIZ_DATABASE_PATH", str(tmp_path / "labviz.db"))
    monkeypatch.setenv("LABVIZ_OBJECT_STORAGE_ROOT", str(tmp_path / "objects"))
    with TestClient(create_app()) as client:
        made = client.post("/api/v1/projects/table", json={"locale": "en", "table": None})
        yield client, f"/api/v1/projects/{made.json()['projectId']}/research"


def test_no_route_draws_or_saves_such_a_table(project: Any) -> None:
    client, base = project
    table = {"tableType": "xy", "cells": [NAMES, DOSES, *CURVES]}
    made = client.post("/api/v1/projects/table", json={"locale": "en", "table": table})
    drawn = client.post(
        f"{base}/chart-drafts?session={'a' * 32}&sequence=1",
        json={"spec": {"locale": "en", "kind": "xy"}, "table": table},
    )
    assert made.status_code == 422 and made.json()["code"] == "table-labels-open"
    assert drawn.json()["refusal"]["code"] == "table-labels-open" and drawn.json()["data"] is None
    asked = client.post(f"{base}/table/proposal", json={"cells": table["cells"]}).json()
    assert asked["labels"]["roles"] == ["comment", "data"]
    # Said to be data, it is not asked about; asked for, it is.
    told = {"cells": table["cells"], "dataRows": [DOSES]}
    assert "labels" not in client.post(f"{base}/table/proposal", json=told).json()


def test_a_file_with_such_rows_is_read_as_a_table_or_said_to_be_data(project: Any) -> None:
    client, base = project
    text = "id,arm,weight\n,,5\n" + "\n".join(f"{i},{'ab'[i % 2]},{i}.5" for i in range(12))
    files = {"files": ("a.csv", text)}
    found = client.post(f"{base}/inspect", files=files).json()
    assert found["labelled"] == [{"file": "a.csv", "rows": [["", "", "5"]]}]
    assert found["cells"][:2] == [["id", "arm", "weight"], ["", "", "5"]]
    plan: dict[str, Any] = {"mapping": {"value": "weight", "group": "arm"}}

    def preview() -> Any:
        return client.post(f"{base}/preview", files=files, data={"plan": json.dumps(plan)})

    assert preview().json()["code"] == "table-labels-open"
    plan["dataRows"] = found["labelled"][0]["rows"]
    assert preview().status_code == 200
