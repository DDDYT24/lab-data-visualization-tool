"""Rows of units and comments below the names: nothing is drawn before the user has said what they
are, whichever way the table came in."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from labviz_api.main import create_app
from labviz_api.research_preparation import parse_sources
from labviz_api.research_tables import TableRequest, read_pasted, saved_table
from labviz_api.table_labels import labels_in_files, read_labels

CURVES = [["0", "1", "2", "3", "4"], ["5", "2", "3", "4", "6"], ["9", "3", "4", "6", "7"]]
NAMES, UNITS = ["Time", "V", "V", "V", "V"], ["h", "mV", "mV", "mV", "mV"]
DOSES = ["", "5", "5", "10", "10"]


@pytest.mark.parametrize(
    ("header", "units", "comments", "names", "measure"),
    [
        # A dose is a number without the unit of what was measured (trial of 2.9, N1).
        (
            "Time|Signal|Signal|Signal|Signal",
            "h|mV|mV|mV|mV",
            "|5|5|10|10",
            "5|5|10|10",
            "Signal (mV)",
        ),
        (
            "Time|V|V|V|V",
            "h|a.u.|a.u.|a.u.|a.u.",
            "|0 h|1 h|4 h|8 h",
            "0 h|1 h|4 h|8 h",
            "V (a.u.)",
        ),
        ("Time|V|V|V|V", "", "|0,5|0,5|1,5|1,5", "0,5|0,5|1,5|1,5", "V"),
        ("Time||||", "h|mV|mV|mV|mV", "|5|5|10|10", "5|5|10|10", "mV"),
        # Neither the word for a mean nor the number of a repeat is what was measured.
        ("Time|Mean|SD|Mean|SD", "h|mV|mV|mV|mV", "|5|5|10|10", "5|SD|10|SD", "mV"),
        ("Time|rep1|rep2|rep1|rep2", "h|mV|mV|mV|mV", "|5|5|10|10", "5|5|10|10", "mV"),
        # Where the axis cannot say it, the unit stays with the long name.
        (
            "Time|WT|WT|KO|KO",
            "h|mV|mV|mV|mV",
            "|0|5|0|5",
            "WT (mV), 0|WT (mV), 5|KO (mV), 0|KO (mV), 5",
            None,
        ),
        (
            "Time|V|V|V|V",
            "h|mV|mV|%|%",
            "|5|10|5|10",
            "V (mV), 5|V (mV), 10|V (%), 5|V (%), 10",
            None,
        ),
        # Nothing but numbers would be taken for a row of values.
        (
            "1|V|V|V|V",
            "|mV|mV|mV|mV",
            "|5|5|10|10",
            "V (mV), 5|V (mV), 5|V (mV), 10|V (mV), 10",
            "V (mV)",
        ),
        # The labels do not say which are repeats, but all are in mV.
        (
            "Time|V|V|V|V",
            "h|mV|mV|mV|mV",
            "|rep1|rep2|rep1|rep2",
            "V (mV) rep1 [1]|V (mV) rep2 [2]|V (mV) rep1 [3]|V (mV) rep2 [4]",
            "V (mV)",
        ),
    ],
)
def test_the_unit_is_said_of_what_was_measured(
    header: str, units: str, comments: str, names: str, measure: str | None
) -> None:
    labels = [row.split("|") for row in (units, comments) if row]
    roles: list[Any] = [*(["unit"] if units else []), "comment", "data"]
    reading = read_labels([header.split("|"), *labels, *CURVES], roles)
    assert reading
    assert reading.names[1:] == names.split("|")
    assert reading.measure == measure
    # Names the user gives to the samples leave the axis as it is.
    own = read_labels([header.split("|"), *labels, *CURVES], roles, ["Time", "a", "a", "b", "b"])
    assert own and (own.names[1:], own.measure) == (["a", "a", "b", "b"], measure)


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
        "Characteristic|Control|Drug/Age|54|56/BMI|24.1|25.3/Weight|71|74/SBP|128|131",
        "|Control|Drug/Age|20|21/Weight|7|8/BMI|20|22",
        "Time|WT/0 h|1/|2",
        "Group|A|B/x|10|20/y|11|21",
        "Time|WT/0 h|1/2|2/4|3/6|4",
        "Parameter|A|B|C/pH|7.4|7.4|7.1/Nitrate|1.2|2.3|3.1/Oxygen|8.1|7.9|8.4",
        "ion|v/K|1/Na|2/K|3/Na|4",
        "Dose|Viability/vehicle|100/vehicle|98/1|90/1|91/10|60/10|58",
        "Dose|WT|KO/control|1.2|1.3/1|2|2.1/3|4|5/10|6|7",
        "Time|A|B/baseline|10|11/1|12|13/2|14|15",
        "Mouse|Weight|Tumour/m1|20|failed/m2|21|5/m3|22|6/m4|21|7",
    ],
)
def test_an_ordinary_table_has_no_step_more(text: str) -> None:
    cells = [line.split("|") for line in text.split("/")]
    assert read_labels(cells) is None
    assert refusal(cells) != "table-labels-open"


@pytest.mark.parametrize(
    ("text", "roles"),
    [
        ("Control|Drug/%|%/50|60/51|62/52|63/54|66", ["unit", "data"]),
        ("Dose|WT|KO/|%|%/1|60|3/2|50|4/3|40|5", ["unit", "data"]),
        ("Time|A|B/h|mV|mV/0,5|1,1|1,2/1,5|2,1|2,2/2,5|3,1|3,2/3,5|3,3|3,4", ["unit", "data"]),
        ("Day|A|B/|10^6|10^6/1|2|3/2|3|4/3|4|5", ["comment", "data"]),
        # A row of numbers with a name of its own can be either: the user has to say it.
        ("Dose|WT|KO/lowest|1.2|1.3/1|2|2.1/3|4|5/10|6|7", [None, "data"]),
        ("Strain|A|A|B|B/Dose|5|5|10|10/s1|1|2|3|4/s2|2|3|4|5", [None, "data"]),
        ("Time|V|V|V|V/Mouse|1|2|3|4/0|1|2|3|4/5|2|3|4|5/9|3|4|5|6", [None, "data"]),
        ("Time|V|V|V|V/#|5|5|10|10/0|1|2|3|4/5|2|3|4|5/9|3|4|5|6", [None, "data"]),
        ("Strain|A|B/Time|5|10/s1|1|2/s2|2|3/s3|3|4", [None, "data"]),
        ("Strain|A|A|B|B/Rep|1|2|1|2/s1|1|2|3|4/s2|2|3|4|5", [None, "data"]),
    ],
)
def test_what_such_rows_are_taken_for(text: str, roles: list[str | None]) -> None:
    cells = [line.split("|") for line in text.split("/")]
    reading = read_labels(cells)
    assert reading and reading.roles == roles
    assert refusal(cells) == "table-labels-open"
    # Data keep their row, whatever was taken out.
    kept = [cells[at] for at, role in enumerate(reading.roles, 1) if role in ("data", None)]
    assert cells[len(reading.roles)] in kept


def test_a_row_said_to_be_data_is_known_when_its_signs_are_gone() -> None:
    cells = [["Control", "Drug"], ["", "0,5"], ["1,1", "1,2"], ["2,1", "2,2"], ["3,1", "3,3"]]
    assert refusal(cells, decimal_sign=",") == "table-labels-open"
    plain = [[cell.replace(",", ".") for cell in row] for row in cells]
    assert refusal(plain, data_rows=[cells[1]]) != "table-labels-open"


def test_two_files_of_one_name_are_each_looked_at() -> None:
    plain = "time,V\n" + "\n".join(f"{at},{at}.5" for at in range(5))
    labelled = "time,V\n,50\n" + "\n".join(f"{at},{at}.1" for at in range(1, 6))
    raw = parse_sources("p", [("a.csv", plain.encode()), ("a.csv", labelled.encode())])
    assert labels_in_files(raw, None) == [{"file": "a.csv", "rows": [["", "50"]]}]
    assert labels_in_files(raw, [["", "50"]]) == []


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
