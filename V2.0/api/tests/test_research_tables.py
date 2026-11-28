"""Tables pasted or typed in the research workspace become revisions like a TSV file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_research_chart_api import applied

from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import PASTED_NAME, TableRequest, read_pasted

# As a spreadsheet copies them: tabs, CRLF, merged block headers copied as blanks.
COLUMN = "Control\tTreated\r\n1.2\t2.3\r\n1.4\t2.1\r\n\t2.6\r\n"
GROUPED = "Time\tWT\t\t\tKO\tKO\tKO\r\n0 h\t1\t2\t3\t4\t5\t6\r\n24 h\t7\t8\t9\t10\t11\t\r\n"
XY = "Dose\tVehicle\tVehicle\tDrug\r\n0\t1\t1.5\t2\r\n2.5\t3\t\t4\r\n10\t5\t6\t7\r\n\t\t\t\r\n"


def read(table_type: str, text: str, **extra: Any) -> dict[str, Any]:
    return read_pasted(TableRequest.model_validate({"tableType": table_type, "text": text} | extra))


def table(table_type: str, text: str, **extra: Any) -> dict[str, Any]:
    result = read(table_type, text, **extra)
    assert result["refusal"] is None and result["cells"][0] == result["table"]["headers"]
    return dict(result["table"])


def prepared(read: dict[str, Any], name: str = PASTED_NAME, batch: str | None = None) -> Any:
    raw = parse_sources("project", [(name, read["text"].encode())], batch=batch)
    return prepare(raw, PreparationPlan.model_validate(read["plan"]))


def test_blank_or_repeated_headers_continue_the_block_to_their_left() -> None:
    read = table("grouped", GROUPED)
    assert read["headers"] == ["Time", "WT", "WT (2)", "WT (3)", "KO", "KO (2)", "KO (3)"]
    step = read["plan"]["steps"][0]
    assert [(block["label"], len(block["columns"])) for block in step["blocks"]] == [
        ("WT", 3),
        ("KO", 3),
    ]
    assert step["rowField"] == "Time" and read["plan"]["mapping"]["factorB"] == "Time"
    # The trailing blank row and the final line break are not part of the table.
    assert table("xy", XY)["rows"] == [
        ["0", "1", "1.5", "2"],
        ["2.5", "3", "", "4"],
        ["10", "5", "6", "7"],
    ]
    assert table("xy", "\tA\n1\t2\n")["headers"][0] == "X"
    typed = read_pasted(
        TableRequest.model_validate(
            {"tableType": "column", "cells": [["Control", "Treated", ""], ["1.2", "2.3", ""]]}
        )
    )
    assert typed["cells"] == [["Control", "Treated"], ["1.2", "2.3"]]
    assert typed["table"]["text"] == "Control\tTreated\n1.2\t2.3\n"


@pytest.mark.parametrize(
    ("text", "code", "params"),
    [
        ("\tTreated\n1\t2\n", "table-block-label", {}),
        ("WT\tKO\tWT\n1\t2\t3\n", "table-duplicate-block", {"block": "WT"}),
        # The blank continues WT as "WT (2)", which the next header also names.
        ("WT\t\tWT (2)\n1\t2\t3\n", "invalid-columns", {}),
        ("WT\n", "empty-input", {}),
        ('WT\n"1\n', "invalid-csv", {"file": PASTED_NAME}),
    ],
)
def test_tables_the_importer_could_not_read_are_refused(
    text: str, code: str, params: dict[str, Any]
) -> None:
    result = read("column", text)
    assert result["table"] is None
    assert (result["refusal"]["code"], result["refusal"]["params"]) == (code, params)
    # What was pasted stays, so it can be corrected in the grid.
    if code in {"table-block-label", "table-duplicate-block", "invalid-columns"}:
        assert result["cells"][0] == text.split("\n")[0].split("\t")


@pytest.mark.parametrize(
    ("table_type", "text", "code", "params"),
    [
        ("column", "WT\n1\nhigh\n", "table-invalid-number", {"row": 3, "column": "WT"}),
        ("xy", "Dose\tA\n0\t1\nlow\t2\n", "table-invalid-x", {"row": 3}),
        ("grouped", "Time\tWT\n0 h\t1\n\t2\n", "table-row-label", {"row": 3}),
    ],
)
def test_cells_that_are_not_numbers_are_refused_by_their_row_as_lineage_counts_it(
    table_type: str, text: str, code: str, params: dict[str, Any]
) -> None:
    with pytest.raises(PreparationError) as refused:
        prepared(table(table_type, text))
    assert (refused.value.code, refused.value.params) == (code, params)


def test_each_value_is_one_observation_traced_to_its_cell() -> None:
    read = table("grouped", GROUPED)
    result = prepared(read)
    observations = result["observations"]
    # The blank KO (3) cell at 24 h holds no observation.
    assert len(observations) == 11
    by_cell = {
        (item["lineage"][0]["row"], item["lineage"][0]["column"]): item for item in observations
    }
    first = by_cell[(2, "WT (2)")]
    assert (first["group"], first["factorB"], first["value"], first["reportedText"]) == (
        "WT",
        "0 h",
        2.0,
        "2",
    )
    assert first["experimentalUnit"] == first["sampleLabel"] == "WT 1.2"
    assert result["plan"]["analysisUnit"] == "experimental_unit"
    assert result["summary"]["independentUnits"] == 11
    samples = {item["label"]: item for item in result["samples"]}
    assert samples["KO 2.1"]["factorB"] == "24 h" and samples["KO 2.1"]["group"] == "KO"


def test_replicate_columns_are_units_technical_repeats_or_one_unit_per_column() -> None:
    repeats = prepared(table("column", "WT\tWT\n1\t1.2\n2\t2.4\n", replicates="technical_repeats"))
    assert [
        (item["experimentalUnit"], item["technicalRepeat"]) for item in repeats["observations"]
    ] == [
        ("WT 1", 1),
        ("WT 1", 2),
        ("WT 2", 1),
        ("WT 2", 2),
    ]
    assert repeats["summary"]["analysisN"] == 2
    assert repeats["summary"]["mean"] == pytest.approx(1.65)

    course = prepared(table("xy", XY, replicates="repeated_units", xUnit="mg/kg"))
    units = {item["experimentalUnit"] for item in course["observations"]}
    assert units == {"Vehicle 1", "Vehicle 2", "Drug 1"}
    assert course["summary"]["independentUnits"] == 3
    assert {
        item["sampleLabel"]
        for item in course["observations"]
        if item["experimentalUnit"] == "Drug 1"
    } == {
        "Drug 1 / 1",
        "Drug 1 / 2",
        "Drug 1 / 3",
    }
    assert course["plan"]["mapping"]["xUnit"] == "mg/kg"

    with pytest.raises(ValueError):
        TableRequest.model_validate(
            {"tableType": "column", "text": COLUMN, "replicates": "repeated_units"}
        )


def test_the_xy_table_keeps_a_numeric_x_for_every_observation() -> None:
    read = table("xy", XY)
    grid = [read["headers"], *read["rows"]]
    for item in prepared(read)["observations"]:
        cell = item["lineage"][0]
        row = grid[cell["row"] - 1]
        assert item["xValue"] == float(row[0])
        assert item["value"] == float(row[grid[0].index(cell["column"])])


def test_a_paste_and_the_same_tsv_file_give_the_same_revision() -> None:
    read = table("column", COLUMN)
    pasted = prepared(read, batch="Plate 3")
    filed = prepared(read, name="plate.tsv")
    for key in ("observations", "samples", "summary", "history", "plan", "columns"):
        assert pasted[key] == filed[key]
    assert [source["name"] for source in pasted["sources"]] == [PASTED_NAME]
    assert [source["name"] for source in filed["sources"]] == ["plate.tsv"]
    assert {source["sha256"] for source in pasted["sources"]} == {
        source["sha256"] for source in filed["sources"]
    }
    assert {row["cells"]["__labviz_batch"] for row in pasted["rows"]} == {"Plate 3"}
    assert {row["cells"]["__labviz_batch"] for row in filed["rows"]} == {"plate.tsv"}


@pytest.mark.parametrize(
    ("table_type", "text"), [("column", COLUMN), ("grouped", GROUPED), ("xy", XY)]
)
def test_each_table_type_goes_from_paste_to_revision_to_chart(
    table_type: str, text: str, tmp_path: Path
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        url = f"/api/v1/projects/{identifier}/research"
        read = client.post(url + "/table", json={"tableType": table_type, "text": text})
        assert read.status_code == 200, read.text
        body = read.json()["table"]
        preview = client.post(
            url + "/preview",
            data={"plan": json.dumps(body["plan"]), "batchLabel": "Pasted table"},
            files={"files": (body["name"], body["text"].encode(), "text/tab-separated-values")},
        )
        assert preview.status_code == 200, preview.text
        applied = client.post(url + "/apply", json={"token": preview.json()["token"]})
        assert applied.status_code == 200, applied.text
        view = applied.json()
        assert [source["name"] for source in view["data"]["sources"]] == [PASTED_NAME]

        chart = client.post(
            url + "/charts",
            json={"revisionId": view["revisionId"], "spec": {"kind": "grouped_strip"}},
        )
        assert chart.status_code == 200, chart.text
        grid = [body["headers"], *body["rows"]]
        rows = chart.json()["rows"]
        assert len(rows) == sum(
            bool(cell.strip())
            for row in body["rows"]
            for cell in (row if table_type == "column" else row[1:])
        )
        for row in rows:
            cell = row["lineage"][0]
            assert row["value"] == float(grid[cell["row"] - 1][grid[0].index(cell["column"])])

        # Reopened, the revision gives its table back to edit.
        saved = client.get(url + "/table", params={"revision": view["revisionId"]})
        assert saved.status_code == 200, saved.text
        assert saved.json()["table"] == {
            "tableType": table_type,
            "replicates": "experimental_units",
            "unit": "unspecified",
            "xUnit": "unspecified",
            "batchLabel": "Pasted table",
            "cells": grid,
        }
        stale = client.get(url + "/table", params={"revision": "0" * 32})
        assert stale.status_code == 409 and stale.json()["code"] == "research-conflict"

        refused = client.post(
            url + "/table",
            json={
                "tableType": table_type,
                "text": "\tA\n1\t2\n" if table_type == "column" else "T\t\n1\t2\n",
            },
        )
        assert refused.status_code == 200
        assert refused.json()["refusal"]["code"] == "table-block-label"


def test_a_revision_from_files_has_no_table_to_edit(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        revision = applied(client, identifier)
        saved = client.get(
            f"/api/v1/projects/{identifier}/research/table", params={"revision": revision}
        )
        assert saved.status_code == 200 and saved.json() == {"table": None}


@pytest.mark.parametrize(
    ("table_type", "text"), [("column", COLUMN), ("grouped", GROUPED), ("xy", XY)]
)
def test_a_canonical_table_read_again_is_the_same_table(table_type: str, text: str) -> None:
    # The grid shows the canonical cells, and a preview sends them back.
    first = read(table_type, text)
    again = read_pasted(
        TableRequest.model_validate({"tableType": table_type, "cells": first["cells"]})
    )
    assert again == first
