"""Tables pasted or typed in the research workspace become revisions like a TSV file."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_research_chart_api import applied

from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_reuse import map_plan
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.table_rules import LINE_BREAK, PASTED_NAME

# As a spreadsheet copies them: tabs, CRLF, merged block headers copied as blanks. The grid
# splits a paste into cells, as these tests do.
COLUMN = "Control\tTreated\r\n1.2\t2.3\r\n1.4\t2.1\r\n\t2.6\r\n"
GROUPED = "Time\tWT\t\t\tKO\tKO\tKO\r\n0 h\t1\t2\t3\t4\t5\t6\r\n24 h\t7\t8\t9\t10\t11\t\r\n"
XY = "Dose\tVehicle\tVehicle\tDrug\r\n0\t1\t1.5\t2\r\n2.5\t3\t\t4\r\n10\t5\t6\t7\r\n\t\t\t\r\n"


def cells(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text, newline=""), delimiter="\t"))


def read(table_type: str, text: str, **extra: Any) -> dict[str, Any]:
    request = {"tableType": table_type, "cells": cells(text)} | extra
    return read_pasted(TableRequest.model_validate(request))


def table(table_type: str, text: str, **extra: Any) -> dict[str, Any]:
    result = read(table_type, text, **extra)
    assert result["refusal"] is None
    return dict(result["table"]) | {"cells": result["cells"]}


def prepared(read: dict[str, Any], name: str = PASTED_NAME, batch: str | None = None) -> Any:
    raw = parse_sources("project", [(name, read["text"].encode())], batch=batch)
    return prepare(raw, PreparationPlan.model_validate(read["plan"]))


@pytest.mark.parametrize("kind", ["column", "grouped", "xy", "contingency"])
def test_numeric_first_row_is_kept_as_header_with_notice(kind: str) -> None:
    result = read(kind, "-1\t2e1\t.5\n1\t4\t7\n2\t3\t8\n")
    assert result["refusal"] is None and result["table"] is not None
    assert result["cells"] == [["-1", "2e1", ".5"], ["1", "4", "7"], ["2", "3", "8"]]
    assert result.get("notice") == "numericHeader"
    assert read(kind, "Label\t2e1\t.5\n1\t4\t7\n2\t3\t8\n").get("notice") is None


def test_blank_or_repeated_headers_continue_the_block_to_their_left() -> None:
    read = table("grouped", GROUPED)
    assert read["cells"][0] == ["Time", "WT", "WT (2)", "WT (3)", "KO", "KO (2)", "KO (3)"]
    step = read["plan"]["steps"][0]
    assert [(block["label"], len(block["columns"])) for block in step["blocks"]] == [
        ("WT", 3),
        ("KO", 3),
    ]
    assert step["rowField"] == "Time" and read["plan"]["mapping"]["factorB"] == "Time"
    # The trailing blank row and the final line break are not part of the table.
    assert table("xy", XY)["cells"][1:] == [
        ["0", "1", "1.5", "2"],
        ["2.5", "3", "", "4"],
        ["10", "5", "6", "7"],
    ]
    assert table("xy", "\tA\n1\t2\n")["cells"][0][0] == "X"
    # The browser names a blank row header in the user's language.
    assert table("xy", "\tA\n1\t2\n", rowHeader="剂量")["cells"][0][0] == "剂量"
    typed = read_pasted(
        TableRequest.model_validate(
            {"tableType": "column", "cells": [["Control", "Treated", ""], ["1.2", "2.3", ""]]}
        )
    )
    assert typed["cells"] == [["Control", "Treated"], ["1.2", "2.3"]]
    assert typed["table"]["text"] == "Control\tTreated\n1.2\t2.3\n"


def test_wide_pastes_refuse_before_normalizing_and_ignore_blank_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from labviz_api import research_tables

    normalize = Mock(wraps=LINE_BREAK)
    monkeypatch.setattr(research_tables, "LINE_BREAK", normalize)
    dense = read_pasted(TableRequest(table_type="column", cells=[["A"], ["1"] * 500]))
    assert dense["refusal"]["code"] == "column-limit"
    normalize.sub.assert_not_called()
    assert "128 columns" in dense["refusal"]["message"]

    padded = read_pasted(TableRequest(table_type="column", cells=[["A"], ["1"] + [" \r\n"] * 499]))
    assert padded["refusal"] is None
    assert padded["cells"] == [["A"], ["1"]]
    assert normalize.sub.call_count == 2


@pytest.mark.parametrize(
    ("text", "code", "params"),
    [
        ("\tTreated\n1\t2\n", "table-block-label", {}),
        ("WT\tKO\tWT\n1\t2\t3\n", "table-duplicate-block", {"block": "WT"}),
        # The blank continues WT as "WT (2)", which the next header also names.
        ("WT\t\tWT (2)\n1\t2\t3\n", "invalid-columns", {}),
        ("WT\n", "empty-input", {}),
        ("W" * 256 + "\n1\n", "table-header-length", {}),
    ],
)
def test_tables_the_importer_could_not_read_are_refused(
    text: str, code: str, params: dict[str, Any]
) -> None:
    result = read("column", text)
    assert result["table"] is None
    assert (result["refusal"]["code"], result["refusal"]["params"]) == (code, params)
    # What was pasted stays, so it can be corrected in the grid.
    assert result["cells"][0] == text.split("\n")[0].split("\t")


@pytest.mark.parametrize(
    ("table_type", "text", "code", "params"),
    [
        ("column", "WT\n1\nhigh\n", "table-invalid-number", {"row": 3, "column": "WT"}),
        ("xy", "Dose\tA\n0\t1\nlow\t2\n", "table-invalid-x", {"row": 3}),
        ("column", "WT\n1\n1_5\n", "table-invalid-number", {"row": 3, "column": "WT"}),
        ("xy", "Dose\tA\n0\t1\n1_5\t2\n", "table-invalid-x", {"row": 3}),
        ("grouped", "Time\tWT\n0 h\t1\n\t2\n", "table-row-label", {"row": 3}),
    ],
)
def test_cells_that_are_not_numbers_are_refused_by_their_row_as_lineage_counts_it(
    table_type: str, text: str, code: str, params: dict[str, Any]
) -> None:
    with pytest.raises(PreparationError) as refused:
        prepared(table(table_type, text))
    assert (refused.value.code, refused.value.params) == (code, params)


def test_a_unit_followed_across_rows_is_measured_once_at_each_level() -> None:
    for table_type, text, level in (
        ("grouped", "Time\tA\n0 h\t1\n0 h\t2\n", "0 h"),
        ("xy", "Dose\tA\n1\t1\n1.0\t2\n", "1.0"),
    ):
        with pytest.raises(PreparationError) as refused:
            prepared(table(table_type, text, replicates="repeated_units"))
        assert (refused.value.code, refused.value.params) == (
            "table-repeated-level",
            {"file": PASTED_NAME, "files": 1, "row": 3, "level": level},
        )
    # Separate units may share a level.
    prepared(table("grouped", "Time\tA\n0 h\t1\n0 h\t2\n"))


def test_a_level_repeated_in_a_second_stacked_file_names_that_file() -> None:
    read = table("grouped", "Time\tA\n0 h\t1\n1 h\t2\n", replicates="repeated_units")
    files = [("day 1.tsv", read["text"].encode()), ("day 2.tsv", b"Time\tA\n2 h\t1\n1 h\t3\n")]
    with pytest.raises(PreparationError) as refused:
        prepare(parse_sources("project", files), PreparationPlan.model_validate(read["plan"]))
    assert refused.value.params == {"file": "day 2.tsv", "files": 2, "row": 3, "level": "1 h"}
    assert str(refused.value).startswith("day 2.tsv, row 3: ")


def test_a_line_break_in_a_cell_keeps_the_rows_on_their_lines() -> None:
    read = read_pasted(
        TableRequest.model_validate(
            {"tableType": "column", "cells": [["WT"], ["1"], ["2\r\nhigh"], ["3"]]}
        )
    )
    assert read["cells"] == [["WT"], ["1"], ["2 high"], ["3"]]
    with pytest.raises(PreparationError) as refused:
        prepared(read["table"])
    assert refused.value.params == {"row": 3, "column": "WT"}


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
            {"tableType": "column", "cells": cells(COLUMN), "replicates": "repeated_units"}
        )


def test_the_xy_table_keeps_a_numeric_x_for_every_observation() -> None:
    read = table("xy", XY)
    grid = read["cells"]
    for item in prepared(read)["observations"]:
        cell = item["lineage"][0]
        row = grid[cell["row"] - 1]
        assert item["xValue"] == float(row[0])
        assert item["value"] == float(row[grid[0].index(cell["column"])])


def test_a_paste_and_the_same_tsv_file_give_the_same_revision() -> None:
    read = table("column", COLUMN)
    pasted = prepared(read, batch="Plate 3")
    filed = prepared(read, name="plate.tsv")
    for key in ("samples", "summary", "history", "plan", "columns"):
        assert pasted[key] == filed[key]

    def unbatched(result: dict[str, Any]) -> list[dict[str, Any]]:
        return [{**item, "batch": None} for item in result["observations"]]

    assert unbatched(pasted) == unbatched(filed)
    assert [source["name"] for source in pasted["sources"]] == [PASTED_NAME]
    assert [source["name"] for source in filed["sources"]] == ["plate.tsv"]
    assert {source["sha256"] for source in pasted["sources"]} == {
        source["sha256"] for source in filed["sources"]
    }
    # The batch label reaches every observation.
    assert {item["batch"] for item in pasted["observations"]} == {"Plate 3"}
    assert {item["batch"] for item in filed["observations"]} == {"plate.tsv"}


def test_a_template_follows_the_table_to_renamed_columns() -> None:
    read = table("xy", XY, xUnit="h")
    keep = {"kind": "filter", "field": "group", "values": ["Vehicle", "Drug"], "keep": True}
    plan = PreparationPlan.model_validate(read["plan"] | {"steps": [*read["plan"]["steps"], keep]})
    renamed = {"Dose": "Hour", "Vehicle": "Saline", "Vehicle (2)": "Saline (2)", "h": "hours"}
    mapped = map_plan(plan, renamed)
    step = mapped.model_dump()["steps"][0]
    # A filter on the table's groups keeps them under their new names.
    assert mapped.model_dump()["steps"][1]["values"] == ["Saline", "Drug"]
    assert step["rowField"] == "Hour"
    assert [(block["label"], block["columns"]) for block in step["blocks"]] == [
        ("Saline", ["Saline", "Saline (2)"]),
        ("Drug", ["Drug"]),
    ]
    # A unit is a value, not a column.
    assert (mapped.mapping.x, mapped.mapping.x_unit) == ("Hour", "h")
    text = "Hour\tSaline\tSaline (2)\tDrug\n0\t1\t1.5\t2\n"
    raw = parse_sources("project", [("new.tsv", text.encode())])
    assert {item["group"] for item in prepare(raw, mapped)["observations"]} == {"Saline", "Drug"}

    # A column the table does not read is refused, not dropped.
    extra = "Hour\tSaline\tSaline (2)\tSaline (3)\tDrug\n0\t1\t1.5\t1.7\t2\n"
    raw = parse_sources("project", [("new.tsv", extra.encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, mapped)
    assert (refused.value.code, refused.value.params) == (
        "table-unread-column",
        {"column": "Saline (3)"},
    )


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
        read = client.post(url + "/table", json={"tableType": table_type, "cells": cells(text)})
        assert read.status_code == 200, read.text
        grid = read.json()["cells"]
        body = read.json()["table"]
        assert set(body) == {"name", "text", "plan"}
        # A filter after the table step stays the user's, and the table stays editable.
        plan = body["plan"] | {
            "steps": [
                *body["plan"]["steps"],
                {
                    "kind": "filter",
                    "field": "group",
                    "values": ["Treated", "WT", "Drug"],
                    "keep": False,
                },
            ]
        }
        preview = client.post(
            url + "/preview",
            data={"plan": json.dumps(plan), "batchLabel": "Pasted table"},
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
        rows = chart.json()["rows"]
        kept = [
            column
            for column in (grid[0] if table_type == "column" else grid[0][1:])
            if not column.startswith(("Treated", "WT", "Drug"))
        ]
        assert len(rows) == sum(
            bool(row[grid[0].index(column)].strip()) for row in grid[1:] for column in kept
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
                "cells": [["", "A"] if table_type == "column" else ["T", ""], ["1", "2"]],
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
