"""Prism files: the values R reads, struck values left out, hostile files refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock

from labviz_api import prism_files
from labviz_api.main import create_app
from labviz_api.prism_files import read_prism
from labviz_api.refusals import PreparationError
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.table_rules import PASTED_NAME

FIXTURES = Path(__file__).parent / "fixtures"
KEY = json.loads((FIXTURES / "answer_keys" / "prism.json").read_text(encoding="utf-8"))


def only_table(name: str) -> dict[str, Any]:
    (table,) = read_prism(name, (FIXTURES / "prism" / name).read_bytes())["tables"]
    return dict(table)


def request(table: dict[str, Any], **extra: Any) -> dict[str, Any]:
    body = {key: table[key] for key in ("tableType", "cells", "struck")}
    return body | {"origin": {"file": "study.pzfx", "table": table["name"]}} | extra


def prepared(table: dict[str, Any], **extra: Any) -> dict[str, Any]:
    read = read_pasted(TableRequest.model_validate(request(table, **extra)), "project")
    assert read["refusal"] is None
    raw = parse_sources("project", [(PASTED_NAME, read["table"]["text"].encode())])
    return prepare(raw, PreparationPlan.model_validate(read["table"]["plan"]))


def xml(table: str, before: str = "") -> bytes:
    return f'<?xml version="1.0"?>{before}<GraphPadPrismFile>{table}</GraphPadPrismFile>'.encode()


def columns(*titles: str, attributes: str = 'TableType="OneWay"') -> bytes:
    body = "".join(
        f"<YColumn><Title>{title}</Title><Subcolumn><d>{at}</d></Subcolumn></YColumn>"
        for at, title in enumerate(titles, 1)
    )
    return xml(f"<Table {attributes}><Title>T</Title>{body}</Table>")


@pytest.mark.parametrize("key", KEY["tables"], ids=lambda key: key["file"])
def test_the_grid_holds_the_values_pzfx_reads(key: dict[str, Any]) -> None:
    table = only_table(key["file"])
    assert table["refusal"] is None
    # R gives the row titles their own column, left out of the key.
    first = 1 if table["tableType"] == "grouped" else 0
    struck = {tuple(cell) for cell in table["struck"]}
    for kept, left in (("kept", set()), ("excluded", struck)):
        read = [
            [
                None if not row[at] or (line, at) in left else float(row[at])
                for line, row in enumerate(table["cells"][1:], 1)
            ]
            for at in range(first, len(table["cells"][0]))
        ]
        assert read == key[kept]


def test_struck_values_are_excluded_and_the_test_matches_r() -> None:
    table = only_table("struck_column.pzfx")
    data = prepared(table, struckReason="在 Prism 中已剔除")
    out = [item for item in data["observations"] if item["exclusionReason"]]
    assert [(item["value"], item["exclusionReason"]) for item in out] == [
        (31.0, "在 Prism 中已剔除"),
        (0.4, "在 Prism 中已剔除"),
    ]
    spec = {"test": {"method": "welch_t"}}
    result = compute_chart(
        data, ScientificChartSpec.model_validate({"kind": "grouped_strip"} | spec)
    )
    key, analysis = KEY["welch"], result["analysis"]
    assert analysis["result"]["statistic"]["value"] == pytest.approx(key["statistic"], rel=1e-12)
    assert analysis["result"]["p"] == pytest.approx(key["p"], rel=1e-10)
    assert [group["n"] for group in analysis["groups"]] == [4, 5]


def test_the_replicate_choice_decides_the_units() -> None:
    table = only_table("struck_grouped.pzfx")
    assert table["cells"][0] == ["", "WT", "", "", "KO", "", ""]
    assert table["struck"] == [[1, 5], [2, 3]]
    units = {
        choice: prepared(table, replicates=choice)["summary"]["independentUnits"]
        for choice in ("experimental_units", "technical_repeats", "repeated_units")
    }
    assert units == {"experimental_units": 12, "technical_repeats": 4, "repeated_units": 6}


def test_each_value_names_its_prism_cell() -> None:
    data = prepared(only_table("x_y_with_strike.pzfx"))
    row = next(item for item in data["observations"] if item["value"] == 60)
    (cell,) = row["lineage"]
    assert (cell["sheet"], cell["row"], cell["column"]) == ("study.pzfx / Data 1", 3, "Ya (2)")
    assert row["exclusionReason"] == "Excluded in Prism"


def test_a_table_not_from_prism_writes_the_plan_it_always_did() -> None:
    cells = [["A", "B"], ["1", "2"], ["3", "4"]]
    read = read_pasted(TableRequest(table_type="column", cells=cells), "project")
    assert "origin" not in read["table"]["plan"]["steps"][0]
    assert read["table"]["plan"]["exclusions"] == []


def test_a_struck_x_leaves_out_its_row() -> None:
    table = (
        '<Table TableType="XY" XFormat="numbers" YFormat="replicates"><Title>T</Title>'
        '<XColumn><Title>X</Title><Subcolumn><d>1</d><d Excluded="1">2</d></Subcolumn></XColumn>'
        "<YColumn><Title>Y</Title><Subcolumn><d>5</d><d>6</d></Subcolumn>"
        "<Subcolumn><d>7</d><d></d></Subcolumn></YColumn></Table>"
    )
    (read,) = read_prism("a.pzfx", xml(table))["tables"]
    assert read["cells"] == [["X", "Y", ""], ["1", "5", "7"], ["2", "6", ""]]
    assert read["struck"] == [[2, 1]]


def test_data_sets_of_one_name_are_not_merged_into_replicates() -> None:
    (read,) = read_prism("a.pzfx", columns("WT", "WT", "WT (2)", ""))["tables"]
    assert read["cells"][0] == ["WT", "WT [B]", "WT (2) [C]", "Data Set-D"]
    assert len(prepared(read)["summary"]["states"]) == 1
    groups = {item["group"] for item in prepared(read)["observations"]}
    assert len(groups) == 4


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("column_sd.pzfx", "prism-summary"),
        ("x_error_y_sdn.pzfx", "prism-summary"),
        ("empty.pzfx", "prism-empty"),
    ],
)
def test_tables_that_are_not_read_say_why(name: str, code: str) -> None:
    table = only_table(name)
    assert table["refusal"]["code"] == code and table["cells"] == []


def test_a_contingency_table_keeps_groups_and_outcomes_apart() -> None:
    table = only_table("contingency.pzfx")
    assert table["tableType"] == "contingency"
    # Rows are Prism's groups, "a" with 10 of outcome A and 30 of B.
    assert table["cells"] == [["", "a", "b"], ["A", "10", "20"], ["B", "30", "40"]]
    struck = """<Table TableType="Contingency"><Title>T</Title>
      <YColumn><Title>Yes</Title><Subcolumn><d>1</d><d Excluded="1">2</d></Subcolumn></YColumn>
      <YColumn><Title>No</Title><Subcolumn><d>3</d><d>4</d></Subcolumn></YColumn></Table>"""
    (table,) = read_prism("a.pzfx", xml(struck))["tables"]
    assert table["cells"] == [["", "Row 1", "Row 2"], ["Yes", "1", "2"], ["No", "3", "4"]]
    assert table["struck"] == [[1, 2]]


def test_a_survival_table_has_a_row_for_each_subject() -> None:
    table = only_table("survival.pzfx")
    root = ElementTree.parse(FIXTURES / "prism" / "survival.pzfx").getroot()
    space = root.tag.removesuffix("GraphPadPrismFile")
    found = root.find(f"{space}Table")
    assert found is not None
    times = [d.text for d in found.findall(f"{space}XColumn/{space}Subcolumn/{space}d")]
    expected = [
        (float(str(time)), int(str(event)), column.findtext(f"{space}Title"))
        for column in found.findall(f"{space}YColumn")
        for time, event in zip(
            times, [d.text for d in column.findall(f"{space}Subcolumn/{space}d")], strict=False
        )
        if event
    ]
    header, *rows = table["cells"]
    assert header == ["time", "event", "group"]
    assert [(float(t), int(e), g) for t, e, g in rows] == expected
    assert len({group for _, _, group in rows}) == 3 and table["notes"] == ["rowTitles"]
    read = read_pasted(TableRequest.model_validate(request(table)), "project")
    assert read["refusal"] is None


def test_a_struck_subject_stays_marked() -> None:
    body = """<Table TableType="Survival"><Title>T</Title>
      <XColumn><Subcolumn><d>5</d><d Excluded="1">6</d><d>7</d></Subcolumn></XColumn>
      <YColumn><Title>A</Title><Subcolumn><d>1</d><d>0</d><d/></Subcolumn></YColumn>
      <YColumn><Title>B</Title><Subcolumn><d/><d/><d Excluded="1">1</d></Subcolumn></YColumn>
      </Table>"""
    (table,) = read_prism("a.pzfx", xml(body))["tables"]
    assert table["cells"][1:] == [["5", "1", "A"], ["6", "0", "A"], ["7", "1", "B"]]
    assert table["struck"] == [[2, 1], [3, 1]]


def test_what_the_grid_cannot_show_is_named() -> None:
    assert only_table("x_date.pzfx")["notes"] == ["xDates"]
    assert only_table("x_y_rep.pzfx")["notes"] == ["rowTitles"]
    assert only_table("column.pzfx")["notes"] == []


BOMB = '<!DOCTYPE a [<!ENTITY a "x"><!ENTITY b "&a;&a;">]>'


@pytest.mark.parametrize(
    ("name", "payload", "code"),
    [
        ("a.pzfx", xml("&b;", BOMB), "prism-unsafe"),
        ("a.pzfx", xml("", '<!DOCTYPE a SYSTEM "file:///etc/passwd">'), "prism-unsafe"),
        ("a.pzfx", xml("<a>" * 100 + "</a>" * 100), "prism-unsafe"),
        ("a.pzfx", xml("<Table>"), "prism-unreadable"),
        ("a.pzfx", b"PK\x03\x04", "prism-unreadable"),
        ("a.pzfx", b"", "prism-unreadable"),
        ("a.pzfx", b'<?xml version="1.0" encoding="nonsense"?><a/>', "prism-unreadable"),
        ("a.pzfx", b"<html><Table/></html>", "prism-unreadable"),
        ("a.pzfx", xml(""), "prism-no-tables"),
        ("a.prism", b"PK\x03\x04", "prism-format"),
    ],
)
def test_other_and_hostile_files_are_refused(name: str, payload: bytes, code: str) -> None:
    with pytest.raises(PreparationError) as refused:
        read_prism(name, payload)
    assert refused.value.code == code


def test_the_number_of_elements_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prism_files, "MAX_ELEMENTS", 5)
    with pytest.raises(PreparationError) as refused:
        read_prism("a.pzfx", columns("A", "B"))
    assert refused.value.code == "prism-unsafe"


def test_the_work_a_small_file_asks_for_is_bounded() -> None:
    long = "<YColumn><Title>A</Title><Subcolumn>" + "<d>1</d>" * 50_000 + "</Subcolumn></YColumn>"

    def padded(subcolumns: int) -> str:
        wide = "<YColumn><Title>B</Title>" + "<Subcolumn/>" * subcolumns + "</YColumn>"
        return f'<Table TableType="OneWay"><Title>T</Title>{long}{wide}</Table>'

    (wide,) = read_prism("a.pzfx", xml(padded(50_000)))["tables"]
    assert wide["refusal"]["code"] == "column-limit"
    # Two tables of 50,001 × 25 cells: the second exceeds what one file may hold.
    first, second = read_prism("a.pzfx", xml(padded(24) * 2))["tables"]
    assert first["refusal"] is None and second["refusal"]["code"] == "prism-unsafe"


def test_a_renamed_data_set_takes_no_name_already_used() -> None:
    (read,) = read_prism("a.pzfx", columns("X", "X [C]", "X"))["tables"]
    assert read["cells"][0] == ["X", "X [C]", "X [C] [C]"]
    for attributes, titles in (("TwoWay", ("A (2)", "A")), ("XY", ("Dose", "B"))):
        body = "".join(
            f"<YColumn><Title>{title}</Title><Subcolumn><d>1</d></Subcolumn>"
            "<Subcolumn><d>2</d></Subcolumn></YColumn>"
            for title in titles
        )
        x = "<XColumn><Title>Dose</Title><Subcolumn><d>1</d></Subcolumn></XColumn>"
        table = f'<Table TableType="{attributes}"><Title>T</Title>{x}{body}</Table>'
        (read,) = read_prism("a.pzfx", xml(table))["tables"]
        assert len({item["group"] for item in prepared(read)["observations"]}) == 2


def test_a_filter_and_a_struck_value_it_leaves_out_go_together() -> None:
    table = only_table("struck_grouped.pzfx")
    read = read_pasted(TableRequest.model_validate(request(table)), "project")
    plan = read["table"]["plan"]
    keep = {"kind": "filter", "field": "group", "values": ["WT"], "keep": True}
    raw = parse_sources("project", [(PASTED_NAME, read["table"]["text"].encode())])
    data = prepare(raw, PreparationPlan.model_validate(plan | {"steps": [*plan["steps"], keep]}))
    assert data["summary"]["excluded"] == 1
    unknown = {"observationId": "0" * 64, "reason": "?"}
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(plan | {"exclusions": [unknown]}))
    assert refused.value.code == "unknown-exclusion"


def test_a_prism_table_is_opened_saved_and_kept_out_of_templates(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research"
        payload = (FIXTURES / "prism" / "struck_column.pzfx").read_bytes()
        opened = client.post(url + "/prism", files={"file": ("study.pzfx", payload)})
        assert opened.status_code == 200, opened.text
        (table,) = opened.json()["tables"]
        read = client.post(url + "/table", json=request(table)).json()
        preview = client.post(
            url + "/preview",
            data={"plan": json.dumps(read["table"]["plan"])},
            files={
                "files": (PASTED_NAME, read["table"]["text"].encode(), "text/tab-separated-values")
            },
        )
        assert preview.status_code == 200, preview.text
        assert preview.json()["data"]["summary"]["excluded"] == 2
        view = client.post(
            url + "/apply",
            json={"token": preview.json()["token"], "expectedRevision": None},
        ).json()
        saved = client.get(url + "/table", params={"revision": view["revisionId"]}).json()["table"]
        assert saved["origin"] == {"file": "study.pzfx", "table": "Viability"}
        # Given back struck out, the values stay out when another cell is edited.
        assert (saved["struck"], saved["struckReason"]) == (table["struck"], "Excluded in Prism")
        saved["cells"][1][1] = "99"
        edited = client.post(
            url + "/table", json={key: saved[key] for key in ("tableType", "cells", "struck")}
        ).json()
        assert len(edited["table"]["plan"]["exclusions"]) == 2

        chart = client.post(
            url + "/charts", json={"revisionId": view["revisionId"], "spec": {}}
        ).json()
        board = client.post(url + "/figure-boards", json={"panelChartIds": [chart["id"]]}).json()
        made = client.post(url + "/templates", json={"boardId": board["id"], "name": "Recipe"})
        recipe = client.get(url + f"/templates/{made.json()['id']}")
        assert recipe.status_code == 200, recipe.text
        assert "study.pzfx" not in recipe.text and "Excluded in Prism" not in recipe.text

        refused = client.post(url + "/prism", files={"file": ("study.prism", b"PK")})
        assert refused.json()["code"] == "prism-format"
