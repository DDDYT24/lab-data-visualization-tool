"""Survival charts held by a figure, with their numbers at risk under the time axis."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from PIL import Image
from test_clear_boards import SMALL, chart, counts, figure, found
from test_clear_layout import drawn_figure
from test_reproduction_bundle import same, saved_bundle
from test_research_api import project, settings, unlock
from test_template_difference import Lab, lab  # noqa: F401

from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.panel_texts import RISK_TABLE
from labviz_api.preflight import MESSAGES
from labviz_api.refusals import PreparationError
from labviz_api.research_figure_render import render_board
from labviz_api.research_survival_chart import (
    SurvivalChartRequest,
    survival_chart,
    survival_source,
)

ENDS = {"Vehicle": (6, 12, 18, 21, 25, 31), "Drug": (14, 27, 33, 42, 48, 55)}
CELLS = [
    ["time", "event", "group"],
    *([str(time), str(int(time % 3 == 0)), group] for group, ends in ENDS.items() for time in ends),
]
SURVIVAL = {"tableType": "survival", "cells": CELLS}
LONG = {"Vehicle": "Vehicle control", "Drug": "High dose compound A with inhibitor"}


def request(names: dict[str, str] | None = None, **fields: Any) -> SurvivalChartRequest:
    cells = [[*row[:2], (names or {}).get(row[2], row[2])] for row in CELLS]
    return SurvivalChartRequest(table_type="survival", cells=cells, **fields).new()


def survival(names: dict[str, str] | None = None, **fields: Any) -> dict[str, Any]:
    return survival_source(request(names, **fields))


def panel_of(sources: list[Any], spec: FigureSpec, label: str = "A") -> dict[str, Any]:
    plan: dict[str, Any] = json.loads(render_board(sources, spec)[0][f"plan:{label}"])
    return dict(plan["panels"][0])


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize("band", [True, False])
def test_a_panel_draws_what_its_own_chart_draws(band: bool, locale: Any) -> None:
    options: dict[str, Any] = {"confidence_band": band, "locale": locale}
    alone = survival_chart(request(**options))["plan"]["panels"][0]
    panel = panel_of([chart("two"), survival(**options)], figure(2, 183), "B")
    assert panel["riskTable"] == alone["riskTable"]
    assert panel["notes"] == alone["notes"]
    assert {mark["kind"] for mark in panel["marks"]} == {
        *(["band"] if band else []),
        "polyline",
        "points",
    }
    keys = ("kind", "id", "group", "x", "y", "lower", "upper")
    for kept, first in zip(panel["marks"], alone["marks"], strict=True):
        assert {key: kept.get(key) for key in keys} == {key: first.get(key) for key in keys}


@pytest.mark.parametrize(("locale", "title"), [("en", "Time (weeks)"), ("zh", "时间 (weeks)")])
def test_the_time_axis_names_its_unit(locale: Any, title: str) -> None:
    plain = request(locale=locale)
    named = request(locale=locale, time_unit="weeks")
    assert "timeUnit" not in plain.model_dump(by_alias=True)
    axes = survival_chart(named)["plan"]["panels"][0]["axes"]
    before = survival_chart(plain)["plan"]["panels"][0]["axes"]
    assert axes["x"].pop("title") == title
    assert before["x"].pop("title") == title.split(" ")[0]
    assert axes == before


def test_only_a_chart_made_now_writes_its_log_rank_result() -> None:
    old = SurvivalChartRequest(table_type="survival", cells=CELLS)
    stored, new = survival_chart(old), survival_chart(old.new())
    assert "notes" not in stored["plan"]["panels"][0]
    assert stored["plan"]["panels"][0]["axes"]["y"]["domain"] == [0, 1.04]
    [note] = new["plan"]["panels"][0]["notes"]
    assert note["text"] == f"Log-rank {new['logRank']['pText']}"
    assert new["logRank"]["p"] == stored["logRank"]["p"]
    # Nothing to compare: neither a result nor room for one.
    alone = [CELLS[0], *(row for row in CELLS if row[2] == "Drug")]
    single = survival_chart(SurvivalChartRequest(table_type="survival", cells=alone).new())
    assert "notes" not in single["plan"]["panels"][0]


@pytest.mark.parametrize("axis_mode", ["independent", "shared_xy"])
def test_the_numbers_at_risk_stand_under_the_ticks_of_the_panel(
    monkeypatch: pytest.MonkeyPatch, axis_mode: str
) -> None:
    longer = [[str(2 * int(row[0])), *row[1:]] if row[0].isdigit() else row for row in CELLS]
    other = survival_source(SurvivalChartRequest(table_type="survival", cells=longer).new())
    body = figure(3, 183, axisMode=axis_mode).model_dump(by_alias=True)
    if axis_mode == "independent":
        body["panels"][1]["axes"] = {"x": {"domain": [0, 40], "ticks": [0, 6, 7, 40]}}
    spec = FigureSpec.model_validate(body)
    sources = [survival(), survival(), other]
    plans: list[dict[str, Any]] = []

    def look(drawn: Any, renderer: Any) -> None:
        tables = {ax.get_gid(): ax for ax in drawn.axes if ax.get_gid()}
        assert list(tables) == [f"{RISK_TABLE}-{label}" for label in "ABC"]
        plots = [ax for ax in drawn.axes if ax not in tables.values()]
        for plot, table in zip(plots, tables.values(), strict=True):
            ticks = [plot.transData.transform((x, 0))[0] for x in plot.get_xticks()]
            columns = len(ticks) + 1
            cells = table.texts[1:]
            assert len(cells) == 2 * columns
            for start in range(0, len(cells), columns):
                boxes = [t.get_window_extent(renderer) for t in cells[start : start + columns]]
                middles = [(box.x0 + box.x1) / 2 for box in boxes[1:]]
                assert middles == pytest.approx(ticks, abs=0.5)
                # The name ends before the first number.
                assert boxes[0].x1 < boxes[1].x0

    def draw() -> None:
        artifacts, _ = render_board(sources, spec)
        plans.extend(json.loads(artifacts[f"plan:{label}"])["panels"][0] for label in "ABC")

    drawn_figure(monkeypatch, draw, look)
    for plan, ends in zip(plans, (1, 1, 2), strict=True):
        ticks = [tick["value"] for tick in plan["axes"]["x"]["ticks"]]
        for row in plan["riskTable"]["rows"]:
            # A subject whose time ends at a tick is still at risk there.
            expected = [sum(ends * time >= tick for time in ENDS[row["group"]]) for tick in ticks]
            assert row["counts"] == expected
        assert max(tick["value"] for tick in plan["axes"]["y"]["ticks"]) == 1
    if axis_mode == "independent":
        assert plans[1]["riskTable"]["rows"][0]["counts"] == [6, 6, 5, 0]
    else:
        assert plans[0]["axes"]["x"] == plans[2]["axes"]["x"]


def test_a_group_has_one_colour_on_the_figure() -> None:
    sources = [chart("two"), survival({"Vehicle": "Drug", "Drug": "Vehicle"})]
    artifacts, _ = render_board(sources, figure(2, 183))
    bars, curves = (json.loads(artifacts[f"plan:{x}"])["panels"][0] for x in "AB")

    def colours(panel: dict[str, Any], kind: str) -> dict[str, str]:
        return {
            m["group"]: m["color"].lower()
            for m in panel["marks"]
            if m["kind"] == kind and m["group"]
        }

    assert colours(curves, "polyline") == colours(bars, "points")
    assert {row["group"]: row["color"] for row in curves["riskTable"]["rows"]} == colours(
        curves, "polyline"
    )
    grey = figure(2, 183, canvas={"sizePreset": "journal_183", "grayscale": True})
    lines = [m for m in panel_of(sources, grey, "B")["marks"] if m["kind"] == "polyline"]
    assert len({line["lineStyle"] for line in lines}) == 2


SIX = {"sizePreset": "custom", "unit": "mm", "width": 183, "height": 120}


@pytest.mark.parametrize(
    ("sources", "spec"),
    [
        pytest.param(
            lambda: [
                *(chart(name) for name in ("two", "three", "fitted")),
                survival(),
                counts(12, 18),
                chart("factor"),
            ],
            lambda: figure(6, 183, cols=3, canvas=SIX, fontSize=8, fitTable="none"),
            id="six at 183 mm",
        ),
        pytest.param(lambda: [survival()], lambda: figure(1, 89), id="one at 89 mm"),
        pytest.param(
            lambda: [survival(LONG, confidence_band=False), chart("three")],
            lambda: figure(2, 89, cols=1),
            id="long names at 89 mm",
        ),
        pytest.param(
            lambda: [survival(), survival(LONG)],
            lambda: figure(2, 183, provenanceOnFigure=True),
            id="provenance",
        ),
    ],
)
def test_a_figure_with_survival_passes_the_check(sources: Any, spec: Any) -> None:
    assert found(sources(), spec()) == {}


def test_a_table_that_does_not_fit_is_named_by_the_check() -> None:
    low = found([survival()], figure(1, 89, canvas=SMALL | {"width": 89, "height": 32}))
    assert "risk-table-crowds-plot" in low
    many = [CELLS[0], *([str(1000 + i), "1", group] for i in range(1200) for group in "AB")]
    crowded = survival_source(SurvivalChartRequest(table_type="survival", cells=many).new())
    body = figure(4, 89).model_dump(by_alias=True)
    for panel in body["panels"]:
        panel["axes"] = {"x": {"domain": [0, 2200], "ticks": list(range(0, 2200, 100))}}
    codes = found([crowded] * 4, FigureSpec.model_validate(body))
    assert "risk-table-overlap" in codes
    for code in ("risk-table-crowds-plot", "risk-table-overlap"):
        severity, zh, en = MESSAGES[code]
        assert severity == "warning" and "风险人数" in zh and "number" in en.lower()


def test_a_survival_chart_is_captured_saved_and_exported(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        captured = client.post(base + "/figure-sources/survival", json=SURVIVAL)
        assert captured.status_code == 200, captured.text
        identifier = captured.json()["id"]
        assert client.post(base + "/figure-sources/survival", json=SURVIVAL).json() == {
            "id": identifier
        }
        plain = {**SURVIVAL, "confidenceBand": False}
        assert client.post(base + "/figure-sources/survival", json=plain).status_code == 200
        refused = client.post(
            base + "/figure-sources/survival", json={**SURVIVAL, "cells": CELLS[:1]}
        )
        assert (refused.status_code, refused.json()["code"]) == (422, "empty-input")
        listed = client.get(base + "/figure-sources").json()["charts"]
        assert {(item["spec"]["kind"], item["spec"]["title"]) for item in listed} == {
            ("survival", "Survival (Vehicle, Drug)"),
            ("survival", "Survival without CI (Vehicle, Drug)"),
        }

        spec = figure(1, 89).model_dump(by_alias=True)
        spec["panels"][0]["layers"][0]["chartId"] = identifier
        saved = client.post(base + "/figure-boards", json=spec)
        assert saved.status_code == 200, saved.text
        board = f"{base}/figure-boards/{saved.json()['id']}"
        shown = client.get(board).json()
        assert (shown["artifactState"], shown["panels"][0]["observations"]) == ("ready", 12)
        report = client.get(board + "/preflight").json()
        assert report["findings"] == report["unavailablePanels"] == []
        svg = client.get(board + "/artifact/svg").text
        assert f'id="{RISK_TABLE}-A"' in svg and "Number at risk" in svg
        assert client.get(board + "/artifact/pdf").content.startswith(b"%PDF")
        with Image.open(io.BytesIO(client.get(board + "/artifact/tiff?dpi=300").content)) as tiff:
            assert tiff.width == round(89 / 25.4 * 300)
        linked = client.get(board + "/interaction").json()
        assert {(row["sampleLabel"], row["value"]) for row in linked["rows"]} >= {
            ("Vehicle / event", 6),
            ("Drug / censored", 55),
        }

        template = client.post(
            base + "/templates", json={"boardId": saved.json()["id"], "name": "Survival"}
        )
        assert template.json()["code"] == "template-count-table"
        spec["panels"][0]["layers"].append({"kind": "chart", "chartId": listed[0]["id"]})
        layered = client.post(base + "/figure-boards", json=spec)
        assert layered.status_code == 422
        assert layered.json()["code"].startswith("figure-layer-")


def test_the_outputs_say_how_the_curves_were_made(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        # The first subject is struck out.
        body = {**SURVIVAL, "struck": [[1, 0]]}
        identifier = client.post(base + "/figure-sources/survival", json=body).json()["id"]
        spec = figure(1, 89).model_dump(by_alias=True)
        spec["panels"][0]["layers"][0]["chartId"] = identifier
        board = client.post(base + "/figure-boards", json=spec).json()["id"]
        drafted = client.post(base + "/outputs/preview?dpi=300", json={"boardId": board})
        assert drafted.status_code == 200, drafted.text
        notes, [panel] = drafted.json()["notes"], drafted.json()["manifest"]["panels"]
        tested = survival_chart(SurvivalChartRequest.model_validate(body).new())["logRank"]
        result = f"X-squared(1) = {tested['statistic']['value']:.4g}, p = {tested['p']:.3g}"
        assert "Vehicle (n = 5, 3 events), Drug (n = 6, 4 events)" in notes["legendEn"]
        assert "Tick marks indicate right censoring" in notes["legendEn"]
        assert "Vehicle (n = 5，3 个事件)" in notes["legendZh"]
        assert f"using the log-rank test: {result}." in notes["methodsEn"]
        assert "Kaplan–Meier" in notes["methodsEn"] and "对数秩检验" in notes["methodsZh"]
        assert "Median survival: Vehicle" in notes["methodsEn"]
        assert "Excluded observations: 1." in notes["methodsEn"]
        assert (panel["observations"], panel["excluded"]) == (11, 1)
        [annotation] = panel["statisticalAnnotations"]
        assert annotation["method"] == "log_rank"
        kept = client.post(
            base + "/outputs",
            json={"token": drafted.json()["token"], "notes": notes, "reviewedIncludedData": True},
        )
        package = client.get(f"{base}/outputs/{kept.json()['id']}/download")
        with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
            text = archive.read("panels/A-source.csv").decode("utf-8-sig")
            analysis = json.loads(archive.read("panels/A-analysis.json"))
            workbook = load_workbook(io.BytesIO(archive.read("Source Data.xlsx")), read_only=True)
        rows = list(csv.DictReader(io.StringIO(text)))
        assert len(rows) == 11
        assert (rows[0]["group"], rows[0]["time"], rows[0]["event"]) == ("Vehicle", "12.0", "1")
        assert analysis["logRank"]["p"] == tested["p"]
        assert [row[5] for row in list(workbook["Stored analyses"].values)[1:]] == [
            "kaplan_meier",
            "log_rank",
        ]
        sheet = [list(row) for row in workbook[panel["sourceDataSheet"]].values]
        start = next(i for i, row in enumerate(sheet) if row[:1] == ["Number at risk"])
        assert sheet[start + 2][:3] == ["Vehicle", 5, 5]


def test_a_survival_chart_is_computed_again_from_its_bundle(lab: Lab, tmp_path: Path) -> None:  # noqa: F811
    captured = lab.post("/figure-sources/survival", SURVIVAL)
    spec = figure(1, 89).model_dump(by_alias=True)
    spec["panels"][0]["layers"][0]["chartId"] = captured["id"]
    board = lab.post("/figure-boards", spec)["id"]
    assert len(same(saved_bundle(lab, board, tmp_path))) == 2


def test_a_captured_chart_takes_no_layer() -> None:
    with pytest.raises(PreparationError) as refused:
        render_board([survival()], figure(1, 89), layers=[[survival(), survival()]])
    assert refused.value.code.startswith("figure-layer-")


def test_the_parts_of_a_survival_panel_are_taken_hold_of(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        captured = client.post(base + "/figure-sources/survival", json=SURVIVAL).json()["id"]
        body = figure(1, 89).model_dump(by_alias=True)
        body["panels"][0]["layers"][0]["chartId"] = captured
        body["panels"][0]["annotations"] = [{"kind": "text", "x": 40, "y": 0.9, "text": "Stop"}]
        session = {"session": "editor-0001"}
        drawn = client.post(base + "/figure-drafts", params={**session, "sequence": 1}, json=body)
        assert drawn.status_code == 200, drawn.text
        boxes = {(e["kind"], e["index"]): e["box"] for e in drawn.json()["elements"]}
        # The result of the test is no annotation; the numbers at risk belong to the time axis.
        assert [index for kind, index in boxes if kind == "note"] == [0]
        plot, axis = boxes["panel", None], boxes["xAxis", None]
        assert axis[0] < plot[0] and axis[1] + axis[3] > plot[1] + plot[3] + 0.2
        for sequence, (kind, index) in enumerate([("legend", None), ("note", 0)], 2):
            move: dict[str, Any] = {"figure": body, "kind": kind, "panel": "A", "by": [-0.05, 0.05]}
            move |= {} if index is None else {"index": index}
            moved = client.post(
                base + "/figure-moves", params={**session, "sequence": sequence}, json=move
            )
            assert moved.status_code == 200, moved.text
