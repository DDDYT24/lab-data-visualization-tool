"""What the import, cleaning, fits and export of a file refuse, as the browser receives it: the
code, the message as before, and the values the text in the user's language needs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_api import _chart
from test_capabilities import UNSEEN, stated_codes
from test_files_from_others import sheet, with_part
from test_research_api import settings, unlock
from test_workbook_files import book

from labviz_api import classic_chart_render
from labviz_api.db.models import ProcessingRun
from labviz_api.local_projects.rows import error_text
from labviz_api.main import create_app
from labviz_api.persistence.postgres import PostgresProjectStore, _api_job

API = "/api/v1"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path)), raise_server_exceptions=False) as client:
        unlock(client)
        yield client


WORKBOOK = book(("Data", [["x", "y"], [1, 2]]))
NO_SHEETS = with_part(
    "xl/workbook.xml",
    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets/>'
    "</workbook>",
    WORKBOOK,
)
FORMULA = sheet('<row r="2"><c r="A2"><v>1</v></c><c r="B2"><f>A2*2</f></c></row>')
WIDE = b",".join(b"c%d" % i for i in range(501)) + b"\n" + b"1," * 500 + b"1\n"
LONG = b",".join(b"c%d" % i for i in range(500)) + b"\n" + b"1\n" * 50_001

# name, content, form fields, code, values
IMPORTS: list[tuple[str, bytes, dict[str, str], str, dict[str, Any]]] = [
    ("a.csv", b"", {}, "empty-file", {}),
    ("a.docx", b"text", {}, "unsupported-format", {}),
    ("a.csv", b"x,y\n", {}, "empty-table", {}),
    ("a.csv", b"x,y\n1,2,3\n", {}, "uneven-rows", {}),
    ("a.csv", "组,值\n甲,1\n".encode("gbk"), {}, "invalid-text-encoding", {}),
    ("a.csv", b"dose,dose,y\n1,2,3\n", {}, "duplicate-columns", {"columns": "dose"}),
    ("a.json", b'[{"x": 1, "x": 2}]', {}, "duplicate-columns", {"columns": "x"}),
    ("a.json", b'[{"x": 1, "y": [2, 3]}]', {}, "nested-values", {"column": "y"}),
    ("my data.json", b'{"x": ', {}, "unreadable-file", {"file": "my data.json"}),
    ("a.csv", WIDE, {}, "too-many-columns", {}),
    ("a.csv", LONG, {}, "too-many-cells", {}),
    ("a.xlsx", b"no workbook", {}, "unreadable-workbook", {}),
    ("a.xlsx", with_part("xl/a.xml", "<!DOCTYPE a><a/>"), {}, "unsafe-workbook", {}),
    ("a.xlsx", NO_SHEETS, {}, "empty-workbook", {}),
    ("a.xlsx", WORKBOOK, {"sheetName": "第 2 批"}, "sheet-not-found", {"sheet": "第 2 批"}),
    ("a.xlsx", FORMULA, {}, "formula-without-value", {"cell": "B2"}),
]


@pytest.mark.parametrize(
    ("name", "payload", "form", "code", "params"),
    IMPORTS,
    ids=[f"{case[0]} {case[3]}" for case in IMPORTS],
)
def test_an_import_that_fails_says_why_with_its_values(
    client: TestClient, name: str, payload: bytes, form: dict[str, str], code: str, params: Any
) -> None:
    created = client.post(f"{API}/projects", files={"file": (name, payload)}, data=form)
    if created.status_code == 422:  # refused before a project is made
        assert (created.json()["code"], created.json().get("params", {})) == (code, params)
        return
    session = created.json()
    job = client.get(f"{API}/jobs/{session['job']['id']}").json()
    assert (job["stage"], job["errorCode"], job.get("errorParams", {})) == ("failed", code, params)
    # The project says the same when it is opened again, and in the words it had before.
    preview = client.get(f"{API}/projects/{session['projectId']}/preview")
    assert preview.status_code == 422
    assert preview.json() == {"code": code, "message": job["message"]} | (
        {"params": params} if params else {}
    )
    assert job["message"] and not job["message"].startswith("{")


def test_a_file_above_the_limit_names_the_limit(tmp_path: Path) -> None:
    small = replace(settings(tmp_path), max_upload_bytes=2 * 1024 * 1024)
    with TestClient(create_app(small)) as client:
        unlock(client)
        refused = client.post(f"{API}/projects", files={"file": ("a.csv", b"x\n" + b"1\n" * 2**20)})
    assert refused.status_code == 422
    assert refused.json() == {
        "code": "file-too-large",
        "message": "The website accepts files up to 2 MB.",
        "params": {"limit": 2},
    }


def project(client: TestClient, text: str) -> str:
    created = client.post(f"{API}/projects", files={"file": ("a.csv", text.encode())})
    assert created.status_code == 202, created.text
    return str(created.json()["projectId"])


def chart(kind: str, *series: str, x: str = "x", **settings: Any) -> dict[str, Any]:
    spec = _chart()
    spec |= {"type": kind, "title": "t", "xAxis": {"field": x, "title": "x", "unit": ""}}
    spec["yAxis"] = {"field": series[0], "title": "y", "unit": ""}
    spec["series"] = [{"field": field, "label": field, "color": "#2563EB"} for field in series]
    return spec | settings


TABLE = "x,y,z,name,g\n" + "".join(f"{i % 4},{i},{i * i % 7},n{i},{i}\n" for i in range(16))
BAND = {"model": "linear", "confidenceBand": True, "confidenceLevel": 95}
ERRORS = {"mode": "column", "errorField": "z"}
HUBER = "x,y\n" + "".join(f"{i},{y}\n" for i, y in enumerate([19, 15, 8, 9, 1, 2, 0, 5], 1))
LARGE = _chart()["export"] | {"sizePreset": "custom", "width": 1000, "height": 1000, "unit": "mm"}


def grid(*rows: tuple[Any, Any, Any]) -> str:
    return "x,y,z\n" + "".join(f"{x},{y},{z}\n" for x, y, z in rows)


SURFACE = chart("surface3d", "y", "z")
FIELDS = "invalid-chart-fields"
# table, chart, route, code, values
CHARTS: list[tuple[str, dict[str, Any], str, str, dict[str, Any]]] = [
    (TABLE, chart("line", "dose"), "analysis", FIELDS, {"reason": "missing", "where": "dose"}),
    (TABLE, chart("histogram", "name"), "analysis", FIELDS, {"reason": "text", "where": "name"}),
    (TABLE, chart("line", "x"), "analysis", FIELDS, {"reason": "repeated", "where": "x"}),
    (TABLE, chart("surface3d", "y"), "analysis", FIELDS, {"reason": "surface", "where": 1}),
    (TABLE, chart("heatmap", "y"), "analysis", FIELDS, {"reason": "heatmap", "where": 1}),
    (TABLE, chart("box", "y", groupField="g"), "analysis", "invalid-group-field", {}),
    (TABLE, chart("line", "y", groupField="g"), "analysis", "too-many-groups", {}),
    ("x,y\n1,inf\n2,inf\n", chart("histogram", "y"), "analysis", "empty-chart-data", {}),
    (
        TABLE,
        chart("line", "y", fitting={"model": "linear", "fitMethod": "weighted-least-squares"}),
        "analysis",
        "invalid-fit-method",
        {},
    ),
    (
        TABLE,
        chart("line", "y", fitting={"model": "power", "fitMethod": "robust-huber"}),
        "analysis",
        "unsupported-robust-model",
        {},
    ),
    (
        TABLE,
        chart("line", "y", fitting=BAND | {"fitMethod": "robust-huber"}),
        "analysis",
        "robust-interval-unsupported",
        {},
    ),
    (
        TABLE,
        chart("line", "y", fitting={"model": "linear", "intervalKind": "prediction"}),
        "analysis",
        "invalid-interval",
        {},
    ),
    (
        TABLE,
        chart(
            "line",
            "y",
            fitting=BAND | {"intervalKind": "prediction", "confidenceMethod": "bootstrap"},
        ),
        "analysis",
        "unsupported-interval-method",
        {},
    ),
    (
        TABLE,
        chart("line", "y", fitting=BAND | {"intervalKind": "prediction", "model": "power"}),
        "analysis",
        "unsupported-interval-model",
        {},
    ),
    (TABLE, chart("line", "y", export=LARGE), "exports", "figure-too-large", {}),
    (
        grid((0, 0, 1), (0, 1, "inf"), (1, 0, 1), (1, 1, 1)),
        SURFACE,
        "exports",
        "surface-invalid-values",
        {"count": 1},
    ),
    (grid((0, 0, 1), (0, 1, 2)), SURFACE, "exports", "surface-insufficient-points", {}),
    (grid((0, 0, 1), (1, 1, 2), (2, 2, 3)), SURFACE, "exports", "surface-collinear", {}),
    (
        grid((0, 0, 1), (0, 1, 2), (1, 0, 3), (1, 1, 4), (1, 1, 5), (1, 1, 6)),
        SURFACE,
        "exports",
        "surface-duplicate-coordinates",
        {"count": 2},
    ),
    (
        grid((0, 0, 1), (0, 1, 2), (1, 0, 3)),
        SURFACE,
        "exports",
        "surface-missing-grid",
        {"count": 1},
    ),
    (
        grid(*((x, y, x + y) for x in (0, 1, 5) for y in (0, 1))),
        SURFACE,
        "exports",
        "surface-irregular-grid",
        {},
    ),
]


@pytest.mark.parametrize(
    ("table", "spec", "route", "code", "params"),
    CHARTS,
    ids=[f"{case[3]} {case[4].get('reason', '')}" for case in CHARTS],
)
def test_a_chart_that_cannot_be_drawn_says_why_with_its_values(
    client: TestClient, table: str, spec: dict[str, Any], route: str, code: str, params: Any
) -> None:
    path = {"analysis": "chart-analysis", "exports": "exports"}[route]
    refused = client.post(f"{API}/projects/{project(client, table)}/{path}", json={"chart": spec})
    body = refused.json()
    assert (refused.status_code, body["code"], body.get("params", {})) == (422, code, params)
    assert body["message"]


def test_chinese_labels_without_a_font_are_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(classic_chart_render, "_cjk_font_info", lambda: None)
    spec = chart("line", "y", title="热响应")
    refused = client.post(f"{API}/projects/{project(client, TABLE)}/exports", json={"chart": spec})
    assert (refused.status_code, refused.json()["code"]) == (422, "cjk-font-unavailable")


LINEAR = {"model": "linear"}
# table, fit, code, values
FITS: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = [
    ("x,y\n1,1\n2,2\n", LINEAR, "fit-not-suitable", {"reason": "points"}),
    ("x,y\n1,3\n2,3\n3,3\n", LINEAR, "fit-not-suitable", {"reason": "constant"}),
    (
        "x,y\n1000000000,1\n1000000001,2\n1000000002,4\n1000000003,3\n1000000004,6\n",
        {"model": "polynomial", "polynomialOrder": 3},
        "fit-not-suitable",
        {"reason": "other"},
    ),
    (HUBER, LINEAR | {"fitMethod": "robust-huber"}, "robust-not-converged", {}),
]


@pytest.mark.parametrize(
    ("table", "fitting", "code", "params"),
    FITS,
    ids=[f"{case[2]} {case[3].get('reason', '')}" for case in FITS],
)
def test_a_fit_that_fails_keeps_its_warning_and_adds_the_code_with_its_values(
    client: TestClient, table: str, fitting: dict[str, Any], code: str, params: Any
) -> None:
    answer = client.post(
        f"{API}/projects/{project(client, table)}/chart-analysis",
        json={"chart": chart("scatter", "y", fitting=fitting)},
    )
    assert answer.status_code == 200, answer.text
    series = answer.json()["series"][0]
    assert series["fit"] is None
    message = series["warnings"][0]
    assert series["refusals"] == [{"code": code, "message": message, "params": params}]


def test_a_fit_that_works_has_no_refusals(client: TestClient) -> None:
    answer = client.post(
        f"{API}/projects/{project(client, TABLE)}/chart-analysis",
        json={"chart": chart("scatter", "y", fitting=LINEAR)},
    )
    assert "refusals" not in answer.json()["series"][0]


def test_a_valid_range_for_a_column_of_text_names_the_column(client: TestClient) -> None:
    refused = client.put(
        f"{API}/projects/{project(client, TABLE)}/quality-rules",
        json={"ranges": [{"field": "name", "minimum": 0, "maximum": 1}]},
    )
    assert (refused.status_code, refused.json()) == (
        422,
        {
            "code": "invalid-quality-rule",
            "message": "Valid ranges require existing numeric columns: name",
            "params": {"columns": "name"},
        },
    )


def test_every_code_of_the_classic_flow_is_refused_above() -> None:
    tried = {case[3] for case in IMPORTS} | {case[3] for case in CHARTS} | {f[2] for f in FITS}
    tried |= {"file-too-large", "cjk-font-unavailable", "invalid-quality-rule"}
    assert tried == stated_codes()[1] - UNSEEN.keys()


def test_the_message_of_a_failed_job_stays_readable_for_an_earlier_version() -> None:
    assert error_text("empty-table", {}) == "empty-table"
    assert error_text(None, None) is None
    stored = error_text("sheet-not-found", {"sheet": "第 2 批"})
    assert stored == '{"code": "sheet-not-found", "params": {"sheet": "第 2 批"}}'


def test_a_job_in_postgres_keeps_the_values_too() -> None:
    cases: tuple[dict[str, str | int] | None, ...] = ({"sheet": "第 2 批"}, None)
    for params in cases:
        job = _api_job(
            stage="failed", progress=100, message="m", error_code="c", error_params=params
        )
        run = SimpleNamespace(id=uuid4(), project_id=uuid4(), parameters={"apiJob": job})
        row = PostgresProjectStore._job_row(cast(ProcessingRun, run))
        assert (row["message"], row["error_code"], row["error_params"]) == ("m", "c", params)
