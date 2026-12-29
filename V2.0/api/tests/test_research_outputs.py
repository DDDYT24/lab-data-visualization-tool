from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_research_xy import CSV, MAPPING

from labviz_api import research_outputs
from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.main import create_app
from labviz_api.output_workbook import workbook_bytes
from labviz_api.research_chart_store import told_analysis
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_outputs import (
    PLOT_COLUMNS,
    analysis_method,
    chart_caption,
    data_files,
    plot_rows,
    sheet_name,
)
from labviz_api.research_work import ResearchWork

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25"
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?")


def numeric_fields(value: Any) -> Iterator[float]:
    if type(value) in (float, int):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from numeric_fields(item)
    elif isinstance(value, list):
        for item in value:
            yield from numeric_fields(item)


def assert_traceable(text: str, stored: dict[str, Any]) -> None:
    known = {float(format(value, ".8g")) for value in numeric_fields(stored)}
    tokens = NUMBER.findall(text)
    assert tokens
    assert {float(token) for token in tokens} <= known


def save_chart(
    client: TestClient, base: str, revision: str, spec: dict[str, Any]
) -> dict[str, Any]:
    response = client.post(base + "/charts", json={"revisionId": revision, "spec": spec})
    assert response.status_code == 200, response.text
    return dict(response.json())


def preview_output(client: TestClient, base: str, board: str) -> dict[str, Any]:
    response = client.post(base + "/outputs/preview?dpi=300", json={"boardId": board})
    assert response.status_code == 200, response.text
    return dict(response.json())


def test_r20_paragraphs_annotations_and_workbook_reproduce_stored_results(tmp_path: Path) -> None:
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest["entries"]}
    specs: dict[str, tuple[dict[str, str], dict[str, Any]]] = {
        "R01": (
            {"sample": "animal", "group": "group", "value": "value"},
            {"summary": "mean_sd", "test": {"method": "welch_t", "alternative": "two-sided"}},
        ),
        "R05": (
            {"sample": "well", "group": "treatment", "value": "value"},
            {
                "kind": "bar_points",
                "summary": "mean_sd",
                "test": {"method": "one_way_anova", "comparisons": "dunnett"},
            },
        ),
        "R09": (
            {"sample": "animal", "group": "genotype", "factorB": "treatment", "value": "value"},
            {
                "kind": "factor_bar",
                "summary": "mean_sd",
                "test": {"method": "two_way_anova", "comparisons": "within_group"},
            },
        ),
        "R12": (
            {"sample": "animal", "group": "group", "x": "time_min", "value": "glucose"},
            {
                "kind": "xy",
                "summary": "mean_sem",
                "showPoints": False,
                "test": {
                    "method": "repeated_anova",
                    "comparisons": "per_time",
                    "adjustment": "sidak",
                },
            },
        ),
    }
    titles = [
        ("Welch's t-test", "Welch t 检验", "two-sided", "双侧"),
        ("One-way ANOVA", "单因素方差分析", "Dunnett", "Dunnett"),
        ("Two-way ANOVA", "双因素方差分析", "Holm", "Holm"),
        ("Repeated-measures ANOVA", "重复测量方差分析", "Šidák", "Šidák"),
    ]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        charts = []
        for entry in entries["R20"]["panels"]:
            mapping, spec = specs[entry]
            revision = applied(
                client,
                identifier,
                (FIXTURES / entries[entry]["file"]).read_bytes(),
                {"mapping": {**mapping, "experimentalUnit": mapping["sample"]}},
            )
            first = save_chart(client, base, revision, spec)
            repeated = save_chart(client, base, revision, spec)
            assert repeated["resultSha256"] == first["resultSha256"]
            assert repeated["analysis"] == first["analysis"]
            charts.append(first)
        response = client.post(
            base + "/figure-boards",
            json=figure(
                [chart["id"] for chart in charts],
                "ABCD",
                layout={"rows": 2, "cols": 2, "labelStyle": "journal"},
                canvas={"sizePreset": "journal_183"},
            ),
        )
        assert response.status_code == 200, response.text
        board = response.json()["id"]
        output = preview_output(client, base, board)
        repeated_output = preview_output(client, base, board)
        assert repeated_output["notes"] == output["notes"]
        assert repeated_output["manifest"] == output["manifest"]
        assert repeated_output["files"] == output["files"]
        notes = output["notes"]
        response = client.post(
            base + "/outputs",
            json={
                "token": repeated_output["token"],
                "notes": {**notes, "legendEn": "Manually entered value 9999."},
                "reviewedIncludedData": True,
            },
        )
        assert response.status_code == 200, response.text
        download = client.get(base + f"/outputs/{response.json()['id']}/download")
        assert download.status_code == 200
        plans = [
            client.get(base + f"/figure-boards/{board}/plans/{label}").json()["panels"][0]
            for label in "ABCD"
        ]
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        for filename in ("notes.en.txt", "notes.zh.txt", "Source Data.xlsx"):
            assert filename in archive.namelist()
        assert archive.read("notes.en.txt").startswith(b"Manually entered value 9999.")
        frozen = json.loads(archive.read("manifest.json"))
        workbook = archive.read("Source Data.xlsx")
        preview_file = next(f for f in output["files"] if f["name"] == "Source Data.xlsx")
        assert hashlib.sha256(workbook).hexdigest() == preview_file["sha256"]
        xlsx = load_workbook(io.BytesIO(workbook), read_only=True)
        assert xlsx.sheetnames == ["A", "B", "C", "D", "Stored analyses"]
        listed = list(xlsx["Stored analyses"].values)
        assert listed[0] == (
            "panel",
            "sheet",
            "chartId",
            "revisionId",
            "resultSha256",
            "method",
            "methodVersion",
            "source",
        )
        for i, (panel, chart, plan, expected) in enumerate(
            zip(frozen["panels"], charts, plans, titles, strict=True)
        ):
            label = panel["label"]
            (annotation,) = panel["statisticalAnnotations"]
            stored = json.loads(archive.read(annotation["source"]))
            assert told_analysis(stored["analysis"]) == chart["analysis"]
            assert annotation["generated"] is True
            assert annotation["resultSha256"] == chart["resultSha256"]
            assert annotation["groups"] == stored["analysis"]["groups"]
            expected_effects = stored["analysis"]["result"].get("effects", [])
            assert [
                {k: v for k, v in row.items() if k != "text"} for row in annotation["effects"]
            ] == [{k: row[k] for k in ("term", "statistic", "df", "p")} for row in expected_effects]
            for locale, title, option in zip(("En", "Zh"), expected[:2], expected[2:], strict=True):
                legend = notes["legend" + locale].split("\n\n")[i]
                methods = notes["methods" + locale].split("\n\n")[i]
                assert legend.startswith(label) and methods.startswith(label)
                assert title in methods and option in methods
                counts = [int(n) for n in re.findall(r"\bn = (\d+)\)", legend)]
                assert counts == [row["n"] for row in stored["analysis"]["groups"]]
                if label == "D":
                    assert "Greenhouse–Geisser" in methods
                    assert "SEM" in legend if locale == "En" else "标准误" in legend
                else:
                    assert "SD" in legend if locale == "En" else "标准差" in legend
                for prose in (legend, methods, annotation["text" + locale]):
                    assert_traceable(prose, stored)
            assert listed[i + 1] == (
                label,
                label,
                chart["id"],
                chart["revisionId"],
                chart["resultSha256"],
                stored["analysis"]["method"],
                stored["analysis"]["methodVersion"],
                annotation["source"],
            )
            rows = list(xlsx[label].values)
            source_rows = list(
                csv.DictReader(
                    io.StringIO(archive.read(f"panels/{label}-source.csv").decode("utf-8-sig"))
                )
            )
            assert rows[0] == ("Source observations",)
            assert rows[1] == tuple(panel["csvColumns"])
            position = rows[1].index("derivedValue")
            values = {p["observation"]["id"]: p["observation"]["value"] for p in stored["points"]}
            for actual, recorded in zip(rows[2 : 2 + len(source_rows)], source_rows, strict=True):
                assert actual[1] == recorded["id"]
                assert actual[position] == pytest.approx(values[recorded["id"]], rel=1e-15)
            heading = rows.index(("Plot values",))
            plot_records = [
                dict(zip(rows[heading + 1], row, strict=False)) for row in rows[heading + 2 :]
            ]
            for mark in plan["marks"]:
                plotted = [row for row in plot_records if row["markId"] == mark["id"]]
                assert plotted
                for key in ("x", "y", "x0", "x1", "y0", "y1", "error", "n"):
                    if key in mark:
                        expected_values = mark[key] if isinstance(mark[key], list) else [mark[key]]
                        assert [row[key] for row in plotted] == pytest.approx(
                            expected_values, rel=1e-15
                        )
        xlsx.close()


def test_a_package_is_written_while_the_table_can_be_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files with thousands of values take seconds: they are written in the export process,
    and the turn belongs to the next edit."""
    held: list[bool] = []
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        chart = save_chart(client, base, applied(client, identifier), {})
        board = client.post(base + "/figure-boards", json=figure([chart["id"]], "A")).json()["id"]
        turn = client.app.state.research.execution  # type: ignore[attr-defined]

        def apart(work: ResearchWork, function: Any, *args: Any) -> Any:
            assert function is data_files
            held.append(turn.locked())
            return work.exports.run(None, function, *args)

        monkeypatch.setattr(ResearchWork, "apart", apart)
        shown = preview_output(client, base, board)
        body = {"token": shown["token"], "notes": shown["notes"], "reviewedIncludedData": True}
        assert client.post(base + "/outputs", json=body).status_code == 200
    assert held == [False, False]


@pytest.mark.parametrize("step", ["preview", "package", "bundle"])
def test_a_project_deleted_for_good_before_its_output_is_kept_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        chart = save_chart(client, base, applied(client, identifier), {})
        board = client.post(base + "/figure-boards", json=figure([chart["id"]], "A")).json()["id"]
        shown = preview_output(client, base, board)
        name = "build_bundle" if step == "bundle" else "materialize"
        made = getattr(research_outputs, name)

        def then_deleted(*args: Any) -> Any:
            result = made(*args)
            assert client.delete(f"/api/v1/projects/{identifier}").status_code == 204
            purged = client.delete(f"/api/v1/recovery/projects/{identifier}")
            assert purged.status_code == 204, purged.text
            return result

        monkeypatch.setattr(research_outputs, name, then_deleted)
        reviewed = {"reviewedIncludedData": True}
        answer = {
            "preview": lambda: client.post(base + "/outputs/preview", json={"boardId": board}),
            "package": lambda: client.post(
                base + "/outputs",
                json={"token": shown["token"], "notes": shown["notes"], **reviewed},
            ),
            "bundle": lambda: client.post(
                base + "/outputs/bundle", json={"boardId": board, **reviewed}
            ),
        }[step]()
        assert (answer.status_code, answer.json()["code"]) == (404, "figure-not-found")


def test_correlation_annotation_follows_the_selected_saved_analysis(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        annotations = []
        for group in ("A", "B"):
            revision = applied(
                client, identifier, CSV.encode(), {"mapping": {**MAPPING, "value": "v"}}
            )
            saved = save_chart(
                client,
                base,
                revision,
                {
                    "kind": "xy",
                    "test": {"method": "pearson", "groups": [group], "alternative": "greater"},
                },
            )
            board = client.post(base + "/figure-boards", json={"panelChartIds": [saved["id"]]})
            assert board.status_code == 200, board.text
            preview = preview_output(client, base, board.json()["id"])
            (panel,) = preview["manifest"]["panels"]
            (annotation,) = panel["statisticalAnnotations"]
            result = saved["analysis"]["result"]
            assert annotation["chartId"] == saved["id"]
            for locale in ("En", "Zh"):
                text = annotation["text" + locale]
                assert_traceable(text, saved["analysis"])
                assert f"r = {result['estimate']['value']:.8g}" in text
                assert f"p = {result['p']:.8g}" in text
                assert ("one-sided, greater" if locale == "En" else "单侧，较大") in text
            annotations.append(annotation)
        assert annotations[0]["textEn"] != annotations[1]["textEn"]


@pytest.mark.parametrize(
    ("yates", "en", "zh"), [(True, "selected", "已选用"), (False, "disabled", "已关闭")]
)
def test_methods_use_the_recorded_yates_choice(yates: bool, en: str, zh: str) -> None:
    method = METHODS["chi_square"]
    analysis = {
        "method": method.key,
        "analysisUnit": "observation",
        "parameters": {"yates": yates},
        "result": method.compute(Inputs([], counts=((19, 2), (4, 12)), yates=yates)),
    }
    assert f"Yates correction {en}" in analysis_method(analysis, "en")
    assert f"Yates 校正{zh}" in analysis_method(analysis, "zh")


def test_workbook_names_and_text_remain_excel_safe() -> None:
    used = {"stored analyses"}
    names = [
        sheet_name(label, used) for label in ("Stored analyses", "A" * 35, "a" * 35, "B/:?*[]", "'")
    ]
    assert names == ["Stored analyses (2)", "A" * 31, "a" * 27 + " (2)", "B______", "Panel"]
    sheets = [(name, [["=1+1", "#N/A", -2.5]]) for name in names]
    result = load_workbook(io.BytesIO(workbook_bytes(sheets, "2026-12-06T00:00:00+00:00")))
    assert result.sheetnames == names
    for sheet in result:
        assert [(cell.value, cell.data_type) for cell in sheet[1]] == [
            ("=1+1", "s"),
            ("#N/A", "s"),
            (-2.5, "n"),
        ]
    result.close()


def test_box_plot_values_include_boxes_without_outliers() -> None:
    mark = {
        "kind": "box",
        "id": "box",
        "group": "Control",
        "position": 0,
        "low": 1,
        "q1": 2,
        "median": 3,
        "q3": 4,
        "high": 5,
        "outliers": [],
    }
    (row,) = plot_rows([mark])
    values = dict(zip(PLOT_COLUMNS, row[4:], strict=True))
    for key in ("position", "low", "q1", "median", "q3", "high"):
        assert values[key] == mark[key]


def test_caption_leaves_out_a_unit_nobody_named() -> None:
    chart = {
        "kind": "grouped_strip",
        "title": "",
        "unit": "unspecified",
        "scientific": compute_chart(prepared_csv("v\n1\n2\n"), ScientificChartSpec()),
    }
    assert "unspecified" not in chart_caption(chart, "en") + chart_caption(chart, "zh")
    assert "Values shown in mV" in chart_caption({**chart, "unit": "mV"}, "en")
