from __future__ import annotations

import io
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
from matplotlib import rc_context
from matplotlib.figure import Figure
from test_figure_layout import figure
from test_figure_layout import saved as saved
from test_research_api import PLAN
from test_research_chart_api import applied

from labviz_api.preflight import inspect_figure, rounded_ticks
from labviz_api.research_store import ResearchStore


def errorbar() -> dict[str, Any]:
    return {
        "kind": "errorbar",
        "id": "interval:1",
        "group": "A",
        "x": [1],
        "y": [2],
        "error": [0.5],
        "axis": "y",
    }


def summary(statistic: str) -> dict[str, Any]:
    return {
        "kind": "summary",
        "id": "summary:1",
        "group": "A",
        "n": 2,
        "statistic": statistic,
        "x0": 0.8,
        "x1": 1.2,
        "y": 2,
    }


def points(group: str, color: str, y: float = 1) -> dict[str, Any]:
    return {
        "kind": "points",
        "id": f"points:{group}",
        "group": group,
        "color": color,
        "x": [1],
        "y": [y],
        "axis": "y",
        "opacity": 1,
    }


@pytest.fixture
def seed(request: pytest.FixtureRequest) -> dict[str, Any]:
    code = request.param
    native = (183 / 25.4, 3.0)
    narrow = code in {"category-text-overlap", "count-overlap", "provenance-overlap"}
    if narrow:
        native = (89 / 25.4, 3.0)
    chart = Figure(figsize=native)
    if narrow:
        # Leave both count lines on the page to isolate horizontal collisions.
        chart.subplots_adjust(bottom=0.22)
    ax = chart.subplots()
    ax.plot([0, 1], [1, 2], linewidth=0.1 if code == "stroke-too-thin" else 1)
    ax.set_title("Reference", fontsize=4 if code == "font-too-small" else 10)
    xscale = "category" if narrow else "linear"
    if code == "category-text-overlap":
        ax.set_xticks(
            [0.48, 0.52], ["Long category A\nobs=5, units=5", "Long category B\nobs=7, units=7"]
        )
    elif code == "count-overlap":
        ax.set_xticks([0.45, 0.55], ["A\nobs=5, units=5", "B\nobs=7, units=7"])
    elif code == "provenance-overlap":
        ax.set_xticks([0.5], ["Category A"])
        transform, vertical, horizontal = ax.get_xaxis_text1_transform(7)
        ax.text(
            0.5,
            0,
            "Input rows=5; revision=example",
            transform=transform,
            ha=horizontal,
            va=vertical,
        )
    marks, disclosures = [], []
    if code == "series-colors-close":
        marks = [points("A", "#ff0000"), points("B", "#9b8200")]
    elif code == "log-nonpositive":
        # Current saves refuse this plan; the diagnostic can also inspect frozen inputs.
        marks = [points("A", "#0072b2", y=0)]
    elif code == "errorbar-type-undisclosed":
        marks = [errorbar()]
    elif code == "sd-small-n":
        marks = [summary("mean_sd"), errorbar()]
        disclosures = ["Mean ± SD"]
        ax.text(0.5, 0.05, disclosures[0], transform=ax.transAxes)
    elif code == "bar-small-n-no-points":
        marks = [
            summary("mean"),
            {
                "kind": "rects",
                "shape": "bars",
                "id": "bar:1",
                "group": "A",
                "color": "#0072b2",
                "axis": "y",
                "x0": [0.8],
                "x1": [1.2],
            },
        ]
    artifacts = {}
    with rc_context(
        {"svg.fonttype": "none", "pdf.fonttype": 3 if code == "pdf-type3-font" else 42}
    ):
        for format in ("svg", "png", "pdf"):
            stream = io.BytesIO()
            chart.savefig(stream, format=format, dpi=150 if code == "raster-low-dpi" else 300)
            artifacts[format] = stream.getvalue()
    return {
        "native": native,
        "labels": ["A"],
        "sources": {},
        "provenance": code == "provenance-overlap",
        "width_mm": None,
        "tiff_dpi": 600,
        "plans": {
            "A": {
                "panels": [
                    {
                        "id": "A",
                        "marks": marks,
                        "legend": [],
                        "axes": {
                            "x": {"scale": xscale, "title": "", "ticks": []},
                            "y": {
                                "title": "Signal",
                                "scale": "log10" if code == "log-nonpositive" else "linear",
                                "ticks": [
                                    {"value": 2.5, "label": "2"},
                                    {"value": 5.0, "label": "5"},
                                ]
                                if code == "axis-label-rounded"
                                else [],
                            },
                        },
                    }
                ],
                "disclosures": disclosures,
            }
        },
        **artifacts,
    }


def test_shares_of_a_count_chart_are_no_rounded_labels() -> None:
    assert rounded_ticks([{"value": v, "label": f"{v}%"} for v in range(0, 101, 20)]) == []


@pytest.mark.parametrize(
    ("seed", "code"),
    [
        (code, code)
        for code in (
            "font-too-small",
            "stroke-too-thin",
            "pdf-type3-font",
            "raster-low-dpi",
            "series-colors-close",
            "errorbar-type-undisclosed",
            "sd-small-n",
            "log-nonpositive",
            "bar-small-n-no-points",
            "category-text-overlap",
            "axis-label-rounded",
        )
    ],
    indirect=["seed"],
)
def test_each_seed_has_only_its_own_finding(seed: dict[str, Any], code: str) -> None:
    report = inspect_figure(**seed)
    assert [item.code for item in report.findings] == [code]
    item = report.findings[0]
    assert item.zh and item.en and item.measured
    assert report.warning_count + report.note_count == 1
    assert item.panel == (None if code in {"pdf-type3-font", "raster-low-dpi"} else "A")


@pytest.mark.parametrize("seed", [None], indirect=True)
def test_reference_and_placement(seed: dict[str, Any]) -> None:
    report = inspect_figure(**seed)
    assert report.findings == []
    placed = inspect_figure(**(seed | {"width_mm": 89.0}))
    assert {item.code for item in placed.findings} == {"font-too-small"}
    assert placed.width_mm == 89
    assert placed.height_mm == pytest.approx(report.height_mm * 89 / 183)


@pytest.mark.parametrize(
    ("seed", "roles"),
    [
        ("count-overlap", {"count"}),
        ("provenance-overlap", {"category", "provenance"}),
    ],
    indirect=["seed"],
)
def test_overlap_measures_the_colliding_rows(seed: dict[str, Any], roles: set[str]) -> None:
    report = inspect_figure(**seed)
    assert [item.code for item in report.findings] == ["category-text-overlap"]
    assert set(report.findings[0].measured["roles"]) == roles


@pytest.mark.parametrize("preset", ["journal_89", "journal_183"])
def test_saved_journal_composition_is_clean_and_read_only(saved: Any, preset: str) -> None:
    client, base, ids = saved
    response = client.post(
        base,
        json=figure(
            ids,
            "AB",
            layout={"cols": 2, "labelStyle": "journal"},
            canvas={"sizePreset": preset},
            categoryCounts=False,
        ),
    )
    assert response.status_code == 200, response.text
    url = f"{base}/{response.json()['id']}"
    before = [client.get(url + suffix).content for suffix in ("", "/plans/A", "/artifact/pdf")]
    result = client.get(url + "/preflight")
    assert result.status_code == 200, result.text
    assert result.headers["Cache-Control"] == "no-store"
    body = result.json()
    assert body["findings"] == []
    assert body["warningCount"] == body["noteCount"] == 0
    assert body["unavailablePanels"] == []
    assert body["widthMm"] == int(preset.rsplit("_", 1)[-1])
    assert [
        client.get(url + suffix).content for suffix in ("", "/plans/A", "/artifact/pdf")
    ] == before


@pytest.mark.parametrize("seed", [None], indirect=True)
def test_resolution_when_enlarged_includes_on_demand_tiff(seed: dict[str, Any]) -> None:
    report = inspect_figure(**(seed | {"width_mm": 400.0}))
    observed = [
        item.measured["format"] for item in report.findings if item.code == "raster-low-dpi"
    ]
    assert observed == ["png", "tiff"]


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("kind", ["xy", "grouped_strip"])
def test_saved_seed_findings_use_only_drawn_disclosures(saved: Any, kind: str, named: bool) -> None:
    client, base, _ = saved
    project_id = base.split("/")[4]
    rows = b"s,repeat,v,unit,x\na,1,2,mV,1\nb,1,4,mV,1\n"
    if kind == "xy":
        rows += b"c,1,7,mV,2\nd,1,8,mV,2\ne,1,9,mV,2\n"
    revision = applied(
        client,
        project_id,
        rows,
        {**PLAN, "mapping": {**cast("dict[str, str]", PLAN["mapping"]), "x": "x"}},
    )
    chart = client.post(
        base.replace("figure-boards", "charts"),
        json={
            "revisionId": revision,
            "spec": {
                "kind": kind,
                "summary": "mean_sd",
                # As in the charts saved before figures named the kind of error bar.
                **({} if named else {"errorLabel": None}),
                **({"showPoints": False} if kind == "xy" else {}),
            },
        },
    )
    assert chart.status_code == 200, chart.text
    board = client.post(base, json=figure([chart.json()["id"]], "A"))
    assert board.status_code == 200, board.text
    response = client.get(f"{base}/{board.json()['id']}/preflight")
    assert response.status_code == 200, response.text
    findings = response.json()["findings"]
    undisclosed = [] if named else ["errorbar-type-undisclosed"]
    assert [item["code"] for item in findings] == [*undisclosed, "sd-small-n"]
    x = 1 if kind == "xy" else 0
    assert [(group["x"], group["n"]) for group in findings[-1]["measured"]["groups"]] == [(x, 2)]
    chart_url = f"{base.replace('figure-boards', 'charts')}/{chart.json()['id']}"
    single = client.get(chart_url + "/preflight")
    assert single.status_code == 200, single.text
    assert single.json()["findings"] == findings[-1:]


def test_the_tiff_of_a_figure_of_another_version_says_that_it_is_drawn_again(
    saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids = saved
    board = client.post(base, json=figure([ids[0]], "A")).json()["id"]

    def said(width: int) -> tuple[bool, bool]:
        # A report is kept for its width while the program runs, and so for one version.
        report = client.get(f"{base}/{board}/preflight?widthMm={width}").json()
        codes = [item["code"] for item in report["findings"]]
        draft = client.post(
            base.replace("figure-boards", "outputs") + "/preview?dpi=300", json={"boardId": board}
        )
        assert draft.status_code == 200, draft.text
        return "tiff-redrawn" in codes, "draws its TIFF again" in draft.text

    assert said(170) == (False, False)
    monkeypatch.setattr("labviz_api.research_figure_store.__version__", "0.0.0")
    assert said(171) == (True, True)
    # Versions before 2.7 stored neither the TIFF nor which of them drew the figure.
    monkeypatch.undo()
    with sqlite3.connect(client.app.state.settings.database_path) as connection:
        connection.execute(
            "UPDATE research_figure_artifacts "
            "SET scene_json=json_remove(scene_json, '$.labvizVersion') WHERE board_id=?",
            (board,),
        )
    assert said(172) == (True, True)


def test_saved_single_chart_is_clean_and_read_only(
    saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids = saved
    url = f"{base.replace('figure-boards', 'charts')}/{ids[0]}"
    snapshot = [client.get(url + suffix).content for suffix in ("", "/plan", "/artifact/pdf")]

    connect = ResearchStore.connect

    @contextmanager
    def read_only(store: ResearchStore) -> Iterator[sqlite3.Connection]:
        with connect(store) as connection:
            connection.execute("PRAGMA query_only=ON")
            yield connection

    monkeypatch.setattr(ResearchStore, "connect", read_only)
    response = client.get(url + "/preflight")
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    report = response.json()
    assert report["findings"] == report["unavailablePanels"] == []
    assert report["warningCount"] == report["noteCount"] == 0
    assert report["widthMm"] == pytest.approx(203.2)
    assert report["heightMm"] == pytest.approx(139.7)

    smaller = client.get(url + "/preflight", params={"widthMm": 89})
    assert smaller.status_code == 200, smaller.text
    placed = smaller.json()
    assert placed["widthMm"] == 89
    assert placed["heightMm"] == pytest.approx(report["heightMm"] * 89 / report["widthMm"])
    text = next(f for f in placed["findings"] if f["code"] == "font-too-small")
    assert text["measured"]["pt"] == pytest.approx(
        text["measured"]["nativePt"] * 89 / report["widthMm"]
    )
    enlarged = client.get(url + "/preflight", params={"widthMm": 300, "tiffDpi": 300})
    assert enlarged.status_code == 200, enlarged.text
    assert {
        f["measured"]["format"]
        for f in enlarged.json()["findings"]
        if f["code"] == "raster-low-dpi"
    } == {"png", "tiff"}
    assert [
        client.get(url + suffix).content for suffix in ("", "/plan", "/artifact/pdf")
    ] == snapshot


def test_single_preflight_reports_unknown_chart_like_other_chart_routes(saved: Any) -> None:
    client, base, _ = saved
    url = base.replace("figure-boards", "charts") + "/unknown"
    chart = client.get(url)
    report = client.get(url + "/preflight")
    assert report.status_code == chart.status_code == 404
    assert report.json()["code"] == chart.json()["code"] == "chart-not-found"
