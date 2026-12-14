"""Journal sizing, colouring and labels in saved and exported FigureSpec v2 figures."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from test_figure_layout import artifact, figure
from test_figure_layout import saved as saved
from test_research_api import PLAN
from test_research_chart_api import applied

from labviz_api.figure_spec import FigureSpec
from labviz_api.refusals import PreparationError
from labviz_api.research_figure_render import render_board


def export_url(client: TestClient, base: str, body: dict[str, Any]) -> str:
    response = client.post(base, json=body)
    assert response.status_code == 200, response.text
    return f"{base}/{response.json()['id']}"


def png_size(png: bytes) -> tuple[int, int]:
    assert png.startswith(b"\x89PNG")
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


@pytest.mark.parametrize(
    ("preset", "width", "height"),
    [
        ("journal_89", 89 / 25.4, 89 / 25.4 * 5.5 / 14),
        ("journal_183", 183 / 25.4, 183 / 25.4 * 5.5 / 14),
        ("single_column", 14, 5.5),
        ("double_column", 14, 5.5),
    ],
)
def test_preset_dimensions(saved: Any, preset: str, width: float, height: float) -> None:
    client, base, ids = saved
    body = figure(ids, "AB", layout={"cols": 2}, canvas={"sizePreset": preset, "dpi": 120})
    png = artifact(client, export_url(client, base, body), "png")
    assert png_size(png) == (int(width * 120), int(height * 120))


@pytest.mark.parametrize(
    ("override", "width", "height"),
    [
        ({"height": 2.25}, 89 / 25.4, 2.25),
        ({"width": 4}, 4, 4 * 5.5 / 7),
        ({"width": 4, "height": 2.25}, 4, 2.25),
    ],
)
def test_journal_size_overrides_use_the_selected_unit(
    saved: Any, override: dict[str, float], width: float, height: float
) -> None:
    client, base, ids = saved
    canvas = {"sizePreset": "journal_89", "unit": "in", "dpi": 120, **override}
    png = artifact(client, export_url(client, base, figure(ids, "A", canvas=canvas)), "png")
    assert png_size(png) == (int(width * 120), int(height * 120))


def test_okabe_ito_applies_in_series_order_without_changing_grayscale(saved: Any) -> None:
    client, base, _ = saved
    project_id = base.split("/")[4]
    source = b"s,repeat,v,unit,g\n" + b"".join(
        f"s{i},1,{i + 1},mV,g{i}\n".encode() for i in range(8)
    )
    mapping = cast("dict[str, str]", PLAN["mapping"])
    plan = {**PLAN, "mapping": {**mapping, "group": "g"}}
    revision = applied(client, project_id, source, plan)
    chart = client.post(
        base.replace("figure-boards", "charts"),
        json={"revisionId": revision, "spec": {"kind": "grouped_strip"}},
    )
    assert chart.status_code == 200, chart.text
    body = figure([chart.json()["id"]], "A", palette={"categorical": "okabe_ito"})
    url = export_url(client, base, body)
    stored = client.get(url + "/plans/A").json()
    expected = [
        "#000000", "#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7",
    ]  # fmt: skip
    points = [mark for mark in stored["panels"][0]["marks"] if mark["kind"] == "points"]
    assert [mark["color"] for mark in points] == expected
    svg = artifact(client, url, "svg").decode()
    assert all(color in svg for color in expected)

    body["canvas"] = {"grayscale": True, "dpi": 72}
    okabe_gray = artifact(client, export_url(client, base, body), "png")
    body["palette"] = {"categorical": "blue_teal"}
    assert artifact(client, export_url(client, base, body), "png") == okabe_gray


@pytest.mark.parametrize(
    ("style", "show_title"), [("journal", True), ("journal", False), ("upper", True)]
)
def test_panel_label_and_title_in_svg(saved: Any, style: str, show_title: bool) -> None:
    client, base, ids = saved
    labels = "qrstuv" if style == "journal" and not show_title else "q"
    body = figure(
        ids,
        labels,
        layout={"cols": len(labels), "labelStyle": style, "labelTitle": show_title},
        canvas={"sizePreset": "journal_89"},
    )
    body["panels"][0]["title"] = "Panel readout"
    root = ET.fromstring(artifact(client, export_url(client, base, body), "svg"))
    text = {node.text: node for node in root.findall(".//{*}text")}
    if style == "upper":
        assert "Q · Panel readout" in text
        assert "Q" not in text
        return
    label = text["Q"]
    assert "font-weight: 700" in label.attrib["style"]
    axes = root.find(".//{*}clipPath/{*}rect")
    assert axes is not None
    assert float(label.attrib["x"]) == pytest.approx(float(axes.attrib["x"]))
    assert 8 <= float(label.attrib["y"]) < float(axes.attrib["y"])
    assert ("Panel readout" in text) is show_title


@pytest.mark.parametrize("palette", [{"sequential": "magma"}, {"diverging": "coolwarm"}])
@pytest.mark.parametrize("defer", [False, True])
def test_nondefault_gradient_palettes_are_refused(
    saved: Any, palette: dict[str, str], defer: bool
) -> None:
    client, base, ids = saved
    response = client.post(
        base, params={"deferArtifacts": defer}, json=figure(ids, "A", palette=palette)
    )
    assert response.status_code == 422, response.text
    assert response.json() == {
        "code": "figure-palette-gradients",
        "message": "Use viridis for the sequential palette and blue_red for the diverging palette.",
        "params": {},
    }


def test_export_renderer_refuses_a_figure_with_seven_panels() -> None:
    spec = FigureSpec.model_validate(figure(["chart"], "ABCDEF", layout={"rows": 2, "cols": 3}))
    # Editing a validated model in memory can bypass the Pydantic list limit.
    spec.panels.append(spec.panels[-1])
    with pytest.raises(PreparationError) as error:
        render_board([], spec)
    assert error.value.code == "figure-panel-limit"


def test_v24_fixture_and_prechange_spec_keep_their_png(saved: Any) -> None:
    client, base, ids = saved
    path = Path(__file__).resolve().parents[2] / "contracts/fixtures/v24/figure-spec.json"
    pair = json.loads(path.read_text(encoding="utf-8"))["roundTrip"][1]
    board, legacy = pair["v1"], pair["v2"]
    board["panelChartIds"] = ids
    for panel, chart_id in zip(legacy["panels"], ids, strict=True):
        panel["layers"][0]["chartId"] = chart_id
    assert artifact(client, export_url(client, base, legacy), "png") == artifact(
        client, export_url(client, base, board), "png"
    )

    prechange = figure(ids, "AB", layout={"cols": 2})
    explicit = deepcopy(prechange)
    explicit["canvas"] = {"sizePreset": "double_column", "dpi": 300}
    explicit["layout"]["labelStyle"] = "upper"
    assert artifact(client, export_url(client, base, prechange), "png") == artifact(
        client, export_url(client, base, explicit), "png"
    )
