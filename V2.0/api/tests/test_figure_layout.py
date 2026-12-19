"""FigureSpec v2 saved as a board: layouts up to six panels, axis controls and annotations."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from time import perf_counter
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient
from PIL import Image, TiffImagePlugin
from test_research_api import project, settings, unlock
from test_research_figure_board import charts

from labviz_api.figure_spec import FigureSpec, panel_cells
from labviz_api.main import create_app
from labviz_api.plan_axes import axis_position
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan
from labviz_api.research_figure_render import (
    BOTTOM,
    FONT_FAMILIES,
    GAPS,
    TEXT_PAD_POINTS,
    check_figure,
)
from labviz_api.research_tiff import encode_tiff

MOSAIC = ["AAB", "CDE", "CDF"]


def figure(ids: list[str], labels: str, **extra: Any) -> dict[str, Any]:
    return {
        "schemaVersion": 2,
        "panels": [
            {
                "id": f"p{index + 1}",
                "label": label,
                "layers": [{"kind": "chart", "chartId": ids[index % len(ids)]}],
            }
            for index, label in enumerate(labels)
        ],
        **extra,
    }


@pytest.fixture
def saved(tmp_path: Path) -> Any:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        ids = [item["id"] for item in charts(client, identifier)]
        yield client, f"/api/v1/projects/{identifier}/research/figure-boards", ids


def test_cells_of_grid_and_mosaic() -> None:
    grid = FigureSpec.model_validate(figure(["c"], "ABCDE", layout={"rows": 2, "cols": 3}))
    assert panel_cells(grid) == [
        (0, 0, 1, 1),
        (0, 1, 1, 1),
        (0, 2, 1, 1),
        (1, 0, 1, 1),
        (1, 1, 1, 1),
    ]
    mosaic = FigureSpec.model_validate(
        figure(["c"], "ABCDEF", layout={"kind": "mosaic", "rows": 3, "cols": 3, "mosaic": MOSAIC})
    )
    assert panel_cells(mosaic) == [
        (0, 0, 1, 2),
        (0, 2, 1, 1),
        (1, 0, 2, 1),
        (1, 1, 2, 1),
        (1, 2, 1, 1),
        (2, 2, 1, 1),
    ]


@pytest.mark.parametrize(
    ("labels", "layout"),
    [
        ("ABC", {"rows": 1, "cols": 3}),
        ("ABCDE", {"rows": 2, "cols": 3}),
        ("ABCDEF", {"kind": "mosaic", "rows": 3, "cols": 3, "mosaic": MOSAIC}),
    ],
)
def test_three_five_and_six_panels_save_and_reopen(
    saved: Any, labels: str, layout: dict[str, Any]
) -> None:
    client, base, ids = saved
    response = client.post(base, json=figure(ids, labels, layout=layout, title="Layout"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["spec"]["schemaVersion"] == 2 and body["composed"] is True
    assert [panel["label"] for panel in body["panels"]] == list(labels)
    assert [panel["chartId"] for panel in body["panels"]] == [
        ids[index % len(ids)] for index in range(len(labels))
    ]
    url = base + "/" + body["id"]
    assert client.get(url).json() == body
    for label in labels:
        plan = RenderPlan.model_validate_json(client.get(f"{url}/plans/{label}").content)
        assert plan.panels[0].id == label
    assert client.get(url + "/artifact/png").content.startswith(b"\x89PNG")
    listed = client.get(base).json()["boards"]
    assert listed[0]["spec"]["schemaVersion"] == 2


def test_a_v1_board_is_still_stored_as_v1_and_headed_by_its_label(saved: Any) -> None:
    client, base, ids = saved
    plain = client.post(base, json={"panelChartIds": ids}).json()
    assert plain["spec"]["schemaVersion"] == 1
    plan = json.loads(client.get(f"{base}/{plain['id']}/plans/B").content)
    assert plan["panels"][0]["title"].startswith("B · ")


def test_a_log_axis_and_a_bracket_reach_the_stored_plan(saved: Any) -> None:
    client, base, ids = saved

    def stored(spec: dict[str, Any]) -> dict[str, Any]:
        response = client.post(base, json=spec)
        assert response.status_code == 200, response.text
        return dict(json.loads(client.get(f"{base}/{response.json()['id']}/plans/A").content))

    plain = stored(figure(ids, "A"))
    logged_spec = figure(ids, "A")
    logged_spec["panels"][0]["axes"] = {"y": {"scale": "log10"}}
    logged = stored(logged_spec)["panels"][0]
    low, high = logged["axes"]["y"]["domain"]
    middle = (low * high) ** 0.5
    left, right = logged["axes"]["x"]["domain"]
    first, second = left + (right - left) / 4, right - (right - left) / 4
    noted_spec = figure(ids, "A")
    noted_spec["panels"][0]["axes"] = {"y": {"scale": "log10"}}
    noted_spec["panels"][0]["annotations"] = [
        {"kind": "bracket", "x": [first, second], "y": middle, "label": "p < 0.01"},
        {"kind": "hline", "value": middle, "label": "limit"},
    ]
    plan = stored(noted_spec)
    RenderPlan.model_validate_json(json.dumps(plan))
    panel = plan["panels"][0]
    assert panel["axes"] == logged["axes"] and panel["axes"]["y"]["scale"] == "log10"
    assert panel["axes"]["x"] == plain["panels"][0]["axes"]["x"]
    bracket, line = panel["notes"]
    assert bracket["kind"] == "bracket"
    assert line == {"kind": "hline", "value": middle, "label": "limit"}
    assert axis_position("log10", bracket["foot"]) < axis_position("log10", middle)
    assert panel["marks"] == plain["panels"][0]["marks"]
    assert "notes" not in plain["panels"][0] and "notes" not in logged
    assert len({plan["planHash"], plain["planHash"]}) == 2


def test_label_style_and_canvas_reach_the_export(saved: Any) -> None:
    client, base, ids = saved
    spec = figure(
        ids,
        "AB",
        layout={"rows": 1, "cols": 2, "labelStyle": "lower"},
        canvas={"sizePreset": "custom", "width": 180, "height": 80, "unit": "mm", "dpi": 150},
    )
    body = client.post(base, json=spec).json()
    plan = json.loads(client.get(f"{base}/{body['id']}/plans/B").content)
    assert plan["panels"][0]["title"].startswith("b · ") and plan["panels"][0]["id"] == "B"
    png = client.get(f"{base}/{body['id']}/artifact/png").content
    width, height = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    # Matplotlib truncates the pixel size: 1062.99 px wide is 1062.
    assert (width, height) == (int(180 / 25.4 * 150), int(80 / 25.4 * 150))


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (
            {"layers": [{"kind": "scatter", "encoding": {"x": "a", "y": "b"}}]},
            "figure-layer-unsupported",
        ),
        ({"annotations": [{"kind": "hline", "value": 1e12}]}, "annotation-outside"),
        ({"axes": {"x": {"scale": "log10"}}}, "axis-control-category"),
    ],
)
def test_refused_figures(saved: Any, change: dict[str, Any], code: str) -> None:
    client, base, ids = saved
    spec = figure(ids, "A")
    spec["panels"][0] |= change
    response = client.post(base, json=spec)
    assert response.status_code == 422, response.text
    assert response.json()["code"] == code
    assert client.get(base).json()["boards"] == []


def test_a_shared_axis_refuses_a_scale_on_it_and_an_unknown_palette_is_refused(saved: Any) -> None:
    client, base, ids = saved
    spec = figure([ids[0]], "AB", layout={"rows": 1, "cols": 2}, axisMode="shared_y")
    spec["panels"][0]["axes"] = {"y": {"scale": "log10"}}
    assert client.post(base, json=spec).json()["code"] == "figure-shared-axis-control"
    other = figure(ids, "A", palette={"categorical": "neon"})
    assert client.post(base, json=other).json()["code"] == "figure-palette-unknown"


def test_the_deferred_path_builds_a_six_panel_figure(saved: Any) -> None:
    client, base, ids = saved
    layout = {"kind": "mosaic", "rows": 3, "cols": 3, "mosaic": MOSAIC}
    response = client.post(
        base, params={"deferArtifacts": True}, json=figure(ids, "ABCDEF", layout=layout)
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert [panel["label"] for panel in body["panels"]] == list("ABCDEF")
    deadline = perf_counter() + 120
    while perf_counter() < deadline:
        view = client.get(base + "/" + body["id"]).json()
        if view["artifactState"] in ("ready", "failed"):
            break
    assert view["artifactState"] == "ready", view
    assert client.get(f"{base}/{body['id']}/plans/F").status_code == 200


@pytest.mark.parametrize("defer", [False, True])
def test_a_seventh_panel_is_refused_before_the_figure_is_saved(saved: Any, defer: bool) -> None:
    client, base, ids = saved
    spec = figure(ids, "ABCDEFG", layout={"rows": 2, "cols": 4})
    response = client.post(base, params={"deferArtifacts": defer}, json=spec)
    assert response.status_code == 422, response.text
    assert response.json() == {
        "code": "figure-panel-limit",
        "message": "A figure supports up to 6 panels.",
        "params": {},
    }
    assert client.get(base).json()["boards"] == []


@pytest.mark.parametrize("body", [[], "x", 3, {"schemaVersion": "2"}, {"schemaVersion": 3}])
def test_a_body_that_is_no_figure_is_a_422(saved: Any, body: Any) -> None:
    client, base, _ = saved
    assert client.post(base, json=body).status_code == 422


@pytest.mark.parametrize(
    ("style", "first"), [("lower", "a: "), ("none", "Panel 1: "), ("journal", "A: ")]
)
def test_output_notes_name_panels_as_the_figure_draws_them(
    saved: Any, style: str, first: str
) -> None:
    client, base, ids = saved
    spec = figure(ids, "AB", layout={"rows": 1, "cols": 2, "labelStyle": style})
    board = client.post(base, json=spec).json()["id"]
    project_url = base.rsplit("/", 1)[0]
    preview = client.post(project_url + "/outputs/preview", json={"boardId": board})
    assert preview.status_code == 200, preview.text
    notes = preview.json()["notes"]
    assert notes["legendEn"].startswith(first) and notes["methodsEn"].startswith(first)


def test_the_deferred_save_refuses_what_the_figure_alone_decides(saved: Any) -> None:
    client, base, ids = saved
    spec = figure([ids[0]], "AB", layout={"rows": 1, "cols": 2}, axisMode="shared_y")
    spec["panels"][0]["axes"] = {"y": {"scale": "log10"}}
    response = client.post(base, params={"deferArtifacts": True}, json=spec)
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "figure-shared-axis-control"
    assert client.get(base).json()["boards"] == []


def test_a_deferred_build_the_plan_refuses_keeps_its_reason_and_is_not_retried(saved: Any) -> None:
    client, base, ids = saved
    spec = figure(ids, "A")
    spec["panels"][0]["annotations"] = [{"kind": "hline", "value": 1e12, "label": "far"}]
    response = client.post(base, params={"deferArtifacts": True}, json=spec)
    assert response.status_code == 202, response.text
    url = base + "/" + response.json()["id"]
    deadline = perf_counter() + 120
    while perf_counter() < deadline:
        view = client.get(url).json()
        if view["artifactState"] in ("ready", "failed"):
            break
    assert view["artifactState"] == "failed", view
    assert view["artifactRefusal"] == "annotation-outside"
    assert view["artifactRefusalParams"] == {}
    assert "Retry" not in view["artifactError"]
    retried = client.post(url + "/retry")
    assert retried.status_code == 422, retried.text
    assert retried.json()["code"] == "figure-build-refused"


def test_duplicating_a_project_copies_a_v2_figure_onto_the_copied_charts(saved: Any) -> None:
    client, base, ids = saved
    client.post(base, json=figure(ids, "ABC", layout={"rows": 1, "cols": 3}))
    identifier = base.split("/")[4]
    response = client.post(f"/api/v1/projects/{identifier}/duplicate")
    assert response.status_code == 200, response.text
    copy = response.json()["projectId"]
    copied_base = base.replace(identifier, copy)
    (copied,) = client.get(copied_base).json()["boards"]
    copied_charts = {
        chart["id"]
        for chart in client.get(f"/api/v1/projects/{copy}/research/charts").json()["charts"]
    }
    layers = [panel["layers"][0]["chartId"] for panel in copied["spec"]["panels"]]
    assert copied["spec"]["schemaVersion"] == 2 and len(layers) == 3
    assert set(layers) <= copied_charts and not set(layers) & set(ids)
    png = client.get(f"{copied_base}/{copied['id']}/artifact/png")
    assert png.content.startswith(b"\x89PNG")


def test_a_v2_figure_that_v1_can_express_makes_a_template(saved: Any) -> None:
    client, base, ids = saved
    body = client.post(base, json=figure(ids, "AB", layout={"rows": 1, "cols": 2})).json()
    assert body["spec"]["schemaVersion"] == 2
    project_url = base.rsplit("/", 1)[0]
    response = client.post(project_url + "/templates", json={"boardId": body["id"], "name": "T"})
    assert response.status_code == 200, response.text


def test_a_template_is_refused_for_a_v2_figure(saved: Any) -> None:
    client, base, ids = saved
    body = client.post(base, json=figure(ids, "ABC", layout={"rows": 1, "cols": 3})).json()
    project_url = base.rsplit("/", 1)[0]
    response = client.post(project_url + "/templates", json={"boardId": body["id"], "name": "T"})
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "reuse-figure-unsupported"


@pytest.mark.parametrize(
    ("extra", "refused"),
    [
        ({"layout": {"kind": "grid", "rows": 1, "cols": 6}, "canvas": {"dpi": 300}}, False),
        ({"layout": {"kind": "grid", "rows": 1, "cols": 6}, "canvas": {"dpi": 1200}}, True),
        ({"canvas": {"sizePreset": "custom", "width": 180, "height": 120, "dpi": 1200}}, False),
        ({"canvas": {"sizePreset": "custom", "width": 1000, "height": 1000, "dpi": 1200}}, True),
    ],
)
def test_a_figure_too_large_to_draw_is_refused(extra: dict[str, Any], refused: bool) -> None:
    count = extra.get("layout", {}).get("cols", 1)
    spec = FigureSpec.model_validate(figure(["c"], "ABCDEF"[:count], **extra))
    if refused:
        with pytest.raises(PreparationError) as caught:
            check_figure(spec)
        assert caught.value.code == "figure-canvas-too-large"
    else:
        check_figure(spec)


def artifact(client: TestClient, url: str, kind: str) -> bytes:
    response = client.get(f"{url}/artifact/{kind}")
    assert response.status_code == 200, response.text
    return bytes(response.content)


def assert_text_is_text(pdf: bytes, svg: bytes) -> None:
    """Journals refuse Type 3 fonts, and outlined SVG text cannot be edited."""
    assert b"/Type3" not in pdf and b"/FontFile2" in pdf
    assert b"<text" in svg


@pytest.mark.parametrize("version", [1, 2])
def test_exports_keep_text_and_leave_the_provenance_footer_off(saved: Any, version: int) -> None:
    client, base, ids = saved
    body = {"panelChartIds": ids} if version == 1 else figure(ids, "AB", layout={"cols": 2})
    board = client.post(base, json=body).json()
    assert board["spec"]["schemaVersion"] == version
    url = f"{base}/{board['id']}"
    svg = artifact(client, url, "svg")
    assert_text_is_text(artifact(client, url, "pdf"), svg)
    assert b"Input rows=" not in svg
    # The footer's text stays in the panel plan and the output notes.
    plan = json.loads(client.get(f"{url}/plans/A").content)
    assert plan["disclosures"][0].startswith("Input rows=")


def assert_lzw_tiff(payload: bytes, dpi: int, inches: tuple[float, float]) -> None:
    with Image.open(io.BytesIO(payload)) as image:
        assert isinstance(image, TiffImagePlugin.TiffImageFile)
        assert image.tag_v2[259] == 5  # TIFF Compression = LZW
        assert image.tag_v2[296] == 2  # resolution unit = inch
        assert image.info["dpi"] == pytest.approx((dpi, dpi))
        assert image.size == tuple(int(side * dpi) for side in inches)
        image.load()


def test_tiff_zeros_alignment_padding_without_touching_strips() -> None:
    image = Image.new("RGBA", (1, 6), "white")
    stream = io.BytesIO()
    image.save(stream, "TIFF", compression="tiff_lzw", dpi=(320, 320))
    payload = bytearray(stream.getvalue())
    start = TiffImagePlugin.ImageFileDirectory_v2(bytes(payload[:8])).next
    stream.seek(start)
    directory = TiffImagePlugin.ImageFileDirectory_v2()
    directory.load(stream)
    (offset,) = directory[TiffImagePlugin.STRIPOFFSETS]
    (size,) = directory[TiffImagePlugin.STRIPBYTECOUNTS]
    assert offset + size == start - 1

    class EncodedFigure:
        def savefig(self, output: io.BytesIO, **kwargs: Any) -> None:
            output.write(payload)

    payload[start - 1] = 0xA5
    result = encode_tiff(EncodedFigure(), 320, background="white")
    assert result == payload[: start - 1] + b"\0" + payload[start:]


def test_chart_and_board_tiff_resolution(saved: Any) -> None:
    client, base, ids = saved
    chart = base.replace("figure-boards", "charts") + f"/{ids[0]}/artifact/tiff"
    direct = client.get(chart)
    assert direct.status_code == 200 and direct.headers["content-type"] == "image/tiff"
    assert_lzw_tiff(direct.content, 600, (8, 5.5))
    spec = figure(
        ids,
        "A",
        canvas={"sizePreset": "custom", "width": 4, "height": 3, "unit": "in", "dpi": 300},
        title=r"*Time* t^{2}",
    )
    board = client.post(base, json=spec)
    assert board.status_code == 200, board.text
    url = f"{base}/{board.json()['id']}/artifact/tiff"
    for dpi in (300, 1200):
        response = client.get(url, params={"dpi": dpi})
        assert response.status_code == 200, (
            response.text[:200] if response.status_code != 200 else ""
        )
        assert_lzw_tiff(response.content, dpi, (4, 3))
        if dpi == 300:
            png = artifact(client, url.rsplit("/artifact", 1)[0], "png")
            with (
                Image.open(io.BytesIO(png)) as native,
                Image.open(io.BytesIO(response.content)) as tiff,
            ):
                assert tiff.tobytes() == native.tobytes()
    for invalid in ("299", "1201", "NaN", "300.5", "", "2e3"):
        for endpoint in (chart, url):
            refused = client.get(endpoint, params={"dpi": invalid})
            assert refused.status_code == 422 and refused.json()["code"] == "tiff-dpi"


def test_composed_rich_title_is_editable(saved: Any) -> None:
    client, base, ids = saved
    spec = figure(ids, "AB", layout={"cols": 2}, title=r"生长 *Growth* \Delta T^{2}")
    board = client.post(base, json=spec)
    assert board.status_code == 200, board.text
    url = f"{base}/{board.json()['id']}"
    svg = artifact(client, url, "svg")
    assert_text_is_text(artifact(client, url, "pdf"), svg)
    assert b">Growth</text>" in svg and "Δ</text>".encode() in svg
    assert b"@font-face" in svg and "生长".encode() in svg
    assert b"font-style: italic" in svg and b"T^{2}" not in svg
    outputs = base.rsplit("/", 1)[0] + "/outputs"
    preview = client.post(outputs + "/preview?dpi=320", json={"boardId": board.json()["id"]}).json()
    saved_output = client.post(
        outputs,
        json={
            "token": preview["token"],
            "notes": preview["notes"],
            "reviewedIncludedData": True,
        },
    )
    assert saved_output.status_code == 200, saved_output.text
    bundle = client.get(f"{outputs}/{saved_output.json()['id']}/download")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        archived = archive.read("figure.tiff")
        assert_lzw_tiff(archived, 320, (14, 5.5))
        (preview_tiff,) = [entry for entry in preview["files"] if entry["name"] == "figure.tiff"]
        assert preview_tiff["sha256"] == hashlib.sha256(archived).hexdigest()
        assert archived == client.get(url + "/artifact/tiff?dpi=320").content
        assert archive.read("figure.svg") == svg
        assert archive.read("figure.pdf") == artifact(client, url, "pdf")


def test_the_provenance_footer_can_be_drawn(saved: Any) -> None:
    client, base, ids = saved
    board = client.post(base, json=figure(ids, "A", provenanceOnFigure=True)).json()
    assert b"Input rows=" in artifact(client, f"{base}/{board['id']}", "svg")


def test_research_chart_exports_keep_text(saved: Any) -> None:
    client, base, ids = saved
    url = base.replace("figure-boards", "charts") + f"/{ids[0]}"
    assert_text_is_text(artifact(client, url, "pdf"), artifact(client, url, "svg"))


def test_a_chosen_font_reaches_every_text_of_the_figure(saved: Any) -> None:
    from matplotlib import font_manager

    client, base, ids = saved
    board = client.post(
        base, json=figure(ids, "AB", layout={"cols": 2}, title="Dose", fontFamily="Times New Roman")
    ).json()
    url = f"{base}/{board['id']}"
    svg = artifact(client, url, "svg").decode()
    families = re.findall(r"font-family: ([^;\"]+)", svg)
    assert families and all(family.startswith("'Times New Roman'") for family in families)
    pdf = artifact(client, url, "pdf")
    assert b"/Type3" not in pdf
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError:
        return  # The CI runner has no Times New Roman; Windows checks the embedded font.
    assert set(re.findall(rb"/BaseFont /[A-Z]{6}\+(\w+)", pdf)) == {b"TimesNewRomanPSMT"}


def test_chinese_labels_embed_their_glyphs_in_the_svg(saved: Any) -> None:
    client, base, ids = saved
    board = client.post(base, json=figure(ids, "A", title="剂量反应")).json()
    url = f"{base}/{board['id']}"
    svg = artifact(client, url, "svg")
    assert_text_is_text(artifact(client, url, "pdf"), svg)
    assert b"@font-face" in svg and "剂量反应".encode() in svg
    assert b"font-family: 'Noto Sans SC'" in svg


def test_a_chosen_font_keeps_its_place_beside_chinese_labels(saved: Any) -> None:
    client, base, ids = saved
    body = figure(ids, "A", title="剂量反应 Dose", fontFamily="Times New Roman")
    url = f"{base}/{client.post(base, json=body).json()['id']}"
    svg = artifact(client, url, "svg").decode()
    families = re.findall(r"font-family: ([^;\"]+)", svg)
    assert families and all(
        family.startswith("'Times New Roman', 'Noto Sans SC'") for family in families
    )
    # Chinese glyphs come from the CJK font, the rest from the chosen one.
    assert b"NotoSansSC" in artifact(client, url, "pdf")


def test_research_chart_with_chinese_labels_keeps_text(saved: Any) -> None:
    client, base, ids = saved
    charts_url = base.replace("figure-boards", "charts")
    revision = client.get(f"{charts_url}/{ids[1]}").json()["revisionId"]
    created = client.post(charts_url, json={"revisionId": revision, "spec": {"title": "剂量"}})
    assert created.status_code == 200, created.text
    url = f"{charts_url}/{created.json()['id']}"
    svg = artifact(client, url, "svg")
    assert_text_is_text(artifact(client, url, "pdf"), svg)
    assert b"@font-face" in svg and b"font-family: 'Noto Sans SC'" in svg


def test_every_figure_font_has_its_matplotlib_families() -> None:
    fonts = get_args(FigureSpec.model_fields["font_family"].annotation)
    assert set(FONT_FAMILIES) == set(fonts)


def test_the_count_line_can_be_left_out(saved: Any) -> None:
    client, base, ids = saved

    def ticks(spec: dict[str, Any]) -> list[str]:
        board = client.post(base, json=spec).json()
        plan = json.loads(client.get(f"{base}/{board['id']}/plans/A").content)
        return [tick["label"] for tick in plan["panels"][0]["axes"]["x"]["ticks"]]

    counted, plain = ticks(figure(ids, "A")), ticks(figure(ids, "A", categoryCounts=False))
    assert all("\nobs=" in label for label in counted)
    assert plain == [label.split("\n")[0] for label in counted]


@pytest.mark.parametrize(
    "extra",
    [
        {"fontFamily": "Arial"},
        {"categoryCounts": False},
        {"provenanceOnFigure": True},
        {"fitTable": "below"},
    ],
)
def test_a_template_is_refused_for_what_v1_cannot_draw(saved: Any, extra: dict[str, Any]) -> None:
    client, base, ids = saved
    body = client.post(base, json=figure(ids, "AB", layout={"cols": 2}, **extra)).json()
    project_url = base.rsplit("/", 1)[0]
    response = client.post(project_url + "/templates", json={"boardId": body["id"], "name": "T"})
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "reuse-figure-unsupported"
    assert "font choice" in response.json()["message"]


def drawn_layout(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, base: str, body: dict[str, Any]
) -> dict[str, Any]:
    """The subplot parameters and each panel's frame and text extent as the export draws them."""
    from matplotlib.figure import Figure

    seen: list[dict[str, Any]] = []
    original = Figure.savefig

    def capture(figure: Any, *args: Any, **kwargs: Any) -> Any:
        if not seen:
            renderer = figure.canvas.get_renderer()
            seen.append(
                {
                    "bottom": figure.subplotpars.bottom,
                    "hspace": figure.subplotpars.hspace,
                    "pad": TEXT_PAD_POINTS * figure.dpi / 72,
                    "boxes": [(ax.bbox.frozen(), ax.get_tightbbox(renderer)) for ax in figure.axes],
                }
            )
        return original(figure, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Figure, "savefig", capture)
        response = client.post(base, json=body)
    assert response.status_code == 200, response.text
    return seen[0]


def test_without_the_footer_the_bottom_margin_fits_the_text(
    saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids = saved
    layout = drawn_layout(monkeypatch, client, base, figure(ids, "AB", layout={"cols": 2}))
    lowest = min(tight.y0 for _, tight in layout["boxes"])
    assert layout["bottom"] < BOTTOM[1]
    # Nothing is cut off, and no more than the pad is left under the lowest text.
    assert 0 <= lowest <= layout["pad"] + 1


def test_without_the_footer_rows_close_up_without_overlapping(
    saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids = saved
    body = figure(ids, "ABCD", layout={"rows": 2, "cols": 2})
    layout = drawn_layout(monkeypatch, client, base, body)
    assert layout["hspace"] < GAPS[1]
    frames = [frame.y0 for frame, _ in layout["boxes"]]
    upper = [tight for frame, tight in layout["boxes"] if frame.y0 > min(frames)]
    lower = [tight for frame, tight in layout["boxes"] if frame.y0 == min(frames)]
    assert min(box.y0 for box in upper) > max(box.y1 for box in lower)


def test_with_the_footer_the_layout_is_unchanged(
    saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids = saved
    body = figure(ids, "ABCD", layout={"rows": 2, "cols": 2}, provenanceOnFigure=True)
    layout = drawn_layout(monkeypatch, client, base, body)
    assert layout["bottom"] == pytest.approx(BOTTOM[2])
    assert layout["hspace"] == pytest.approx(GAPS[1])
