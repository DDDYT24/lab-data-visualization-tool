"""One chart upright and lying: the same numbers and marks, drawn along the other axis."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from test_clear_layout import (
    CHARTS,
    CONDITIONS,
    LONG,
    TUKEY,
    collisions,
    doses,
    drawn_figure,
    marks_under,
    shown,
    table,
)
from test_figure_layout import figure
from test_group_order import TUMOUR, new_chart, tumour
from test_research_api import project, settings, unlock
from test_research_chart_api import applied

from labviz_api.engine.layers import LAYERS
from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.plan_notes import marked_plan
from labviz_api.plan_ticks import axis_position
from labviz_api.preflight import inspect_chart
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan
from labviz_api.render_plan_draw import NOTE, NOTE_LABEL
from labviz_api.research_chart_draft import LOOKS
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec
from labviz_api.research_figure_render import render_board
from labviz_api.research_figure_sources import scientific_source

FIXTURE: dict[str, Any] = json.loads(
    (Path(__file__).resolve().parents[2] / "contracts/fixtures/v24/plan-placement.json").read_text(
        encoding="utf-8"
    )
)
PAIRS = {pair["plan"]["source"]["kind"]: pair for pair in FIXTURE["lying"]}
LYING = {"orientation": "horizontal"}
ZH = [
    "对照组（溶剂处理，每日一次）",
    "低剂量化合物甲联合放射治疗四周",
    "高剂量化合物甲",
    "化合物甲联合 *in vivo* 抑制剂",
]
NAMED = {
    "short": lambda **o: CHARTS["three"](**o),
    "ten": lambda **o: CHARTS["ten"](**o),
    "long": lambda **o: new_chart(table(LONG), kind="violin", test=TUKEY, **o),
    "long-zh": lambda **o: new_chart(table(ZH), kind="bar_points", test=TUKEY, **o),
    "many": lambda **o: new_chart(
        table([f"Compound {i} with a long name of its own" for i in range(12)], 5),
        kind="box_points",
        **o,
    ),
    "factor": lambda **o: CHARTS["factor"](**o),
    "short-brackets": lambda **o: CHARTS["repeated"](**o),
    "thirty": lambda **o: CHARTS["thirty"](**o),
}
TURNED = [layer.kind for layer in LAYERS.values() if "orientation" in layer.options]


def test_the_kinds_with_groups_on_one_axis_can_lie_and_the_others_say_no() -> None:
    assert set(TURNED) == {
        layer.kind for layer in LAYERS.values() if layer.x_axis in {"group", "groupFactorB"}
    }
    for kind in LAYERS:
        spec: dict[str, Any] = {"kind": kind, **LYING}
        if LAYERS[kind].x_axis == "pairTimes":
            spec["pairTimes"] = ["before", "after"]
        if kind in TURNED:
            assert ScientificChartSpec.model_validate(spec).orientation == "horizontal"
            continue
        with pytest.raises(ValueError) as caught:
            ScientificChartSpec.model_validate(spec)
        error = caught.value.errors()[0]["ctx"]["error"]  # type: ignore[attr-defined]
        assert isinstance(error, PreparationError) and error.code == "chart-orientation-kind"


def test_an_upright_chart_says_nothing_of_it() -> None:
    result = CHARTS["three"]()
    assert "orientation" not in result["spec"]
    plan = marked_plan(result)
    assert "orientation" not in plan["panels"][0]
    stated = json.loads(RenderPlan.model_validate_json(json.dumps(plan)).model_dump_json())
    assert "orientation" not in stated["panels"][0]
    # Turning a chart reads no test again.
    assert "orientation" in LOOKS


@pytest.mark.parametrize("name", ["two", "three", "ten", "factor", "long"])
def test_both_orientations_have_the_same_numbers(name: str) -> None:
    upright, lying = CHARTS[name](), CHARTS[name](**LYING)
    assert lying["spec"].pop("orientation") == "horizontal"
    for result in (upright, lying):
        result.pop("resultSha256")
    assert lying == upright
    lying["spec"]["orientation"] = "horizontal"
    for result in (upright, lying):
        result["resultSha256"] = "0" * 64
    plans = [marked_plan(result) for result in (upright, lying)]
    (stand,), (lie,) = (deepcopy(plan["panels"]) for plan in plans)
    assert lie.pop("orientation") == "horizontal"
    assert lie["axes"]["x"].pop("domain") == stand["axes"]["x"].pop("domain")[::-1]
    # Marks, brackets, the value axis with its ticks, names and legend: all stated alike.
    assert lie == stand


def pixels(ax: Any, plan: dict[str, Any], places: list[list[float]], lying: bool) -> Any:
    """Where the fixture's axis positions are on the drawn plot, in pixels."""
    x, y = plan["panels"][0]["axes"]["x"], plan["panels"][0]["axes"]["y"]
    low, high = (axis_position(y["scale"], edge) for edge in y["domain"])
    first, last = x["domain"]
    shares = [((v - low) / (high - low), (c - first) / (last - first)) for v, c in places]
    return ax.transAxes.transform([share if lying else share[::-1] for share in shares])


def corners(ax: Any) -> Any:
    """Every point the drawn marks go through, in pixels."""
    paths = [line.get_path().transformed(line.get_transform()) for line in ax.lines]
    for item in [*ax.collections, *ax.patches]:
        many = item.get_paths() if item in ax.collections else [item.get_path()]
        paths += [path.transformed(item.get_transform()) for path in many]
    return np.concatenate([path.vertices for path in paths])


def panel_of(plan: dict[str, Any], marks: list[Any], notes: list[Any]) -> Any:
    alone = {**plan, "panels": [{**plan["panels"][0], "marks": marks, "notes": notes}]}
    drawing = Figure(figsize=(6, 4), dpi=100)
    ax = drawing.subplots()
    draw_plan(alone, target_figure=drawing, target_axis=ax)
    drawing.canvas.draw()
    return ax


@pytest.mark.parametrize("lying", [False, True], ids=["upright", "lying"])
@pytest.mark.parametrize("kind", TURNED)
def test_the_export_draws_every_mark_and_note_where_the_fixture_has_it(
    kind: str, lying: bool
) -> None:
    pair = PAIRS[kind]
    plan = pair["plan" if lying else "upright"]
    RenderPlan.model_validate_json(json.dumps(plan))
    panel = plan["panels"][0]
    assert panel["marks"] == pair["plan"]["panels"][0]["marks"]
    # The label of the shaded range keeps to the corner by the ends of the axes.
    corner = {**panel["notes"][2], "labelAt": pair["plan"]["panels"][0]["notes"][2]["labelAt"]}
    notes = [*panel["notes"][:2], corner, *panel["notes"][3:]]
    assert notes == pair["plan"]["panels"][0]["notes"]
    for mark in panel["marks"]:
        ax = panel_of(plan, [mark], [])
        drawn = corners(ax)
        for place in pixels(ax, plan, pair["marks"][mark["id"]], lying):
            assert np.abs(drawn - place).max(axis=1).min() < 1e-6, mark["id"]
    ax = panel_of(plan, [], panel["notes"])
    if lying:
        # The first group is at the top, and values grow to the right.
        assert ax.yaxis_inverted() and not ax.xaxis_inverted()
        names = [text.get_text().split("\n")[0] for text in ax.get_yticklabels()]
        assert names == ["Control", "High dose", "Low dose"]
        assert ax.get_xlabel() == panel["axes"]["y"]["title"] and not ax.get_ylabel()
    want = pair["notes"]
    lines = {line.get_label(): line for line in ax.lines}
    bracket = lines[f"{NOTE_LABEL}4"]
    got = bracket.get_transform().transform(bracket.get_xydata())
    assert np.allclose(got, pixels(ax, plan, want["bracket"], lying))
    for index, place, axis in (
        (0, [want["hline"], 0.0], 0),
        (1, [want["hline"], want["vline"]], 1),
    ):
        line = lines[f"{NOTE_LABEL}{index}"]
        ends = line.get_transform().transform(line.get_xydata())
        side = axis if lying else 1 - axis
        assert np.allclose(ends[:, side], pixels(ax, plan, [place], lying)[0][side])
        # Across the whole plot.
        assert np.ptp(ends[:, 1 - side]) == pytest.approx(ax.bbox.size[1 - side])
    (rect,) = ax.patches
    assert np.allclose(
        rect.get_window_extent().get_points(),
        np.sort(pixels(ax, plan, want["rect"], lying), axis=0),
    )
    texts = {text.get_text(): text for text in ax.texts}
    gap = NOTE["labelGap"] * ax.figure.dpi / 72
    for words, place in (
        ("peak", want["text"]),
        ("window", want["rect"][0]),
        ("p < 0.01", want["bracketLabel"]),
    ):
        x, y = pixels(ax, plan, [place], lying)[0]
        box = texts[words].get_window_extent()
        if words == "peak":
            assert (box.x0 + box.x1) / 2 == pytest.approx(x, abs=1)
        elif words == "window":
            shaded = rect.get_window_extent()
            assert shaded.x0 <= box.x0 and box.x1 <= shaded.x1
            assert shaded.y0 <= box.y0 and box.y1 <= shaded.y1
        elif lying:
            # Right of the bracket and along it.
            assert box.x0 - x == pytest.approx(gap, abs=1.5)
            assert (box.y0 + box.y1) / 2 == pytest.approx(y, abs=1)
            assert box.height > box.width
        else:
            assert box.y0 - y == pytest.approx(gap, abs=1.5)
            assert (box.x0 + box.x1) / 2 == pytest.approx(x, abs=1)


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize("name", NAMED)
def test_a_lying_chart_keeps_its_parts_apart(
    monkeypatch: pytest.MonkeyPatch, name: str, locale: str
) -> None:
    result = NAMED[name](locale=locale, title="Tumour volume 肿瘤体积", **LYING)
    plan = marked_plan(result)

    def look(figure: Any, renderer: Any) -> None:
        ax = figure.axes[0]
        assert collisions(figure, renderer) == []
        if (legend := ax.get_legend()) is not None:
            box = legend.get_window_extent(renderer)
            assert marks_under(ax, box, renderer) == [] and box.y0 >= ax.bbox.y1
        for text in shown(ax.texts):
            assert marks_under(ax, text.get_window_extent(renderer), renderer) == []
        # Every group is named beside its row, from the top down, with its count.
        names = ax.get_yticklabels()
        wanted = [tick["label"] for tick in plan["panels"][0]["axes"]["x"]["ticks"]]
        assert [
            "".join(text.get_text().replace("*", "").replace("·", "").split()) for text in names
        ] == ["".join(label.replace("*", "").split()) for label in wanted]
        middles = [text.get_window_extent(renderer) for text in names]
        assert all(a.y0 > b.y0 for a, b in zip(middles, middles[1:], strict=False))
        assert all(box.x1 < ax.bbox.x0 for box in middles)
        # The names take no more than their share, so that the plot keeps the larger part.
        assert ax.bbox.width > 0.55 * figure.bbox.width
        assert ax.bbox.height > 0.5 * figure.bbox.height

    drawn_figure(monkeypatch, lambda: draw_plan(plan, formats=("png",)), look)


@pytest.mark.parametrize("name", ["short", "long", "long-zh", "many"])
def test_a_lying_chart_passes_the_check_or_is_warned_of(name: str) -> None:
    result = NAMED[name](**LYING)
    plan = marked_plan(result)
    artifacts = draw_plan(plan)
    found = {}
    for width in (40.0, 89.0, 183.0):
        report = inspect_chart(
            plan=plan,
            sources={},
            svg=artifacts["svg"],
            png=artifacts["png"],
            pdf=artifacts["pdf"],
            width_mm=width,
            tiff_dpi=600,
        )
        found[width] = {finding.code for finding in report.findings}
    assert "category-text-overlap" not in found[40.0] | found[89.0] | found[183.0]
    assert found[183.0] == set()
    # Scaled to 40 mm its letters are too small to read.
    assert found[40.0]


def test_the_check_reads_the_names_beside_a_lying_chart() -> None:
    plan = marked_plan(NAMED["short"](**LYING))
    artifacts = draw_plan(plan)
    svg = artifacts["svg"].decode()
    # Two names pushed onto each other.
    names = plan["panels"][0]["axes"]["x"]["ticks"]
    places = [
        svg[: svg.index(tick["label"].split("\n")[0] + "<")]
        .rsplit("translate(", 1)[1]
        .split(")")[0]
        for tick in names[:2]
    ]
    crowded = svg.replace(places[1], places[0]).encode()
    report = inspect_chart(
        plan=plan,
        sources={},
        svg=crowded,
        png=artifacts["png"],
        pdf=artifacts["pdf"],
        width_mm=None,
        tiff_dpi=600,
    )
    assert "category-text-overlap" in {finding.code for finding in report.findings}


def test_wide_values_below_a_lying_plot_leave_room_for_each_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = marked_plan(NAMED["ten"](**LYING))
    axis = plan["panels"][0]["axes"]["y"]
    axis["ticks"] = [{"value": v, "label": f"{v}{'0' * 6}"} for v in range(0, 2001, 250)]

    def look(figure: Any, renderer: Any) -> None:
        # Every second one, also when the room is measured again.
        written = [text.get_text()[:-6] for text in shown(figure.axes[0].get_xticklabels())]
        assert written == ["0", "500", "1000", "1500", "2000"]
        assert collisions(figure, renderer) == []

    drawn_figure(monkeypatch, lambda: draw_plan(plan, formats=("png",)), look)


def test_a_chart_saved_before_the_rule_lies_with_the_new_layout() -> None:
    plan = marked_plan(CHARTS["three"](wording=None, **LYING))
    assert plan["geometry"]["layout"] == "clear-text-v1"


def test_a_figure_refuses_a_lying_chart_as_a_panel_and_as_a_layer() -> None:
    stand, lie = (scientific_source(CHARTS["three"](**o), "r") for o in ({}, LYING))
    one = FigureSpec.model_validate(figure(["one"], "A"))
    assert render_board([stand], one, draft=True)[0]["png"]
    for sources, layers in (([lie], None), ([stand], [[stand, lie]])):
        with pytest.raises(PreparationError) as caught:
            render_board(sources, one, layers=layers, draft=True)
        assert caught.value.code == "figure-panel-horizontal"


def test_the_api_draws_saves_and_refuses_lying_charts(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        revision = applied(client, base.split("/")[-2], tumour(), {"mapping": TUMOUR})

        def made(**spec: Any) -> Any:
            return client.post(f"{base}/charts", json={"revisionId": revision, "spec": spec})

        chart = made(kind="bar_points", test=TUKEY, **LYING).json()
        assert chart["spec"]["orientation"] == "horizontal"
        plan = client.get(f"{base}/charts/{chart['id']}/plan").json()
        assert plan["panels"][0]["orientation"] == "horizontal"
        for kind in ("png", "svg", "pdf", "tiff"):
            assert client.get(f"{base}/charts/{chart['id']}/artifact/{kind}").status_code == 200
        assert client.get(f"{base}/charts/{chart['id']}/preflight").json()["findings"] == []
        refused = made(kind="xy", **LYING)
        assert (refused.status_code, refused.json()["code"]) == (422, "chart-orientation-kind")
        conditions = {**CONDITIONS, "groups": ["Vehicle", "Drug 1", "Drug 10"], "rows": []}
        conditions["rows"] = [{"label": "Drug", "groups": ["Drug 1", "Drug 10"]}]
        refused = made(kind="bar_points", conditions=conditions, **LYING)
        assert refused.json()["code"] == "chart-orientation-conditions"
        assert made(kind="bar_points", conditions=conditions).status_code == 200
        # Saved at once or drawn later: a figure never takes it.
        for deferred in (False, True):
            refused = client.post(
                f"{base}/figure-boards",
                params={"deferArtifacts": deferred},
                json=figure([chart["id"]], "A"),
            )
            assert (refused.status_code, refused.json()["code"]) == (
                422,
                "figure-panel-horizontal",
            )
        assert client.get(f"{base}/figure-boards").json()["boards"] == []


def test_doses_are_drawn_from_the_top_down() -> None:
    plan = marked_plan(new_chart(table(doses(4)), kind="grouped_strip", **LYING))
    axis = plan["panels"][0]["axes"]["x"]
    assert axis["domain"][0] > axis["domain"][1]
    assert [tick["value"] for tick in axis["ticks"]] == [0, 1, 2, 3]
