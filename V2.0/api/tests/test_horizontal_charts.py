"""One chart upright and lying: the same numbers and marks, drawn along the other axis."""

from __future__ import annotations

import json
import random
import re
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from test_bound_brackets import bracket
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
from test_figure_moves import Editor, apply
from test_group_order import TUMOUR, new_chart, prepared, tumour
from test_reproduction_bundle import same, saved_bundle
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_template_difference import Lab, plan_of, source

from labviz_api.engine.layers import LAYERS
from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.plan_notes import mark_levels, marked_plan
from labviz_api.plan_ticks import axis_position
from labviz_api.preflight import inspect_chart
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan
from labviz_api.render_plan_draw import NOTE, NOTE_LABEL
from labviz_api.research_chart_draft import LOOKS
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec
from labviz_api.research_figure_render import figure_inches, render_board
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


def crossed(groups: int, levels: int, label: str = "p", **spec: Any) -> dict[str, Any]:
    """Groups with their levels, every level compared within its group."""
    chance = random.Random(groups)
    rows = [
        f"s{g}{level}{i},Group {g},Level {level},{500 + 150 * level + chance.gauss(0, 60):.1f}"
        for g in range(groups)
        for level in range(levels)
        for i in range(6)
    ]
    mapping = {"sample": "id", "experimentalUnit": "id", "group": "g", "factorB": "f", "value": "v"}
    return new_chart(
        prepared("\n".join(["id,g,f,v", *rows]).encode(), mapping),
        kind="factor_strip",
        test={"method": "two_way_anova", "comparisons": "within_group"},
        marks={"label": label},
        **spec,
    )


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
    "six-by-two": lambda **o: crossed(6, 2, **o),
    "eight-by-two": lambda **o: crossed(8, 2, **o),
    "six-by-three": lambda **o: crossed(6, 3, **o),
    "ten-by-two-stars": lambda **o: crossed(10, 2, "stars", **o),
}
TURNED = [layer.kind for layer in LAYERS.values() if "orientation" in layer.options]


def test_the_kinds_with_groups_on_one_axis_can_lie_and_the_others_say_no() -> None:
    # A heat map has names on both axes: turning it would only exchange them.
    assert {*TURNED, "heat_grid"} == {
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
            box = text.get_window_extent(renderer)
            # On no mark and no bracket, and inside the plot along the groups.
            assert marks_under(ax, box, renderer) == []
            assert ax.bbox.y0 <= box.y0 and box.y1 <= ax.bbox.y1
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


@pytest.mark.parametrize(
    ("groups", "levels", "fits", "drawn", "heights"),
    [
        (3, 2, "all", 3, 1),
        (6, 2, "all", 6, 2),
        (8, 2, "all", 8, 2),
        (6, 3, "all", 18, 6),
        # More labels than have room: those with the first level, or none, as in upright charts.
        (6, 5, "control", 24, 8),
        (24, 4, "none", 0, 0),
    ],
)
def test_labels_that_would_meet_stand_at_different_heights(
    groups: int, levels: int, fits: str, drawn: int, heights: int
) -> None:
    result = crossed(groups, levels, **LYING)
    assert (result["spec"]["marks"]["show"], result["marksFit"]) == ("all", fits)
    assert len(mark_levels(result, fits, "chart")) == heights
    assert len(marked_plan(result)["panels"][0].get("notes", [])) == drawn


@pytest.mark.parametrize("label", ["p", "stars"])
def test_the_room_beside_a_lying_plot_does_not_wait_for_the_test(label: str) -> None:
    result = crossed(8, 2, label, **LYING)
    waiting = {key: value for key, value in result.items() if key not in {"analysis", "marksFit"}}
    axes = [marked_plan(chart)["panels"][0]["axes"] for chart in (waiting, result)]
    assert axes[0] == axes[1]


@pytest.mark.parametrize("name", ["short", "long", "long-zh", "many", "eight-by-two"])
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


EGFR = "Phosphorylated EGFR in tumour lysates"


@pytest.mark.parametrize(
    "name",
    [
        "Phosphorylated EGFR (fold of vehicle, normalised)",
        f"{EGFR}, normalised to total protein (fold of the vehicle)",
        f"{EGFR} after four weeks, normalised to total protein and loading (fold of vehicle)",
        f"{EGFR} *in vivo*, normalised to its volume (10^{{3}} mm^{{3}}, V_{{0}} = 1)",
        "磷酸化表皮生长因子受体相对表达量（以总蛋白归一化，倍数）",
        "磷酸化EGFR相对表达量（以GAPDH归一化，相对于溶剂对照组的倍数），第28天取材，肿瘤裂解液，"
        "Western blot定量，每组八只小鼠，三次独立重复实验的平均值",
        "Volume\n(mm^{3})",
    ],
)
def test_a_long_name_of_the_values_leaves_a_lying_plot_its_width(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    widths = []

    def look(figure: Any, renderer: Any, title: str) -> None:
        ax = figure.axes[0]
        widths.append(ax.bbox.width)
        assert collisions(figure, renderer) == []
        text = ax.xaxis.label
        # All of it, on lines within the plot; a line break of its own stays.
        said, wanted = (
            "".join(words.replace("*", "").split()) for words in (text.get_text(), title)
        )
        assert said == wanted
        assert text.get_text().count("\n") >= title.count("\n")
        assert text.get_window_extent(renderer).width <= 1.05 * ax.bbox.width

    for title in ("Volume", name):
        plan = marked_plan(CHARTS["long"](valueTitle=title, **LYING))
        with monkeypatch.context() as patch:
            drawn_figure(
                patch,
                partial(draw_plan, plan, formats=("png",)),
                partial(look, title=title),
            )
    assert widths[1] >= 0.99 * widths[0]


def test_a_chart_saved_before_the_rule_lies_with_the_new_layout() -> None:
    plan = marked_plan(CHARTS["three"](wording=None, **LYING))
    assert plan["geometry"]["layout"] == "clear-text-v1"


def bars(kind: str = "bar_points", **spec: Any) -> dict[str, Any]:
    return scientific_source(new_chart(table(doses(3)), kind=kind, test=TUKEY, **spec), "r")


def board(ids: str = "AB", **fields: Any) -> FigureSpec:
    side_by_side = {"rows": 1, "cols": len(ids)}
    return FigureSpec.model_validate(figure(list(ids.lower()), ids, layout=side_by_side, **fields))


def panels_of(files: dict[str, bytes]) -> list[dict[str, Any]]:
    """What the saved plan of each panel says, in the order of the figure."""
    named = sorted(name for name in files if name.startswith("plan:"))
    return [json.loads(files[name])["panels"][0] for name in named]


def element(scene: dict[str, Any], kind: str, panel: str, index: int | None = None) -> Any:
    return next(
        e["box"]
        for e in scene["elements"]
        if (e["kind"], e["panel"], e["index"]) == (kind, panel, index)
    )


def test_a_lying_and_an_upright_panel_stand_in_one_figure() -> None:
    sources = [bars(), bars(**LYING)]
    files, scene = render_board(sources, board())
    stand, lie = panels_of(files)
    assert "orientation" not in stand and lie["orientation"] == "horizontal"
    # The same marks and comparisons; only the room for the brackets is that of each panel.
    assert lie["marks"] == stand["marks"]
    said = [[(note["label"], note["x"]) for note in panel["notes"]] for panel in (lie, stand)]
    assert said[0] == said[1] and len(said[0]) == 3
    # What the error bars are stands below either plot: with the groups, or with the values.
    assert (stand["axes"]["x"].pop("title"), stand["axes"]["y"].pop("title")) == (
        "Mean ± SD",
        "volume",
    )
    assert (lie["axes"]["x"].pop("title"), lie["axes"]["y"].pop("title")) == (
        "",
        "volume\nMean ± SD",
    )
    assert lie["axes"]["y"]["scale"] == stand["axes"]["y"]["scale"]
    assert lie["axes"]["y"]["domain"][0] == stand["axes"]["y"]["domain"][0] == 0
    drawn = render_board(sources, board(), draft=True)[1]
    for label, lying in (("A", False), ("B", True)):
        plot, groups, values = (element(drawn, k, label) for k in ("panel", "xAxis", "yAxis"))
        beside, below = (groups, values) if lying else (values, groups)
        assert beside[0] + beside[2] <= plot[0] + 0.01
        assert below[1] >= plot[1] + plot[3] - 0.01
        # What a click finds: the groups stand in columns, or in rows from the top down.
        across, along = ("cy", "cx") if lying else ("cx", "cy")
        marks = [mark for mark in scene["marks"] if mark["panel"] == label]
        places = [
            [
                mark[across]
                for mark in marks
                if round(mark["x"]) == group and mark["kind"] == "point"
            ]
            for group in range(3)
        ]
        assert all(places)
        assert max(places[0]) < min(places[1]) and max(places[1]) < min(places[2])
        # The larger of two values is higher up, or further right.
        low, high = (
            f([m for m in marks if m["kind"] == "point"], key=lambda m: m["y"]) for f in (min, max)
        )
        assert (high[along] > low[along]) is lying


def test_a_figure_of_charts_from_before_the_layout_rule_takes_it_with_a_lying_one() -> None:
    stand, lie = (bars(wording=None, **o) for o in ({}, LYING))
    files, _ = render_board([stand, stand], board())
    assert "layout" not in json.loads(files["plan:A"])["geometry"]
    files, _ = render_board([stand, lie], board())
    assert json.loads(files["plan:B"])["geometry"]["layout"] == "clear-text-v1"
    # Its values are written as the plan states them.
    drawn = set(re.findall(r">([^<>]+)</text>", files["svg"].decode()))
    ticks = panels_of(files)[1]["axes"]["y"]["ticks"]
    assert len(ticks) > 3 and {tick["label"] for tick in ticks} <= drawn


def test_panels_share_an_axis_only_with_panels_that_lie_the_same_way() -> None:
    lying = [bars(**LYING), bars("box_points", **LYING)]
    for mode in ("shared_y", "shared_x", "shared_xy"):
        files, _ = render_board(lying, board(axisMode=mode))
        one, two = (panel["axes"] for panel in panels_of(files))
        for name in {"shared_xy": "xy"}.get(mode, mode[-1]):
            assert one[name]["domain"] == two[name]["domain"]
        assert one["x"]["domain"][0] > one["x"]["domain"][1]
        with pytest.raises(PreparationError) as caught:
            render_board([lying[0], bars()], board(axisMode=mode), draft=True)
        assert caught.value.code == "figure-incompatible-axis"


def test_layers_of_one_panel_lie_the_same_way() -> None:
    violin, box, upright = bars("violin", **LYING), bars("box_points", **LYING), bars("box_points")
    body = board("A").model_dump(by_alias=True, mode="json")
    body["panels"][0]["layers"].append({"kind": "chart", "chartId": "b"})
    spec = FigureSpec.model_validate(body)
    files, _ = render_board([violin], spec, layers=[[violin, box]])
    (panel,) = panels_of(files)
    assert panel["orientation"] == "horizontal"
    assert panel["axes"]["x"]["domain"][0] > panel["axes"]["x"]["domain"][1]
    assert {mark.get("layer", 0) for mark in panel["marks"]} == {0, 1}
    with pytest.raises(PreparationError) as caught:
        render_board([violin], spec, layers=[[violin, upright]], draft=True)
    assert caught.value.code == "figure-layer-axis"


OWN_NOTES: list[dict[str, Any]] = [
    {"kind": "text", "x": 1.6, "y": 850, "text": "Note"},
    {"kind": "hline", "value": 700, "label": ""},
    {"kind": "vline", "value": 1.5, "label": ""},
    {"kind": "rect", "x": [0.2, 0.7], "y": [300, 500], "label": ""},
    {"kind": "bracket", "x": [0, 1], "y": 800, "label": "n.s."},
]


@pytest.mark.parametrize("index", range(len(OWN_NOTES)))
def test_a_note_of_a_lying_panel_lands_where_it_was_dropped(index: int) -> None:
    source = scientific_source(new_chart(table(doses(3)), kind="bar_points", **LYING), "r")
    spec = board("A")
    body = spec.panels[0].model_dump(by_alias=True) | {"annotations": OWN_NOTES}
    spec.panels[0] = type(spec.panels[0]).model_validate(body)
    view = Editor({"a": source})
    before = element(view.draw(spec), "note", "A", index)
    # Up and to the left: across its line only, for a line and a bracket.
    moved = {"hline": (1, 0), "bracket": (1, 0), "vline": (0, 1)}.get(
        OWN_NOTES[index]["kind"], (1, 1)
    )
    part = ("note", "A", index)
    change = view.move(spec, part, (-0.05, -0.04))["change"]
    after = element(view.draw(apply(spec, part, change)), "note", "A", index)
    wide, tall = 7.2 * 25.4, 4.0 * 25.4
    assert (after[0] - before[0]) * wide == pytest.approx(-0.05 * moved[0] * wide, abs=0.5)
    assert (after[1] - before[1]) * tall == pytest.approx(-0.04 * moved[1] * tall, abs=0.5)
    # Thrown off the page it stops inside the plot, which the figure still takes.
    for far in ((1.0, 1.0), (-1.0, -1.0)):
        assert view.draw(apply(spec, part, view.move(spec, part, far)["change"]))["elements"]


@pytest.mark.parametrize("scale", ["linear", "log10"])
def test_the_other_parts_of_lying_panels_land_where_they_were_dropped(scale: str) -> None:
    sources = {
        "a": bars("grouped_strip", **LYING),
        "b": scientific_source(NAMED["factor"](**LYING), "r"),
        "c": bars(),
    }
    spec = board("ABC", canvas={"sizePreset": "journal_183"})
    test = sources["a"]["scientific"]["analysis"]
    bound = bracket(
        chartId="a",
        labelStyle="p",
        pair=["Dose 0", "Dose 1"],
        method=test["method"],
        comparisonMethod=test["result"]["comparisons"]["method"],
    ).model_dump(by_alias=True, mode="json")
    body = spec.panels[0].model_dump(by_alias=True)
    body |= {"annotations": [bound], "axes": {"y": {"scale": scale}}}
    spec.panels[0] = type(spec.panels[0]).model_validate(body)
    view = Editor(sources)
    parts = [e for e in view.draw(spec)["elements"] if e["reach"] is not None]
    kinds = {(e["kind"], e["panel"]) for e in parts}
    assert {("note", "A"), ("legend", "B")} < kinds and any(k == "columnEdge" for k, _ in kinds)
    wide, tall = (side * 25.4 for side in figure_inches(spec))
    for before in parts:
        part = (before["kind"], before["panel"], before["index"])
        left, right, up, down = before["reach"]
        by = (min(max(-0.02, left), right), min(max(0.03, up), down))
        after = element(view.draw(apply(spec, part, view.move(spec, part, by)["change"])), *part)
        assert (after[0] - before["box"][0] - by[0]) * wide == pytest.approx(0, abs=0.5), part
        assert (after[1] - before["box"][1] - by[1]) * tall == pytest.approx(0, abs=0.5), part


def test_brackets_of_a_lying_panel_have_room_along_its_width() -> None:
    def drawn(rows: int, cols: int) -> tuple[float, float]:
        """The size of the p-values, and where the values end."""
        spec = board(
            "ABC", canvas={"sizePreset": "custom", "width": 183, "height": 180, "unit": "mm"}
        )
        spec.layout.rows, spec.layout.cols = rows, cols
        files = render_board([bars(**LYING)] * 3, spec)[0]
        sizes = re.findall(r"font-size: ([\d.]+)px[^>]*>p [&=]", files["svg"].decode())
        assert len(sizes) == 9
        return min(map(float, sizes)), panels_of(files)[0]["axes"]["y"]["domain"][1]

    # Narrow panels keep readable p-values; flat ones are not drawn half empty. Values end at 915.
    (narrow, _), (flat, end) = drawn(1, 3), drawn(3, 1)
    assert narrow >= 8 and flat >= 8
    assert end < 1.4 * 915


def test_a_long_note_on_a_lying_panel_is_broken_into_lines() -> None:
    words = "A long note somebody wrote about these groups and what it means for the next one"
    spec = board("AB", canvas={"sizePreset": "journal_183"})
    note = {"kind": "text", "x": 1, "y": 500, "text": words}
    body = spec.panels[1].model_dump(by_alias=True) | {"annotations": [note]}
    spec.panels[1] = type(spec.panels[1]).model_validate(body)
    plain = scientific_source(new_chart(table(doses(3)), kind="bar_points", **LYING), "r")
    view = Editor({"a": bars(), "b": plain})
    elements = view.draw(spec)
    (x, _, wide, tall), plot = element(elements, "note", "B", 0), element(elements, "panel", "B")
    assert plot[0] <= x and x + wide <= plot[0] + plot[2] and tall > 0.05
    assert words not in view.files(spec)["svg"].decode()


def test_a_wider_column_shows_more_of_the_names_beside_a_lying_plot() -> None:
    sources = [bars(), scientific_source(NAMED["many"](**LYING), "r")]

    def name(*ratios: int) -> str:
        spec = board("AB", canvas={"sizePreset": "journal_183"})
        spec.layout.column_ratios = list(ratios)
        svg = render_board(sources, spec)[0]["svg"].decode()
        return str(re.findall(r">(Com[^<]*)<", svg)[0])

    assert len(name(1, 3)) > len(name(1, 1)) > len(name(3, 1))


def test_the_api_draws_and_saves_lying_charts_and_figures_of_them(tmp_path: Path) -> None:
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
        upright = made(kind="bar_points", test=TUKEY).json()
        kept = []
        # Saved at once or drawn later.
        for deferred in (False, True):

            def saved(**fields: Any) -> Any:
                return client.post(
                    f"{base}/figure-boards",
                    params={"deferArtifacts": deferred},  # noqa: B023
                    json=figure(
                        [chart["id"], upright["id"]],
                        "AB",
                        layout={"rows": 1, "cols": 2},
                        **fields,
                    ),
                )

            answer = saved()
            assert answer.status_code in (200, 201, 202), answer.text
            kept.append(answer.json()["id"])
            refused = saved(axisMode="shared_y")
            assert (refused.status_code, refused.json()["code"]) == (
                422,
                "figure-incompatible-axis",
            )
        boards = client.get(f"{base}/figure-boards").json()["boards"]
        assert len(boards) == 2
        # The checks before submission read the finished files: every name and number is in them.
        report = client.get(f"{base}/figure-boards/{kept[0]}/preflight")
        assert report.status_code == 200, report.text
        assert report.json()["findings"] == []


def test_a_saved_lying_chart_is_the_same_when_it_is_opened_again(tmp_path: Path) -> None:
    def seen(client: TestClient, base: str, chart: str) -> list[Any]:
        paths = ("", "/plan", "/artifact/png", "/artifact/svg", "/artifact/pdf")
        answers = [client.get(f"{base}/charts/{chart}{path}") for path in paths]
        assert {answer.status_code for answer in answers} == {200}
        return [answer.content for answer in answers]

    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        revision = applied(client, base.split("/")[-2], tumour(), {"mapping": TUMOUR})
        spec = {"kind": "box_points", "test": TUKEY, "marks": {}, **LYING}
        chart = client.post(f"{base}/charts", json={"revisionId": revision, "spec": spec}).json()
        before = seen(client, base, chart["id"])
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        assert seen(client, base, chart["id"]) == before
        # Going on from what was saved: another title, and it still lies.
        saved = client.get(f"{base}/charts/{chart['id']}").json()["spec"]
        body = {"revisionId": revision, "spec": {**saved, "title": "Again"}}
        later = client.post(f"{base}/charts", json=body).json()
        old, new = (json.loads(seen(client, base, key)[1]) for key in (chart["id"], later["id"]))
        assert new["panels"][0].pop("title") == "Again" != old["panels"][0].pop("title")
        assert new["panels"] == old["panels"] and new["panels"][0]["orientation"] == "horizontal"


def test_a_mixed_figure_is_computed_again_and_drawn_on_newer_data(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        lab = Lab(client)
        first = lab.chart("R05", source("R05"), kind="bar_points")
        lying = lab.post(
            "/charts",
            {"revisionId": first["revisionId"], "spec": first["spec"] | LYING},
        )
        board = lab.board([first, lying])
        assert len(same(saved_bundle(lab, board, tmp_path))) == 4

        shorter = b"\n".join(source("R05").splitlines()[:-1])
        revision = applied(client, lab.project, shorter, plan_of("R05"))
        spec = client.get(f"{lab.base}/figure-boards/{board}").json()["spec"]
        redrawn = lab.post("/figure-redraws", {"figure": spec, "revisionId": revision})
        assert (redrawn["redrawn"], redrawn["kept"]) == (["A", "B"], [])
        again = lab.post("/figure-boards", redrawn["figure"])["id"]
        ways = [
            client.get(f"{lab.base}/figure-boards/{again}/plans/{panel}")
            .json()["panels"][0]
            .get("orientation")
            for panel in "AB"
        ]
        assert ways == [None, "horizontal"]


def test_a_template_edited_to_lie_gives_its_chart_and_its_figure(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        lab = Lab(client)
        template = lab.template(lab.board([lab.chart("R05", source("R05"))]))
        file = client.get(f"{lab.base}/templates/{template['id']}").json()

        def turned(value: Any) -> Any:
            if isinstance(value, list):
                return [turned(item) for item in value]
            if not isinstance(value, dict):
                return value
            lies = LYING if "jitterSeed" in value else {}
            return {key: turned(item) for key, item in value.items()} | lies

        assert turned(file) != file
        sent = json.dumps(turned(file)).encode()
        kept = client.post(f"{lab.base}/templates/import", content=sent).json()["id"]
        check = lab.preview(kept, [source("R05")]).json()
        assert check["figureReady"]
        made = lab.apply(check)
        assert made["boardId"]
        [chart] = made["chartIds"]
        plan = client.get(f"{lab.base}/charts/{chart}/plan").json()
        assert plan["panels"][0]["orientation"] == "horizontal"


def test_doses_are_drawn_from_the_top_down() -> None:
    plan = marked_plan(new_chart(table(doses(4)), kind="grouped_strip", **LYING))
    axis = plan["panels"][0]["axes"]["x"]
    assert axis["domain"][0] > axis["domain"][1]
    assert [tick["value"] for tick in axis["ticks"]] == [0, 1, 2, 3]
