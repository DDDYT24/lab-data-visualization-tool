"""Curves above each other: how far they are lifted, and what the plan states of it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_figure_layout import figure
from test_reproduction_bundle import same, saved_bundle
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_template_difference import Lab, checked, lab, plan_of, second_batch, source

from labviz_api.clear_layout import spread
from labviz_api.engine.layers.offset_lines import found_step, round_number
from labviz_api.figure_spec import FigureSpec
from labviz_api.plan_axes import apply_axis_controls
from labviz_api.plan_notes import marked_plan
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan
from labviz_api.render_plan_draw import END_NAME
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_render import render_board
from labviz_api.research_outputs import chart_caption

__all__ = ["lab"]

FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v29-offset-lines-plan.json"
X = list(range(0, 50, 5))
HILL = [0, 0, 1, 6, 9, 6, 1, 0, 0, 0]
CURVES: dict[str, Any] = {
    "0 h": [v + 1 for v in HILL],
    "1 h": [2 * v + 1 for v in HILL],
    "4 h": [1.0] * 10,
}


def table(curves: dict[str, Any] | None = None, x: Any = X) -> str:
    rows = [
        f"{a},{b},{name}"
        for name, values in (curves or CURVES).items()
        for a, b in zip(x, values, strict=True)
    ]
    return "\n".join(["shift,v,g", *rows])


def chart(body: str | None = None, **options: Any) -> dict[str, Any]:
    prepared = prepared_csv(body or table(), x="shift", group="g")
    spec = ScientificChartSpec(kind="offset_lines", **options)
    return compute_chart(prepared, new_chart_spec(prepared, spec))


def panel(result: dict[str, Any]) -> dict[str, Any]:
    return dict(marked_plan(result)["panels"][0])


def test_the_plan_is_the_one_that_the_preview_is_tested_with() -> None:
    plan = marked_plan(chart(title="Offset"))
    assert plan == json.loads(FIXTURE.read_text(encoding="utf-8"))
    RenderPlan.model_validate_json(json.dumps(plan))


def test_each_curve_is_its_readings_and_a_step_higher_than_the_one_below() -> None:
    result = chart()
    step = result["offsetCurves"]["step"]
    drawn = panel(result)
    lines = {m["id"]: m for m in drawn["marks"] if m["kind"] == "polyline"}
    for index, (name, values) in enumerate(CURVES.items()):
        line = lines[f"offset:{index}"]
        assert (line["group"], line["x"]) == (name, X)
        assert line["y"] == pytest.approx([value + index * step for value in values])
        assert lines[f"offset-zero:{index}"]["y"] == [index * step] * 2
    # The curve of 1 h reaches 18 above the flat one: that and room for a number, rounded up.
    assert step == 25.0
    y = drawn["axes"]["y"]
    assert y["ticks"] == [] and y["title"].endswith("each curve 25 higher than the one below")
    assert drawn["axes"]["x"]["domain"] == [0, 45]


def test_values_without_a_name_leave_the_step_alone_as_the_title() -> None:
    result = chart()
    result["valueField"] = ""
    assert panel(result)["axes"]["y"]["title"] == "Each curve 25 higher than the one below"


def test_a_high_ground_leaves_the_height_to_the_curves() -> None:
    raised = {name: [value + 5000 for value in values] for name, values in CURVES.items()}
    drawn = panel(chart(table(raised)))
    assert not [mark for mark in drawn["marks"] if mark["id"].startswith("offset-zero")]
    low, high = drawn["axes"]["y"]["domain"]
    assert 4990 < low < 5001 and 5051 < high < 5080


def test_the_bar_of_scale_is_as_long_as_it_says_and_over_no_curve() -> None:
    drawn = panel(chart())
    bar = next(m for m in drawn["marks"] if m["id"] == "offset:scale")
    (note,) = drawn["notes"]
    low, high = bar["y"]
    assert high - low == pytest.approx(float(note["text"].split()[0]))
    assert low > CURVES["4 h"][0] + 50 and high < drawn["axes"]["y"]["domain"][1]


def test_names_stand_where_their_lines_end() -> None:
    drawn = panel(chart())
    assert drawn["legendAt"] == "right"
    assert [(e["label"], e["y"]) for e in drawn["legend"]] == [("0 h", 1), ("1 h", 26), ("4 h", 51)]


@pytest.mark.parametrize("seed", range(20))
def test_no_curve_touches_the_next_at_the_step_that_is_found(seed: int) -> None:
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(int(rng.integers(2, 20))):
        x = np.unique(rng.integers(0, 60, 30)).astype(float)
        curves.append((x, rng.normal(0, 3, x.size) * 10 ** rng.uniform(-6, 6)))
    step = found_step(curves)
    fine = np.linspace(0, 60, 4001)
    for (x, y), (above, higher) in zip(curves, curves[1:], strict=False):
        both = fine[(fine >= max(x[0], above[0])) & (fine <= min(x[-1], above[-1]))]
        assert np.all(np.interp(both, x, y) <= np.interp(both, above, higher) + step)


def test_curves_that_do_not_meet_and_flat_ones_have_a_step() -> None:
    apart = [(np.array([0.0, 1]), np.array([0.0, 9])), (np.array([5.0, 6]), np.array([0.0, 1]))]
    assert found_step(apart) > 0
    flat = [(np.array([0.0, 1]), np.array([4.0, 4]))] * 3
    assert found_step(flat) == 1.0


@pytest.mark.parametrize(
    ("value", "up", "down"), [(1, 1, 1), (3.1, 4, 2), (0.07, 0.08, 0.05), (1234, 1500, 1000)]
)
def test_round_numbers(value: float, up: float, down: float) -> None:
    assert (round_number(value, up=True), round_number(value, up=False)) == (up, down)


def test_a_chosen_step_is_kept_and_none_is_no_offset() -> None:
    assert chart(offset={"step": 7.5})["offsetCurves"]["step"] == 7.5
    drawn = panel(chart(offset={"step": 0}))
    line = next(m for m in drawn["marks"] if m["id"] == "offset:2")
    assert line["y"] == CURVES["4 h"]


def test_readings_at_one_x_are_joined_by_their_mean_and_it_is_said() -> None:
    body = table() + "\n0,3,0 h"
    result = chart(body)
    assert result["offsetCurves"]["curves"][0]["y"][0] == 2
    assert marked_plan(result)["disclosures"][-1] == "Readings at the same X are averaged."
    zh = marked_plan(chart(body, locale="zh"))
    assert zh["disclosures"][-1] == "同一 X 的多个读数取均值。"
    assert "，每条曲线比下面一条高 25" in zh["panels"][0]["axes"]["y"]["title"]


def test_too_many_curves_are_refused() -> None:
    with pytest.raises(PreparationError) as refused:
        chart(table({f"s{n:02}": HILL for n in range(25)}))
    assert (refused.value.code, refused.value.params) == (
        "offset-many-curves",
        {"n": 25, "limit": 24},
    )


@pytest.mark.parametrize("control", [{"scale": "log10"}, {"ticks": [1.0, 2.0]}])
def test_the_axis_of_steps_takes_no_numbers(control: dict[str, Any]) -> None:
    plan = marked_plan(chart())
    with pytest.raises(PreparationError) as refused:
        apply_axis_controls(plan, [{"y": control}])
    assert refused.value.code == "axis-offset-linear"
    limited = apply_axis_controls(plan, [{"y": {"domain": [0, 80]}}])["panels"][0]["axes"]["y"]
    assert (limited["domain"], limited["ticks"]) == ([0, 80], [])


@pytest.mark.parametrize(
    ("centres", "placed"),
    [([0, 50], [0, 50]), ([0, 4], [-3, 7]), ([0, 0, 0, 100], [-10, 0, 10, 100])],
)
def test_labels_move_as_little_as_keeps_them_apart(centres: Any, placed: Any) -> None:
    assert spread(centres, [10.0] * len(centres)) == pytest.approx(placed)


def test_the_export_draws_the_names_apart_and_inside_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = {f"A rather long name of sample {n}": [1 + n / 100] * 10 for n in range(12)}
    plan = marked_plan(chart(table(flat), offset={"step": 0}))
    boxes: list[Any] = []
    save = Figure.savefig

    def look(self: Any, *args: Any, **options: Any) -> Any:
        if not boxes:
            renderer = self.canvas.get_renderer()
            named = [t for t in self.axes[0].texts if t.get_label() == END_NAME]
            boxes.extend(sorted((t.get_window_extent(renderer) for t in named), key=lambda b: b.y0))
            boxes.append(self.bbox)
        return save(self, *args, **options)

    monkeypatch.setattr(Figure, "savefig", look)
    draw_plan(plan, formats=("png",))
    *names, page = boxes
    assert len(names) == 12
    assert all(a.y1 <= b.y0 + 1 for a, b in zip(names, names[1:], strict=False))
    assert all(name.x1 <= page.x1 for name in names)


def test_a_figure_holds_the_chart_and_its_caption_names_the_step() -> None:
    result = chart()
    source = {
        "revisionId": "revision",
        "kind": "offset_lines",
        "title": "",
        "unit": "a.u.",
        "scientific": result,
        "rows": [point["observation"] for point in result["points"]],
        "marks": [],
        "sampled": False,
        "resultSha256": result["resultSha256"],
        "xSignature": ["numeric"],
        "ySignature": ["offset"],
    }
    spec = figure(["a", "b"], "AB", layout={"rows": 1, "cols": 2})
    spec["canvas"] = {"sizePreset": "journal_183"}
    artifacts, _ = render_board([source, source], FigureSpec.model_validate(spec))
    drawn = json.loads(artifacts["plan:A"])["panels"][0]
    assert [entry["y"] for entry in drawn["legend"]] == [1, 26, 51]
    svg = artifacts["svg"].decode()
    assert all(svg.count(f">{name}<") == 2 for name in CURVES)
    assert "each curve 25 higher than the one below" in chart_caption(source, "en").lower()
    assert "每条曲线比下面一条高 25" in chart_caption(source, "zh")


def test_a_package_computes_it_again_and_a_template_draws_it_from_new_data(
    lab: Lab, tmp_path: Path
) -> None:
    def drawn(data: bytes) -> dict[str, Any]:
        revision = applied(lab.client, lab.project, data, plan_of("R12"))
        spec = {"kind": "offset_lines", "offset": {"step": 2.5}, "title": "R12"}
        return lab.post("/charts", {"revisionId": revision, "spec": spec})

    board = lab.board([drawn(source("R12"))], title="Figure")
    assert len(same(saved_bundle(lab, board, tmp_path))) == 2
    new = second_batch("R12", lambda row: False)
    again = lab.apply(checked(lab.preview(lab.template(board)["id"], [new])))["boardId"]
    assert lab.content(again) == lab.content(lab.board([drawn(new)], title="Figure"))
