"""Curves above each other: how far they are lifted, and what the plan states of it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_clear_boards import found
from test_figure_layout import figure
from test_reproduction_bundle import same, saved_bundle
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_template_difference import Lab, checked, lab, plan_of, second_batch, source

from labviz_api.clear_layout import makes_room_for_numbers, spread
from labviz_api.engine.layers import LAYERS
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
from labviz_api.research_outputs import chart_caption, fitted_rows
from labviz_api.result_difference import difference, result_facts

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


def test_only_charts_new_in_2_9_give_the_numbers_of_a_small_plot_room() -> None:
    """The TIFF of a saved figure is drawn again: older charts keep the look of their PNG."""
    rows = "\n".join(f"{x},{y}" for x, y in zip(X, CURVES["1 h"], strict=True))
    old = [
        compute_chart(prepared_csv(f"x,v\n{rows}", x="x"), ScientificChartSpec.model_validate(spec))
        for spec in ({"kind": "xy"}, {"kind": "peaks"})
    ]
    dated = "\n".join(f"2026-03-{x + 1:02d},{x}" for x in range(5))
    new = compute_chart(prepared_csv(f"x,v\n{dated}", x="x"), ScientificChartSpec(kind="xy"))
    binned = ScientificChartSpec(kind="frequency")
    counted = compute_chart(prepared_csv(f"v\n{'1 2 2 3 3 3 4 4 5'.replace(' ', chr(10))}"), binned)
    later = [new, counted, chart()]
    assert not any(makes_room_for_numbers(panel(result)) for result in old)
    assert all(makes_room_for_numbers(panel(result)) for result in later)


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
    assert spread(centres, [10.0] * len(centres), -20, 120) == pytest.approx(placed)


def test_labels_stay_between_two_heights_where_they_fit() -> None:
    assert spread([0, 4, 98], [10.0] * 3, 0, 100) == pytest.approx([5, 15, 95])
    # Higher together than there is room: they stand out at both ends by the same.
    assert spread([0, 5, 10], [10.0] * 3, 0, 20) == pytest.approx([0, 10, 20])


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


def drawn_texts(monkeypatch: pytest.MonkeyPatch, plan: dict[str, Any]) -> list[Any]:
    """The names at the ends of the lines as the export writes them, and the box of its plot."""
    found: list[Any] = []
    save = Figure.savefig

    def look(self: Any, *args: Any, **options: Any) -> Any:
        renderer, ax = self.canvas.get_renderer(), self.axes[0]
        named = [t for t in ax.texts if t.get_label() == END_NAME]
        found[:] = [*((t.get_text(), t.get_window_extent(renderer)) for t in named), ax.bbox]
        return save(self, *args, **options)

    monkeypatch.setattr(Figure, "savefig", look)
    draw_plan(plan, formats=("png",))
    return found


def test_many_long_names_are_cut_in_their_middle_and_stay_beside_the_plot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = {
        f"Sample {n:02} treated with compound XYZ at 37 °C for {n} h": [n, 1, 2] * 3
        for n in range(24)
    }
    *names, plot = drawn_texts(monkeypatch, marked_plan(chart(table(flat, range(9)))))
    assert plot.height / plot.width > 0.5
    assert all(plot.y0 - 1 <= box.y0 and box.y1 <= plot.y1 + 1 for _, box in names)
    assert len({text for text, _ in names}) == 24
    assert all("…" in text and text.endswith(" h") for text, _ in names)


def test_readings_are_drawn_as_they_are_and_only_means_are_rounded() -> None:
    x = [1766966400000 + 100 * n for n in range(6)]
    y = [12345678901 + n for n in range(6)]
    [curve] = chart(table({"a": y}, x))["offsetCurves"]["curves"]
    assert (curve["x"], curve["y"]) == (x, y)
    [joined] = chart(table({"a": [1, 1, 2, 5]}, [1, 1, 1, 2]))["offsetCurves"]["curves"]
    assert joined["y"] == [1.333333333, 5]


def test_a_curve_reaches_no_later_one_past_a_curve_elsewhere() -> None:
    body = "shift,v,g\n" + "\n".join(
        [f"{x},{90 if x == 5 else 0},A" for x in range(11)]
        + [f"{x},{x % 2},B" for x in range(20, 31)]
        + [f"{x},1,C" for x in range(11)]
    )
    assert 2 * chart(body)["offsetCurves"]["step"] + 1 > 90


def test_the_bar_of_scale_and_all_of_its_number_are_over_the_curves() -> None:
    result = chart(table({"a": [0, 10, 12, 13, 13], "b": [0, 60, 70, 72, 73]}, range(5)))
    result["unit"] = "counts per second per mA"
    drawn = marked_plan(result)["panels"][0]
    [bar] = [mark for mark in drawn["marks"] if mark["id"] == "offset:scale"]
    note = drawn["notes"][-1]
    assert (note["align"], note["x"] - bar["x"][0]) == ("left", pytest.approx(0.04))
    [top] = [mark for mark in drawn["marks"] if mark["id"] == "offset:1"]
    # The number ends near the second reading, whose line rises under it.
    assert bar["y"][0] > np.interp(0.02 * 4 + 0.012 * 2 * len(note["text"]) * 4, top["x"], top["y"])


@pytest.mark.parametrize(("x", "y", "step"), [(1, 1e307, None), (1e307, 1, None), (1, 1, 1e307)])
def test_values_no_axis_can_hold_are_refused(x: float, y: float, step: float | None) -> None:
    body = table({"a": [0, y, 0], "b": [0, y, 0]}, [0, x, 2 * x])
    with pytest.raises(PreparationError) as refused:
        chart(body, offset={"step": step})
    assert refused.value.code == "chart-axis-range"


def spectra(count: int = 4, flat: bool = False) -> str:
    """Two peaks that move and grow from curve to curve, with noise."""
    rng, x = np.random.default_rng(7), np.linspace(1000, 1800, 201)
    curves = {}
    for index in range(count):
        first = (60 + 25 * index) / (1 + ((x - 1350 - index) / 26) ** 2)
        second = 90 / (1 + ((x - 1585 + index) / 17) ** 2)
        curves[f"s{index}"] = (first + second + 5 + rng.normal(0, 1, x.size)).round(3).tolist()
    if flat:
        curves["none"] = [5.0] * x.size
    return table(curves, x.tolist())


def test_the_peaks_of_each_curve_are_those_of_a_chart_of_it_alone() -> None:
    request = {"shape": "lorentzian", "baseline": "line", "low": 1200}
    curves = chart(spectra(), offset={"peakFit": request})["offsetCurves"]["curves"]
    assert len(curves) == 4
    for curve in curves:
        rows = [r for r in spectra().split("\n")[1:] if r.endswith("," + curve["group"])]
        alone = prepared_csv("\n".join(["shift,v,g", *rows]), x="shift", group="g")
        spec = ScientificChartSpec.model_validate({"kind": "peaks", "peakFit": request})
        fitted = compute_chart(alone, new_chart_spec(alone, spec))["peakFit"]
        assert curve["peakFit"]["fit"] == {key: fitted[key] for key in curve["peakFit"]["fit"]}
        assert len(fitted["components"]) == 2


def boxes(notes: list[dict[str, Any]], height: float) -> list[tuple[float, float, float, float]]:
    return [
        (n["x"] - 0.008 * len(n["text"]) * 800, n["x"] + 0.008 * len(n["text"]) * 800)
        + (n["y"] - 0.025 * height, n["y"] + 0.025 * height)
        for n in notes
    ]


@pytest.mark.parametrize("step", [None, 0, 20, 60])
@pytest.mark.parametrize("count", [1, 4, 9])
def test_numbers_of_peaks_lie_on_no_curve_and_what_has_no_room_is_told(
    count: int, step: float | None
) -> None:
    peaks = {"shape": "lorentzian", "baseline": "line"}
    plan = marked_plan(chart(spectra(count), offset={"step": step, "peakFit": peaks}))
    drawn = plan["panels"][0]
    *numbers, _ = drawn["notes"]
    curves = [m for m in drawn["marks"] if m["id"].startswith("offset:") and m["group"] != "Scale"]
    rules = [m["y"][0] for m in drawn["marks"] if m["id"].startswith("offset-zero:")]
    assert len(rules) == count
    values = [value for curve in curves for value in curve["y"]]
    placed = boxes(numbers, max(values) - min(values))
    for index, (left, right, low, high) in enumerate(placed):
        for curve in curves:
            fine = np.linspace(left, right, 200)
            y = np.interp(fine, curve["x"], curve["y"])
            assert not np.any((y > low) & (y < high))
        assert not any(
            a < right and left < b and c < high and low < d for a, b, c, d in placed[:index]
        )
        assert not any(low < rule < high for rule in rules)
        assert high < drawn["axes"]["y"]["domain"][1]
    told = [line for line in plan["disclosures"] if "no room" in line]
    assert len(numbers) + (int(told[0].split()[0]) if told else 0) == 2 * count
    if step is None and count <= 4:
        assert len(numbers) == 2 * count


def test_new_data_are_compared_peak_by_peak_within_each_curve() -> None:
    asked = {"peakFit": {"shape": "lorentzian", "baseline": "line"}}
    before = result_facts(chart(spectra(2), offset=asked))
    # Another range leaves out the first peak: the second keeps its place and gets number 1.
    after = result_facts(chart(spectra(2), offset={"peakFit": {**asked["peakFit"], "low": 1470}}))
    rows = [r for r in difference(before, after)["rows"] if r["name"] == "centre"]
    assert [(r["group"], round(r["level"])) for r in rows if r["before"] and r["after"]] == [
        ("s0", 1585),
        ("s1", 1584),
    ]
    assert all(abs(r["change"]) < 1 for r in rows if r["before"] and r["after"])
    gone = [(r["group"], round(r["level"])) for r in rows if not r["after"]]
    assert gone == [("s0", 1350), ("s1", 1351)]


def test_a_curve_without_peaks_is_named_and_refuses_nothing() -> None:
    result = chart(spectra(2, flat=True), offset={"peakFit": {}})
    assert result["offsetCurves"]["curves"][2]["peakFit"] == {"refused": "fit-parameter-boundary"}
    said = marked_plan(result)["disclosures"]
    assert "No peaks were fitted to: none." in said
    assert any(line.startswith("Pseudo-Voigt peaks and a curved baseline, fitted") for line in said)


def test_a_curve_without_peaks_has_its_reason_in_the_table_and_the_workbook() -> None:
    result = chart(spectra(1, flat=True), offset={"peakFit": {"baseline": "line"}})
    *_, last = LAYERS["offset_lines"].told(result)["offsetCurves"]["peakFit"]
    assert (last["group"], set(last["without"])) == ("none", {"en", "zh"})
    assert ["Peaks", "none", last["without"]["en"], "none"] in fitted_rows(result)


@pytest.mark.parametrize(
    ("rows", "cols", "page", "crowded"), [(2, 3, "journal_183", False), (1, 2, "journal_89", True)]
)
def test_small_panels_keep_their_numbers_clear_or_say_so(
    rows: int, cols: int, page: str, crowded: bool
) -> None:
    peaks = {"peakFit": {"shape": "lorentzian", "baseline": "line"}}
    count = rows * cols
    names = "abcdef"[:count]
    spec = figure(list(names), names.upper(), layout={"rows": rows, "cols": cols})
    spec["canvas"] = {"sizePreset": page}
    source = board_source(chart(spectra(), offset=peaks))
    codes = found([source] * count, FigureSpec.model_validate(spec))
    assert ("peak-numbers-overlap" in codes) == crowded
    if not crowded:
        assert not codes.keys() & {"text-overlap", "category-text-overlap", "text-outside-page"}


def test_a_curve_that_the_shape_does_not_suit_is_named_in_the_chart_and_its_caption() -> None:
    # Lorentzian curves fitted as Gaussian ones leave a pattern.
    result = chart(spectra(1), offset={"peakFit": {"shape": "gaussian", "baseline": "line"}})
    said = "errors of their peaks are larger than stated: s0"
    assert any(said in line for line in marked_plan(result)["disclosures"])
    assert said in (LAYERS["offset_lines"].method(result, False) or "")


def test_places_of_peaks_are_for_one_curve_and_dates_have_none() -> None:
    with pytest.raises(ValueError, match="one curve"):
        ScientificChartSpec.model_validate(
            {"kind": "offset_lines", "offset": {"peakFit": {"positions": [3]}}}
        )
    dates = [f"2026-01-{day:02}" for day in range(1, 11)]
    with pytest.raises(PreparationError) as refused:
        chart(table({"a": HILL}, dates), offset={"peakFit": {}})
    assert refused.value.code == "fit-dates"


def board_source(result: dict[str, Any]) -> dict[str, Any]:
    return {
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


def test_a_figure_holds_the_chart_and_its_caption_names_the_step() -> None:
    source = board_source(chart())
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
