"""Regression coverage for the final printed figure and standalone research chart."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Any

import pytest
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from test_figure_layout import figure
from test_research_charts import prepared_csv
from test_research_fits import reference

from labviz_api.figure_spec import FigureSpec
from labviz_api.plan_ticks import controlled_axis
from labviz_api.preflight import inspect_figure
from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_figure_render import drawn_inches, figure_inches, render_board
from labviz_api.research_styles import category_style

PLAIN = ScientificChartSpec(summary_unit="observation")


def source(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "scientific": result,
        "kind": result["spec"]["kind"],
        "title": result["spec"]["title"],
        "revisionId": "figure-test",
        "rows": [point["observation"] for point in result["points"]],
        "marks": [],
        "sampled": False,
        "xSignature": {},
        "ySignature": {},
    }


def groups(names: list[str], **options: Any) -> dict[str, Any]:
    rows = "\n".join(f"{name},{i + j}" for j, name in enumerate(names) for i in range(4))
    return compute_chart(
        prepared_csv(f"g,v\n{rows}\n", group="g"),
        ScientificChartSpec.model_validate({"summaryUnit": "observation", **options}),
    )


def board(count: int = 1, **options: Any) -> FigureSpec:
    return FigureSpec.model_validate(figure(["c"], "AB"[:count], layout={"rows": count}, **options))


def render(sources: list[dict[str, Any]], spec: FigureSpec) -> dict[str, bytes]:
    artifacts, _ = render_board(sources, spec)
    return artifacts


def planned(artifacts: dict[str, bytes], panel: str = "A") -> dict[str, Any]:
    return dict(json.loads(artifacts[f"plan:{panel}"]))


def findings(
    artifacts: dict[str, bytes],
    plan: dict[str, Any],
    native: tuple[float, float],
) -> list[str]:
    label = plan["panels"][0]["id"]
    report = inspect_figure(
        native=native,
        labels=[label],
        plans={label: plan},
        sources={},
        provenance=False,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    return [item.code for item in report.findings]


def test_limits_without_a_scale_preserve_log_and_saved_figures_export() -> None:
    fit = reference("R13")
    axis = build_research_plan(fit)["panels"][0]["axes"]["x"]
    assert controlled_axis(axis, {"domain": [0.01, 10]}, [])["scale"] == "log10"
    assert controlled_axis(axis, {"scale": "linear", "domain": [0.01, 10]}, [])["scale"] == "linear"
    body = figure(["c"], "A")
    for scale, expected in (("linear", "log10"), ("symlog", "symlog")):
        body["panels"][0]["axes"] = {"x": {"scale": scale, "domain": [0.01, 10]}}
        stored = FigureSpec.model_validate(body).model_dump_json()
        artifacts = render([source(fit)], FigureSpec.model_validate_json(stored))
        actual = planned(artifacts)["panels"][0]["axes"]["x"]
        assert actual["scale"] == expected
        assert actual["domain"] == [0.01, 10]
        assert artifacts["png"].startswith(b"\x89PNG")


def test_page_size_and_margin_follow_wide_tick_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = board(canvas={"sizePreset": "journal_89", "dpi": 100}, fontSize=16)
    result = groups(["A"])
    for point in result["points"]:
        point["y"] = -1.23456789 - point["y"] / 100_000
    extents: list[float] = []
    original = Figure.savefig

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not extents:
            ax = self.axes[0]
            extents.append(ax.get_tightbbox(self.canvas.get_renderer()).x0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    artifact = render([source(result)], spec)["png"]
    assert int.from_bytes(artifact[16:20], "big") == int(89 / 25.4 * 100)
    assert extents[0] >= 0


def test_preflight_reports_text_outside_the_page() -> None:
    result = groups(["A"], title="W" * 150)
    spec = board(canvas={"sizePreset": "journal_89"}, fontSize=16)
    artifacts = render([source(result)], spec)
    assert "text-outside-page" in findings(artifacts, planned(artifacts), figure_inches(spec))


def point_styles(plan: dict[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        mark["group"]: (mark["color"], mark["marker"])
        for mark in plan["panels"][0]["marks"]
        if mark["kind"] == "points"
    }


def test_same_group_reuses_its_explicit_style_across_panels() -> None:
    plain = source(groups(["A", "B"]))
    styled = source(
        groups(["B", "C"], categoryStyles=[{"group": "B", "color": "#111111", "marker": "D"}])
    )
    artifacts = render([plain, styled], board(2))
    first, second = (point_styles(planned(artifacts, panel)) for panel in "AB")
    assert first["B"] == second["B"] == ("#111111", "D")
    assert first["A"][0] == category_style("A")["color"]


def test_cooccurring_defaults_do_not_share_a_color_marker_pair() -> None:
    seen: dict[tuple[str, str], str] = {}
    for i in range(31):
        name = f"g{i}"
        style = category_style(name)
        key = style["color"], style["marker"]
        if key in seen:
            names = [seen[key], name]
            break
        seen[key] = name
    else:
        pytest.fail("Expected a collision in the default palette")
    artifacts = render([source(groups(names))], board())
    assert len(set(point_styles(planned(artifacts)).values())) == 2


def test_grayscale_fit_lines_and_legend_use_matching_distinct_dashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Figure.savefig
    dashes: list[str] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not dashes:
            dashes.extend(
                handle.get_linestyle() for handle in self.axes[0].get_legend().legend_handles
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    artifacts = render([source(reference("R13"))], board(canvas={"grayscale": True}))
    lines = [
        mark["lineStyle"]
        for mark in planned(artifacts)["panels"][0]["marks"]
        if mark["id"].startswith("xy-fit:")
    ]
    assert lines == ["dashed", "dashdot"]
    assert dashes == ["--", "-."]


def test_unfitted_xy_exports_its_x_title() -> None:
    chart = compute_chart(
        prepared_csv("dose,v\n1,3\n2,6\n3,7\n", x="dose"),
        ScientificChartSpec(kind="xy"),
    )
    assert b">dose</text>" in draw_plan(build_research_plan(chart), formats=("svg",))["svg"]


def test_fit_table_rows_and_columns_fit_at_journal_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[bool] = []
    original = Figure.savefig

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not seen:
            table = self.axes[-1]
            renderer = self.canvas.get_renderer()
            bounds = [text.get_window_extent(renderer) for text in table.texts[1:]]
            seen.append(
                all(not a.overlaps(b) for i, a in enumerate(bounds) for b in bounds[i + 1 :])
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    spec = board(2, canvas={"sizePreset": "journal_89", "dpi": 100})
    render([source(groups(["A", "B"])), source(reference("R13"))], spec)
    assert seen == [True]


def test_hidden_figure_footer_does_not_disclose_error_type() -> None:
    spec = board()
    artifacts = render([source(groups(["A", "B"], summary="mean_sd"))], spec)
    assert "errorbar-type-undisclosed" in findings(
        artifacts, planned(artifacts), figure_inches(spec)
    )


def test_long_category_names_wrap_and_keep_distinguishing_suffixes() -> None:
    names = [f"Exposure under matching long-term conditions {suffix}" for suffix in ("A", "B")]
    spec = board(canvas={"sizePreset": "journal_89"})
    artifacts = render([source(groups(names))], spec)
    ticks = planned(artifacts)["panels"][0]["axes"]["x"]["ticks"]
    assert [tick["label"].splitlines()[0] for tick in ticks] == names
    svg = ET.fromstring(artifacts["svg"])
    rows = [
        " ".join(" ".join(node.itertext()).split())
        for node in svg.iter()
        if node.get("id", "").startswith("xtick_")
    ]
    assert all(
        any(row.endswith(f"{suffix} obs=4, units=?") for row in rows) for suffix in ("A", "B")
    )


def test_missing_glyph_is_reported_by_preflight() -> None:
    plan = build_research_plan(groups(["A"], title="实验 \U0010fffd"))
    with pytest.warns(UserWarning, match="Glyph 1114109"):
        artifacts = draw_plan(plan)
    assert "missing-glyphs" in findings(artifacts, plan, (8, 5.5))


def test_top_bracket_does_not_overlap_title(monkeypatch: pytest.MonkeyPatch) -> None:
    result = groups(["A", "B"], summary="mean_sd")
    top = build_research_plan(result)["panels"][0]["axes"]["y"]["domain"][1]
    body = figure(["c"], "A", canvas={"sizePreset": "journal_89"}, fontSize=16)
    body["panels"][0].update(
        title="Significance",
        annotations=[{"kind": "bracket", "x": [0, 1], "y": top, "label": "p = 0.012"}],
    )
    seen: list[bool] = []
    original = Figure.savefig

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not seen:
            ax = self.axes[0]
            renderer = self.canvas.get_renderer()
            (label,) = [text for text in ax.texts if isinstance(text, Annotation)]
            seen.append(
                label.get_window_extent(renderer).overlaps(ax.title.get_window_extent(renderer))
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    render([source(result)], FigureSpec.model_validate(body))
    assert seen == [False]


def test_control_characters_are_stripped_from_svg_labels() -> None:
    plan = build_research_plan(groups(["A\x01", "B"], title="Example\x02"))
    svg = draw_plan(plan, formats=("svg",))["svg"]
    assert b"\x01" not in svg and b"\x02" not in svg
    ET.fromstring(svg)


def drawn_axes(
    monkeypatch: pytest.MonkeyPatch, sources: list[dict[str, Any]], spec: FigureSpec
) -> tuple[dict[str, bytes], list[tuple[float, ...]], tuple[float, float]]:
    """The artifacts, each axis's bounds in inches as drawn, and the drawn size."""
    original = Figure.savefig
    seen: list[Any] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not seen:
            boxes = [tuple(v / self.dpi for v in ax.bbox.bounds) for ax in self.axes]
            seen.append((boxes, tuple(self.get_size_inches())))
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Figure, "savefig", capture)
        artifacts = render(sources, spec)
    return artifacts, *seen[0]


def test_fit_table_below_or_left_out_gives_the_plot_the_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = [source(reference("R13"))]
    canvas = {"sizePreset": "journal_89", "dpi": 100}
    _, (squashed, _), size = drawn_axes(monkeypatch, fit, board(canvas=canvas))
    artifacts, (plain,), none = drawn_axes(monkeypatch, fit, board(canvas=canvas, fitTable="none"))
    assert none == size and plain[3] > 2 * squashed[3]
    assert "parameterTables" not in planned(artifacts)["panels"][0]
    assert b"Fit parameters" not in artifacts["svg"]

    spec = board(canvas=canvas, fitTable="below")
    artifacts, (plot, table), tall = drawn_axes(monkeypatch, fit, spec)
    plan = planned(artifacts)
    added = tall[1] - size[1]
    assert tall == pytest.approx(drawn_inches(spec, [plan]))
    assert plan["panels"][0]["parameterTables"] and added > 1
    # The plot keeps its size and moves up by what the figure gained; the table is under it.
    assert plot == pytest.approx((plain[0], plain[1] + added, *plain[2:]), abs=1e-6)
    assert table[1] > 0 and table[1] + table[3] < plot[1]
    assert "text-outside-page" not in findings(artifacts, plan, tall)


def test_fit_table_below_moves_every_row_and_spanning_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = [source(groups(["A", "B"])), source(reference("R13")), source(groups(["A", "B"]))]
    layout = {"kind": "mosaic", "rows": 2, "cols": 2, "mosaic": ["AB", "AC"]}

    def spec(place: str) -> FigureSpec:
        return FigureSpec.model_validate(figure(["c"], "ABC", layout=layout, fitTable=place))

    _, plain, size = drawn_axes(monkeypatch, sources, spec("none"))
    _, boxes, tall = drawn_axes(monkeypatch, sources, spec("below"))
    added = tall[1] - size[1]
    (tall_panel, upper, lower, table) = boxes
    assert lower == pytest.approx(plain[2], abs=1e-6)
    assert upper == pytest.approx((*plain[1][:1], plain[1][1] + added, *plain[1][2:]), abs=1e-6)
    # The panel beside both rows spans the added height, so its edges still line up with them.
    assert tall_panel[1] == pytest.approx(plain[0][1], abs=1e-6)
    assert tall_panel[3] == pytest.approx(plain[0][3] + added, abs=1e-6)
    assert lower[1] + lower[3] < table[1] < table[1] + table[3] < upper[1]


def test_narrow_canvas_keeps_names_counts_and_footers_apart() -> None:
    names = ["Control", "Low exposure", "High exposure"]
    spec = FigureSpec.model_validate(
        figure(
            ["c"],
            "ABC",
            layout={"cols": 3},
            canvas={"sizePreset": "custom", "width": 180, "height": 62},
            provenanceOnFigure=True,
        )
    )
    artifacts = render([source(groups(names, summary="mean_sd"))] * 3, spec)
    report = inspect_figure(
        native=figure_inches(spec),
        labels=list("ABC"),
        plans={label: planned(artifacts, label) for label in "ABC"},
        sources={},
        provenance=True,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    codes = {item.code for item in report.findings}
    assert not codes & {"category-text-overlap", "text-outside-page", "font-too-small"}
    # Names break between words, not inside them.
    drawn = ET.fromstring(artifacts["svg"]).itertext()
    assert {"exposure", "Control"} <= {text.strip() for text in drawn}


def test_y_axis_takes_the_column_name_when_no_unit_was_given() -> None:
    def chart(**mapping: str) -> dict[str, Any]:
        return compute_chart(prepared_csv("g,v,u\nA,1,mV\nA,2,mV\n", **mapping), PLAIN)

    plain, stated = chart(), chart(unit="u")
    assert build_research_plan(plain)["panels"][0]["axes"]["y"]["title"] == "v"
    # A result with a unit carries no new field, so its hash stays what V2.5 stored.
    assert "valueField" not in stated
    assert build_research_plan(stated)["panels"][0]["axes"]["y"]["title"] == "mV"
    # A result stored before the field existed still draws as it did.
    del plain["valueField"]
    assert build_research_plan(plain)["panels"][0]["axes"]["y"]["title"] == "unspecified"


def placed_footers(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, list[Any], float]]:
    """Each panel's footer box, every box it must not cover, and the plot height in inches."""
    original = Figure.savefig
    placed: list[tuple[Any, list[Any], float]] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not placed:
            self.draw_without_rendering()
            renderer = self.canvas.get_renderer()
            found, texts = [], []
            for ax in self.axes:
                mine = [t for t in ax.texts if t.get_text().startswith("Input rows=")]
                found += [(footer, ax.bbox.height / self.dpi) for footer in mine]
                axis = [ax.xaxis.label, ax.title, *ax.get_xticklabels()]
                texts += [t for t in (*axis, *ax.texts) if t.get_text() and t not in mine]
            boxes = [text.get_window_extent(renderer) for text in texts]
            placed.extend((t.get_window_extent(renderer), boxes, height) for t, height in found)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    return placed


@pytest.mark.parametrize("case", ["R13", "R14"])
@pytest.mark.parametrize("place", ["panel", "below", "none"])
def test_a_footer_covers_neither_the_axis_title_nor_the_fit_table(
    monkeypatch: pytest.MonkeyPatch, case: str, place: str
) -> None:
    placed = placed_footers(monkeypatch)
    canvas = {"sizePreset": "journal_89", "dpi": 100}
    spec = board(canvas=canvas, fitTable=place, provenanceOnFigure=True)
    render([source(reference(case))], spec)
    ((box, others, height),) = placed
    assert not any(box.overlaps(other) for other in others)
    # The footer's room is not reserved twice. Eight rows in the panel leave little in any case.
    assert height > (0.15 if (case, place) == ("R13", "panel") else 0.8)


@pytest.mark.parametrize(
    ("layout", "size", "place", "fits"),
    [
        ({"kind": "mosaic", "rows": 2, "cols": 2, "mosaic": ["AB", "AC"]}, (183, 90), "panel", ""),
        ({"rows": 2}, (89, 160), "panel", "AB"),
        ({"rows": 2, "cols": 2}, (183, 144), "panel", "AB"),
        (
            {"kind": "mosaic", "rows": 2, "cols": 2, "mosaic": ["AB", "AC"]},
            (183, 150),
            "below",
            "AB",
        ),
    ],
)
def test_footers_stay_clear_in_every_row_of_a_layout(
    monkeypatch: pytest.MonkeyPatch,
    layout: dict[str, Any],
    size: tuple[int, int],
    place: str,
    fits: str,
) -> None:
    placed = placed_footers(monkeypatch)
    labels = "ABC" if "mosaic" in layout else "ABCD"[: layout["rows"] * layout.get("cols", 1)]
    plain = source(groups(["Control", "Low exposure", "High exposure"], summary="mean_sd"))
    fitted = {"A": source(reference("R13")), "B": source(reference("R14"))}
    canvas = {"sizePreset": "custom", "width": size[0], "height": size[1], "dpi": 100}
    spec = FigureSpec.model_validate(
        figure(["c"], labels, layout=layout, canvas=canvas, fitTable=place, provenanceOnFigure=True)
    )
    render([fitted[label] if label in fits else plain for label in labels], spec)
    assert len(placed) == len(labels)
    assert not any(box.overlaps(other) for box, others, _ in placed for other in others)


def test_a_wrapped_footer_still_discloses_its_error_bars() -> None:
    sources = [source(groups(["Control", "Low exposure"], summary="mean_sd"))] * 3
    canvas = {"sizePreset": "custom", "width": 150, "height": 62}
    spec = FigureSpec.model_validate(
        figure(["c"], "ABC", layout={"cols": 3}, canvas=canvas, provenanceOnFigure=True)
    )
    artifacts = render(sources, spec)
    lines = {
        text.text
        for text in ET.fromstring(artifacts["svg"]).iter("{http://www.w3.org/2000/svg}text")
    }
    assert "Mean ± SD of observation; declared repeat means." not in lines
    plans = {label: planned(artifacts, label) for label in "ABC"}
    report = inspect_figure(
        native=drawn_inches(spec, list(plans.values())),
        labels=["A", "B", "C"],
        plans=plans,
        sources={},
        provenance=True,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    codes = {item.code for item in report.findings}
    assert not codes & {
        "errorbar-type-undisclosed",
        "category-text-overlap",
        "text-outside-page",
    }


def test_preflight_reports_fit_tables_that_run_into_each_other() -> None:
    layout, canvas = {"cols": 2}, {"sizePreset": "journal_89"}
    sources = [source(reference("R13")), source(reference("R14"))]
    spec = FigureSpec.model_validate(
        figure(["c"], "AB", layout=layout, canvas=canvas, fitTable="below")
    )
    artifacts = render(sources, spec)
    plans = {label: planned(artifacts, label) for label in "AB"}
    report = inspect_figure(
        native=drawn_inches(spec, list(plans.values())),
        labels=["A", "B"],
        plans=plans,
        sources={},
        provenance=False,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    assert "fit-table-overlap" in {item.code for item in report.findings}
