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
from labviz_api.plan_axes import controlled_axis
from labviz_api.preflight import inspect_figure
from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_figure_render import figure_inches, render_board
from labviz_api.research_styles import category_style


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
    artifacts: dict[str, bytes], plan: dict[str, Any], native: tuple[float, float]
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
