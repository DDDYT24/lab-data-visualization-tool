"""The colours LabViz gives new charts are told apart, also with a colour-vision deficiency."""

from __future__ import annotations

import json
import math
from itertools import combinations, permutations
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_group_order import GROUPS, TUMOUR, new_chart, prepared, tumour
from test_research_api import project, settings, unlock

from labviz_api import preflight
from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import (
    MAX_GROUPS,
    ScientificChartSpec,
    compute_chart,
)
from labviz_api.research_count_chart import CountChartRequest, count_chart, count_source
from labviz_api.research_figure_render import render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_styles import (
    COLORS,
    PALETTE_COLORS,
    category_style,
    figure_category_styles,
    palette_color,
    palette_styles,
)
from labviz_api.saved_work import chart_spec

NAMES = [f"Group {i}" for i in range(12)]
MODES = {
    **preflight.CVD,
    "normal": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    # Machado, Oliveira and Fernandes (2009), severity 1.0, as the two in preflight.
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}


@pytest.mark.parametrize("mode", MODES)
def test_any_two_colours_are_told_apart(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "CVD", MODES)
    seen = [preflight.lab(color, mode) for color in PALETTE_COLORS["distinct_12"]]
    assert min(math.dist(a, b) for a, b in combinations(seen, 2)) >= 19


def test_every_colour_is_seen_on_white() -> None:
    for color in PALETTE_COLORS["distinct_12"]:
        rgb = [preflight.linear_rgb(int(color[i : i + 2], 16) / 255) for i in (1, 3, 5)]
        luminance = sum(k * c for k, c in zip((0.2126, 0.7152, 0.0722), rgb, strict=True))
        assert 1.05 / (luminance + 0.05) >= 3, color


def test_no_colour_comes_twice_for_as_many_groups_as_a_chart_takes() -> None:
    assert len({palette_color("distinct_12", i) for i in range(2 * MAX_GROUPS)}) == 2 * MAX_GROUPS


def test_a_chosen_colour_moves_only_the_label_that_had_it() -> None:
    chosen = {"C": {"group": "C", "color": PALETTE_COLORS["distinct_12"][1], "marker": "s"}}
    styles = palette_styles("distinct_12", ["A", "B", "C", "D"], chosen)
    assert styles[2] == chosen["C"]
    assert (styles[0]["color"], styles[3]["color"]) == tuple(
        PALETTE_COLORS["distinct_12"][i] for i in (0, 3)
    )
    assert len({style["color"] for style in styles}) == 4


def table(count: int) -> dict[str, Any]:
    rows = [f"{name}-{i},{name},{i + j}" for j, name in enumerate(NAMES[:count]) for i in range(4)]
    return prepared("\n".join(["mouse,treatment,volume", *rows]).encode(), TUMOUR)


def colours(plan: dict[str, Any]) -> dict[str, str]:
    return {m["group"]: m["color"] for m in plan["panels"][0]["marks"] if m["kind"] == "points"}


@pytest.mark.parametrize("count", [3, 12])
def test_a_new_chart_and_its_figure_have_a_colour_for_each_group(count: int) -> None:
    result = new_chart(table(count), palette="distinct_12")
    assert result["spec"]["palette"] == "distinct_12"
    # What was chosen is recorded even when it is nothing, or a figure would read all as chosen.
    assert result["categoryStyleOverrides"] == []
    plan = build_research_plan(result)
    expected = dict(zip(NAMES[:count], PALETTE_COLORS["distinct_12"], strict=False))
    assert colours(plan) == expected
    assert not preflight.close_colors(plan["panels"][0])
    assert chart_spec(result).category_styles == []
    source = scientific_source(result, "r" * 32)
    figure = {
        "schemaVersion": 2,
        "panels": [{"id": "p1", "label": "A", "layers": [{"kind": "chart", "chartId": "c"}]}],
    }
    artifacts, _ = render_board([source], FigureSpec.model_validate(figure), layers=[[source]])
    assert colours(json.loads(artifacts["plan:A"])) == expected


def test_labels_of_two_panels_that_meet_in_one_take_other_colours() -> None:
    """X and Y have the first colour in charts of their own, and are drawn together in a third."""

    def panel(*labels: str) -> list[dict[str, Any]]:
        styles = palette_styles("distinct_12", list(labels), {})
        spec = {"categoryStyles": styles, "palette": "distinct_12"}
        return [{"scientific": {"spec": spec, "categoryStyleOverrides": []}}]

    panels = [panel("X"), panel("Y"), panel("X", "Y")]
    found = figure_category_styles(panels, COLORS, use_palette=False, grayscale=False)
    assert found["X"]["color"] != found["Y"]["color"]
    assert found["X"]["marker"] == found["Y"]["marker"] == "o"


def chart_of(labels: list[str], *, new: bool) -> list[dict[str, Any]]:
    """A panel of one chart: a new one, or one of 2.6 with the colours of its names."""
    if new:
        spec = {"categoryStyles": palette_styles("distinct_12", labels, {})}
        spec["palette"] = "distinct_12"  # type: ignore[assignment]
        return [{"scientific": {"spec": spec, "categoryStyleOverrides": []}}]
    return [{"scientific": {"spec": {"categoryStyles": [category_style(x) for x in labels]}}}]


# Vehicle and Drug C have one colour in 2.6, and High has the first of the new colours.
SHARED = ["Vehicle", "Control", "Drug C"]


@pytest.mark.parametrize("new_first", [True, False])
def test_a_new_chart_keeps_its_colours_beside_one_of_2_6(new_first: bool) -> None:
    assert len({category_style(label)["color"] for label in SHARED}) == 2
    panels = [chart_of(SHARED, new=new) for new in (new_first, not new_first)]
    found = figure_category_styles(panels, COLORS, use_palette=False, grayscale=False)
    assert [found[x]["color"] for x in SHARED] == PALETTE_COLORS["distinct_12"][:3]


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_no_two_groups_of_a_panel_share_a_colour_beside_a_new_chart(order: tuple[int, ...]) -> None:
    """High and Low are only in charts of 2.6; one of them meets the labels of the new chart."""
    labels = [SHARED, [*SHARED, "High"], ["High", "Low"]]
    panels = [chart_of(labels[i], new=i == 0) for i in order]
    found = figure_category_styles(panels, COLORS, use_palette=False, grayscale=False)
    for panel in labels:
        assert len({found[label]["color"] for label in panel}) == len(panel)


def test_a_chosen_colour_stays_beside_a_new_chart() -> None:
    chosen = {"group": "Control", "color": PALETTE_COLORS["distinct_12"][0], "marker": "D"}
    old = chart_of(SHARED, new=False)
    old[0]["scientific"]["categoryStyleOverrides"] = [chosen]
    panels = [old, chart_of(SHARED, new=True)]
    found = figure_category_styles(panels, COLORS, use_palette=False, grayscale=False)
    assert found["Control"] == chosen
    assert len({style["color"] for style in found.values()}) == 3


def test_charts_of_2_6_keep_their_colours_beside_a_new_chart_of_other_groups() -> None:
    old = [chart_of(SHARED, new=False), chart_of(["High", "Low"], new=False)]
    alone = figure_category_styles(old, COLORS, use_palette=False, grayscale=False)
    assert (
        alone["Vehicle"]["color"] == alone["Drug C"]["color"] == category_style("Vehicle")["color"]
    )
    mixed = figure_category_styles(
        [*old, chart_of(["A", "B"], new=True)], COLORS, use_palette=False, grayscale=False
    )
    assert {label: mixed[label] for label in alone} == alone


COUNTS = {
    "cells": [["", "A", "B"], ["Yes", "4", "7"], ["No", "6", "2"], ["Maybe", "3", "5"]],
}


def test_new_count_and_survival_charts_take_the_palette(tmp_path: Any) -> None:
    survival = [["Time", "Event", "Group"], *(["3", "1", g] for g in GROUPS for _ in range(3))]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research/table/chart"
        for body in (COUNTS, {"tableType": "survival", "cells": survival}):
            response = client.post(base, json=body)
            assert response.status_code == 200, response.text
            legend = response.json()["plan"]["panels"][0]["legend"]
            assert [item["color"] for item in legend] == PALETTE_COLORS["distinct_12"][:3]


def test_a_count_chart_keeps_its_own_palette_in_a_figure() -> None:
    old = CountChartRequest.model_validate(COUNTS)
    assert "palette" not in count_source(old)["countChart"]["request"]
    assert [m["color"] for m in count_chart(old)["plan"]["panels"][0]["marks"]] == COLORS[:3]
    figure = {
        "schemaVersion": 2,
        "panels": [{"id": "p1", "label": "A", "layers": [{"kind": "chart", "chartId": "c"}]}],
    }
    for palette, expected in (
        ("blue_teal", PALETTE_COLORS["distinct_12"][:3]),
        ("okabe_ito", ["#000000", "#e69f00", "#56b4e9"]),
    ):
        spec = FigureSpec.model_validate({**figure, "palette": {"categorical": palette}})
        source = count_source(old.new())
        artifacts, _ = render_board([source], spec, layers=[[source]])
        marks = json.loads(artifacts["plan:A"])["panels"][0]["marks"]
        assert [m["color"] for m in marks if m["kind"] == "rects"] == expected


def test_a_spec_of_2_6_keeps_the_colours_of_its_names() -> None:
    data = prepared(tumour(), TUMOUR)
    old = compute_chart(data, ScientificChartSpec.model_validate({}))
    assert "palette" not in old["spec"] and "categoryStyleOverrides" not in old
    assert {style["color"] for style in old["spec"]["categoryStyles"]} <= set(COLORS)
