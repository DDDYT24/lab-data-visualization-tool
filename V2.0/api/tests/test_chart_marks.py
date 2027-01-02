"""The brackets of a chart's own test, and the texts of a chart made for a paper."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from test_bound_brackets import bracket
from test_group_order import GROUPS, TUMOUR, new_chart, prepared, tumour
from test_research_charts import prepared_csv
from test_research_tests import R09, R12, r12_by_reading, reference

from labviz_api.chart_notes import bracket_label
from labviz_api.figure_spec import (
    BoundBracket,
    FigureBoardSpec,
    FigureSpec,
    upgrade_board,
)
from labviz_api.plan_notes import STAR_LEGEND, marked_plan
from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_chart_store import told_analysis
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_render import adjusted, panel_marks, render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

DATA = prepared(tumour(), TUMOUR)
TUKEY = {"method": "one_way_anova", "comparisons": "tukey"}
DUNNETT = {"method": "one_way_anova", "comparisons": "dunnett", "control": "Vehicle"}


def many(count: int) -> dict[str, Any]:
    draw = random.Random(3)
    rows = [
        f"m{g}-{i},Dose {g},{800 - 40 * g + draw.gauss(0, 60):.0f}"
        for g in range(count)
        for i in range(5)
    ]
    mapping = {"sample": "mouse", "experimentalUnit": "mouse", "group": "arm", "value": "volume"}
    return prepared("\n".join(["mouse,arm,volume", *rows]).encode(), mapping)


def brackets(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [note for note in plan["panels"][0].get("notes", []) if note["kind"] == "bracket"]


def names(result: dict[str, Any], notes: list[dict[str, Any]]) -> set[tuple[str, ...]]:
    at = {group["position"]: group["label"] for group in result["groups"]}
    return {tuple(at[x] for x in note["x"]) for note in notes}


def without_marks(spec: dict[str, Any]) -> dict[str, Any]:
    return {**spec, "marks": None, "countLabels": None, "wording": None}


def test_a_new_chart_marks_every_comparison_with_the_p_values_of_its_test() -> None:
    result = new_chart(DATA, kind="bar_points", test=TUKEY)
    assert result["spec"]["marks"] == {"show": "all", "control": None, "label": "p"}
    assert (result["spec"]["countLabels"], result["spec"]["wording"]) == ("n", "plain")
    notes = brackets(marked_plan(result))
    rows = result["analysis"]["result"]["comparisons"]["rows"]
    at = {group["label"]: group["position"] for group in result["groups"]}
    expected = {
        (tuple(sorted(at[name] for name in row["groups"])), bracket_label(row["p"], "p"))
        for row in rows
    }
    assert {(tuple(note["x"]), note["label"]) for note in notes} == expected
    assert len(notes) == 3 and result["marksFit"] == "all"


def test_the_screen_is_told_each_p_as_the_figure_marks_it() -> None:
    result = new_chart(DATA, test=TUKEY)
    stored = json.dumps(result["analysis"])
    told = told_analysis(result["analysis"])
    assert told is not None and told["result"]["pText"] == "p < 0.0001"
    assert {note["label"] for note in brackets(marked_plan(result))} == {
        row["pText"] for row in told["result"]["comparisons"]["rows"]
    }
    # What is stored, and hashed, holds numbers only.
    assert json.dumps(result["analysis"]) == stored and "pText" not in stored


def test_a_stored_chart_has_no_marks_and_the_same_plan() -> None:
    spec = ScientificChartSpec.model_validate(
        {"kind": "bar_points", "summary": "mean", "test": TUKEY}
    )
    result = compute_chart(DATA, spec)
    assert not {"marks", "countLabels", "wording"} & result["spec"].keys()
    assert "marksFit" not in result
    assert marked_plan(result) == build_research_plan(result)
    # Going on from it, the workspace sends the three as null.
    asked = {**result["spec"], "categoryStyles": [], **without_marks({}), "groupOrder": None}
    later = new_chart_spec(DATA, ScientificChartSpec.model_validate(asked))
    assert not {"marks", "countLabels", "wording"} & later.model_dump(by_alias=True).keys()


@pytest.mark.parametrize("label", ["p", "stars"])
def test_a_mark_stands_as_the_bracket_of_a_figure_does(label: str) -> None:
    result = new_chart(DATA, kind="bar_points", test=TUKEY, marks={"label": label})
    drawn = marked_plan(result)
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    panel.annotations = [
        bracket(
            method="one_way_anova", comparisonMethod="tukey", pair=row["groups"], labelStyle=label
        )
        for row in result["analysis"]["result"]["comparisons"]["rows"]
    ]
    board = adjusted(build_research_plan(result), panel, {"chart": result})
    assert board is not None
    own, placed = ({tuple(note["x"]): note for note in brackets(plan)} for plan in (drawn, board))
    assert own.keys() == placed.keys()
    assert {x: note["label"] for x, note in own.items()} == {
        x: n["label"] for x, n in placed.items()
    }
    # The order of the stack is the same as well; a chart's own only stands further apart.
    assert min(own.values(), key=lambda note: note["y"])["x"] == brackets(drawn)[0]["x"]
    assert (STAR_LEGEND in drawn["disclosures"]) is (label == "stars")


def test_the_only_mark_of_two_groups_is_at_the_place_of_the_bracket_of_a_figure() -> None:
    data = many(2)
    result = new_chart(data, kind="box_points", test={"method": "welch_t"})
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    panel.annotations = [bracket(pair=["Dose 0", "Dose 1"], labelStyle="p")]
    board = adjusted(build_research_plan(result), panel, {"chart": result})
    assert board is not None
    drawn = marked_plan(result)
    assert brackets(drawn) == brackets(board)
    assert drawn["panels"][0]["axes"]["y"] == board["panels"][0]["axes"]["y"]


def test_marks_stand_apart_above_the_data() -> None:
    result = new_chart(many(5), kind="bar_points", test=TUKEY)
    panel = marked_plan(result)["panels"][0]
    low, high = panel["axes"]["y"]["domain"]
    notes = brackets({"panels": [panel]})
    assert len(notes) == 10
    for index, one in enumerate(notes):
        inside = [
            point["observation"]["value"]
            for point in result["points"]
            if one["x"][0] - 0.4 <= point["x"] <= one["x"][1] + 0.4
        ]
        assert max(inside) < one["foot"] < one["y"] < high
        for other in notes[:index]:
            if one["x"][0] <= other["x"][1] and other["x"][0] <= one["x"][1]:
                # The label of the lower one, 11 points high, has room in 260 of them.
                assert abs(one["y"] - other["y"]) / (high - low) > 0.06


@pytest.mark.parametrize(
    ("count", "fits", "drawn"),
    [(5, "all", 10), (6, "control", 5), (10, "control", 9), (11, "none", 0)],
)
def test_more_marks_than_fit_become_those_with_the_control(
    count: int, fits: str, drawn: int
) -> None:
    result = new_chart(many(count), kind="bar_points", test=TUKEY)
    # What was asked for stays asked for.
    assert (result["spec"]["marks"]["show"], result["marksFit"]) == ("all", fits)
    assert len(brackets(marked_plan(result))) == drawn


@pytest.mark.parametrize(
    ("named", "control"), [(None, GROUPS[0]), (GROUPS[1], GROUPS[1]), ("Gone", GROUPS[0])]
)
def test_only_comparisons_with_the_control(named: str | None, control: str) -> None:
    result = new_chart(
        DATA, kind="bar_points", test=TUKEY, marks={"show": "control", "control": named}
    )
    found = names(result, brackets(marked_plan(result)))
    assert len(found) == 2 and all(control in pair for pair in found)
    assert not brackets(marked_plan(new_chart(DATA, test=TUKEY, marks={"show": "none"})))


def test_a_test_without_comparisons_has_no_marks() -> None:
    omnibus = {"method": "one_way_anova", "comparisons": "none"}
    result = new_chart(DATA, kind="bar_points", test=omnibus)
    assert not brackets(marked_plan(result))


@pytest.mark.parametrize("test", [TUKEY, DUNNETT, {**TUKEY, "comparisons": "none"}])
def test_the_room_of_the_marks_is_kept_while_the_test_is_computed(test: dict[str, Any]) -> None:
    spec = new_chart_spec(
        DATA,
        ScientificChartSpec.model_validate(
            {"kind": "bar_points", "test": test, "marks": {"label": "stars"}}
        ),
    )
    waiting, done = (marked_plan(compute_chart(DATA, spec, compare=c)) for c in (False, True))
    assert not brackets(waiting) and "p =" not in str(waiting)
    assert waiting["panels"][0]["axes"] == done["panels"][0]["axes"]
    assert waiting["planHash"] != done["planHash"]


def test_marks_between_levels_and_of_paired_readings() -> None:
    two_way = {"method": "two_way_anova", "comparisons": "within_group"}
    data = reference("R09_two_factor", R09)
    result = new_chart(data, kind="factor_bar", test=two_way)
    rows = result["analysis"]["result"]["comparisons"]["rows"]
    assert 0 < len(brackets(marked_plan(result))) <= len(rows)
    # Where the levels are not drawn beside each other there is no place for them.
    assert not brackets(marked_plan(new_chart(data, kind="bar_points", test=two_way)))
    readings = prepare(
        parse_sources("test", [("test.csv", r12_by_reading())]),
        PreparationPlan.model_validate(
            {"mapping": R12 | {"sample": "reading", "factorB": "time_min"}}
        ),
    )
    levels = {"method": "repeated_anova", "comparisons": "levels_first"}
    repeated = new_chart(readings, kind="factor_strip", test=levels, marks={"show": "control"})
    assert brackets(marked_plan(repeated))


def test_the_two_readings_of_a_pair_are_no_repeats() -> None:
    rows = [f"a{i},{time},{i + (3 + i % 3) * at}" for i in range(8) for at, time in enumerate("xy")]
    mapping = {"sample": "a", "experimentalUnit": "a", "pair": "a", "time": "t", "value": "v"}
    data = prepared("\n".join(["a,t,v", *rows]).encode(), mapping)
    test = {"method": "paired_t"}
    result = new_chart(data, kind="paired", pairTimes=["x", "y"], test=test)
    plan = marked_plan(result)
    assert plan["disclosures"] == ["n = 8", "Paired t-test: t(7) = 13.13, p < 0.0001"]
    (mark,) = brackets(plan)
    assert mark["label"] == bracket_label(result["analysis"]["result"]["p"], "p")


def board_of(result: dict[str, Any], *notes: BoundBracket, **panel: Any) -> dict[str, Any]:
    spec = FigureSpec.model_validate(
        {
            "schemaVersion": 2,
            "panels": [
                {
                    "id": "p1",
                    "label": "A",
                    "layers": [{"kind": "chart", "chartId": "chart"}],
                    "annotations": [note.model_dump(by_alias=True) for note in notes],
                    **panel,
                }
            ],
        }
    )
    artifacts, _ = render_board([scientific_source(result, "r1")], spec)
    plan: dict[str, Any] = json.loads(artifacts["plan:A"])
    return plan


def test_a_comparison_is_marked_once_on_a_figure() -> None:
    result = new_chart(DATA, kind="bar_points", test=TUKEY)
    taken_over = brackets(board_of(result))
    assert names(result, taken_over) == names(result, brackets(marked_plan(result)))
    # A bracket placed on the figure is the author's own choice of what is marked there.
    placed = bracket(method="one_way_anova", comparisonMethod="tukey", pair=["Vehicle", "Drug 1"])
    assert len(brackets(board_of(result, placed))) == 1
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    assert panel_marks(panel, {"old": compute_chart(DATA, ScientificChartSpec()), "chart": result})
    assert not panel_marks(panel, {"old": None})


def test_limits_chosen_on_a_figure_count_for_more_than_marks_of_a_chart() -> None:
    result = new_chart(DATA, kind="bar_points", test=TUKEY)
    limits = {"x": {}, "y": {"domain": [0, 1000]}}
    drawn = board_of(result, axes=limits)
    assert drawn["panels"][0]["axes"]["y"]["domain"] == [0, 1000]
    assert not brackets(drawn)


def test_units_are_counted_and_readings_only_where_they_differ() -> None:
    def ticks(result: dict[str, Any]) -> list[str]:
        axis = marked_plan(result)["panels"][0]["axes"]["x"]
        return [tick["label"].partition("\n")[2] for tick in axis["ticks"]]

    assert ticks(new_chart(DATA, kind="bar_points")) == ["n = 8"] * 3
    repeats = "\n".join(
        ["m,arm,v", *(f"m{g}{i},{g},{i}.{r}" for g in "AB" for i in range(4) for r in range(3))]
    )
    mapping = {"sample": "m", "experimentalUnit": "m", "group": "arm", "value": "v"}
    data = prepared(repeats.encode(), mapping)
    assert ticks(new_chart(data)) == ["n = 4\n(12 readings)"] * 2
    assert ticks(new_chart(data, locale="zh")) == ["n = 4\n（12 个读数）"] * 2
    assert ticks(new_chart(data, countLabels="none")) == [""] * 2
    # Readings that share a unit are no independent n, also where the summary is of readings.
    by_reading = new_chart(data, summaryUnit="observation")
    assert ticks(by_reading) == ["12 readings"] * 2
    assert ticks(new_chart(prepared_csv("v,g\n0,A\n1,A\n2,B\n3,B\n", group="g"))) == ["n = 2"] * 2


@pytest.mark.parametrize(
    ("spec", "lines"),
    [
        ({}, ["Mean ± SD"]),
        ({"locale": "zh"}, ["均值 ± 标准差"]),
        ({"summary": "median_iqr"}, ["Median with interquartile range"]),
        (
            {"kind": "violin", "summary": "none"},
            ["Violin: Gaussian kernel density of the readings"],
        ),
    ],
)
def test_the_line_under_a_new_chart_says_what_is_drawn(
    spec: dict[str, Any], lines: list[str]
) -> None:
    plan = marked_plan(new_chart(DATA, **{"kind": "bar_points", **spec}))
    assert plan["disclosures"] == lines
    assert plan["panels"][0]["title"] == ""


def test_every_export_shows_the_marks() -> None:
    result = new_chart(DATA, kind="bar_points", test=TUKEY)
    plan = marked_plan(result)
    drawn = draw_plan(plan, formats=("png", "svg", "pdf", "tiff"))
    assert all(drawn[kind] for kind in ("png", "svg", "pdf", "tiff"))
    svg = drawn["svg"].decode()
    assert all(note["label"].replace("<", "&lt;") in svg for note in brackets(plan))
    assert svg.count("n = 8") == 3 and "obs=" not in svg
