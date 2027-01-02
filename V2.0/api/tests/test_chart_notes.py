"""The lines under a new chart: the test as a whole, what has no bracket, and how many values
stand at a place. Charts saved before them keep their plan."""

from __future__ import annotations

from typing import Any

import pytest
from test_group_order import new_chart, prepared

from labviz_api.plan_notes import marked_plan
from labviz_api.preflight import plan_checks
from labviz_api.research_chart_draft import LOOKS

FEEDS = ("casein", "horsebean", "linseed", "meatmeal", "soybean", "sunflower")
UNIT: dict[str, Any] = {
    "test": {"method": "one_way_anova", "unit": "experimental_unit", "comparisons": "tukey"}
}


def table(rows: list[str], **mapping: str) -> dict[str, Any]:
    columns = {"value": "value", "group": "group", "sample": "id", "experimentalUnit": "id"}
    return prepared("\n".join(rows).encode(), columns | mapping)


def groups(*names: str, each: int = 4) -> dict[str, Any]:
    rows = [f"{j}-{i},{name},{10 * j + i}" for j, name in enumerate(names) for i in range(each)]
    return table(["id,group,value", *rows])


def over_time(each: int, *, same_units: bool = False) -> dict[str, Any]:
    rows = [
        f"{g}{i}" + ("" if same_units else f"-{t}") + f",{g},{t},{t + i}"
        for g in "AB"
        for t in range(5)
        for i in range(each)
    ]
    return table(["id,group,hour,value", *rows], x="hour")


def lines(data: dict[str, Any], locale: str = "en", **spec: Any) -> list[str]:
    told: list[str] = marked_plan(new_chart(data, locale=locale, **spec))["disclosures"]
    return told


def test_the_comparisons_without_a_bracket_are_named_on_the_figure() -> None:
    """Six groups have fifteen pairs, and only those with the first are drawn above the data."""
    data = groups(*FEEDS)
    result = new_chart(data, kind="bar_points", **UNIT)
    notes = marked_plan(result)["panels"][0]["notes"]
    assert sum(note["kind"] == "bracket" for note in notes) == 5
    assert lines(data, kind="bar_points", **UNIT)[-1] == (
        "Of 15 comparisons, only the 5 with casein are marked"
    )
    assert lines(data, "zh", kind="bar_points", **UNIT)[-1] == (
        "15 组比较中，图上只标出与 casein 的 5 组"
    )


def test_no_line_where_all_comparisons_are_drawn_or_fewer_were_asked_for() -> None:
    assert not any("marked" in line for line in lines(groups(*FEEDS[:4]), **UNIT))
    for show in ("control", "none"):
        told = lines(groups(*FEEDS), **UNIT, marks={"show": show})
        assert not any("marked" in line for line in told)


def test_too_many_groups_for_any_bracket() -> None:
    told = lines(groups(*(f"G{i}" for i in range(12))), **UNIT)
    assert told[-1] == "None of the 66 comparisons is marked"


@pytest.mark.parametrize(
    ("method", "text"),
    [
        ("one_way_anova", "One-way ANOVA: F(3, 12) = 400, p < 0.0001"),
        ("kruskal_wallis", "Kruskal-Wallis test: H(3) = 14.12, p = 0.0027"),
    ],
)
def test_the_test_as_a_whole_stands_under_the_chart(method: str, text: str) -> None:
    test = {"method": method, "unit": "experimental_unit"}
    assert text in lines(groups(*FEEDS[:4]), test=test)


def test_two_factors_are_named_by_their_columns() -> None:
    rows = [
        f"{a}{s}{i},{a},{s},{3 * i * i + 5 * a + (s == 'm')}"
        for a in (0, 1)
        for s in "mf"
        for i in range(1, 4)
    ]
    data = table(["id,am,sex,value", *rows], group="am", factorB="sex")
    test = {"method": "two_way_anova", "unit": "experimental_unit"}
    told = [line.split(" = ")[0] for line in lines(data, kind="factor_strip", test=test)[-3:]]
    assert told == ["Two-way ANOVA: am F(1, 8)", "sex F(1, 8)", "am × sex F(1, 8)"]


def test_how_many_values_stand_at_one_x() -> None:
    spec: dict[str, Any] = {"kind": "xy", "summary": "mean_sd"}
    assert lines(over_time(2), **spec)[-1] == "n = 2 at each X, n = 10 per group"
    assert lines(over_time(2), "zh", **spec)[-1] == "每个 X 处 n = 2，每组 n = 10"
    # The same animals at each time: one n says it.
    same = lines(over_time(3, same_units=True), **spec)[-1]
    assert same == "n = 3 (15 readings) per group"


def test_one_reading_is_no_mean() -> None:
    told = lines(over_time(1), kind="xy", summary="mean")
    assert told[0] == "One reading at each place"
    assert not any("Mean" in line for line in told)


def test_groups_that_are_only_numbers_have_the_name_of_their_column() -> None:
    def title(data: dict[str, Any], **spec: Any) -> str:
        found: str = marked_plan(new_chart(data, **spec))["panels"][0]["axes"]["x"]["title"]
        return found

    gears = ["id,am,value", *(f"{a}{i},{a},{i + a}" for a in (0, 1) for i in range(4))]
    assert title(table(gears, group="am")) == "am"
    assert title(table(gears, group="am"), notes=None) == ""
    assert title(groups("0", "high")) == ""


def test_a_chart_without_the_field_is_drawn_as_before() -> None:
    data = groups(*FEEDS)
    old = new_chart(data, kind="bar_points", notes=None, **UNIT)
    assert not {"notes"} & old["spec"].keys() and not {"columns", "marksLeftOut"} & old.keys()
    assert marked_plan(old)["disclosures"] == ["Mean ± SD"]
    assert "notes" in LOOKS


def test_a_value_axis_without_a_name_is_told() -> None:
    plan = marked_plan(new_chart(groups("A", "B")))

    def told() -> bool:
        return "value-axis-unnamed" in {found.code for found in plan_checks(plan, {}, set())}

    assert not told()
    plan["panels"][0]["axes"]["y"]["title"] = " "
    assert told()
