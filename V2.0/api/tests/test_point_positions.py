"""A point of a new chart keeps its place beside the others when the table around it changes."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_figure_exports import planned, render, source
from test_figure_layout import figure
from test_research_api import settings
from test_research_reuse import preview, setup

from labviz_api.engine.layers import LAYERS
from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.render_contract import GEOMETRY
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import (
    ScientificChartSpec,
    compute_chart,
    new_chart_spec,
)
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_strip import StripSpec, build_strip
from labviz_api.saved_work import chart_spec

KINDS = [kind for kind, layer in LAYERS.items() if "jitter" in layer.geometry]
Row = tuple[str, str, str, float]
#: Two groups of six values, three at each level of factor B: name, group, level, value.
TABLE: list[Row] = [
    (f"{group}{index}", group, "Low" if index < 3 else "High", 4.0 + 3 * index + 5 * (group == "B"))
    for group in "AB"
    for index in range(6)
]
MAPPING = {"value": "v", "group": "g", "factorB": "d", "notes": "name"}


def prepared(rows: list[Row], excluded: tuple[str, ...] = (), *, name: str = "t.csv") -> Any:
    text = "\n".join(["name,g,d,v", *(",".join(map(str, row)) for row in rows)])
    raw = parse_sources("tests", [(name, text.encode())])
    ids = {row["cells"]["name"]: row["id"] for row in raw["rows"]}
    exclusions = [{"observationId": ids[item], "reason": "spilled"} for item in excluded]
    return prepare(
        raw, PreparationPlan.model_validate({"mapping": MAPPING, "exclusions": exclusions})
    )


def new_chart(data: dict[str, Any], kind: str, **options: Any) -> dict[str, Any]:
    spec = ScientificChartSpec.model_validate({"kind": kind, **options})
    return compute_chart(data, new_chart_spec(data, spec))


def places(result: dict[str, Any], key: str = "x") -> dict[str, float]:
    return {point["observation"]["notes"]: point[key] for point in result["points"]}


def cell(name: str, kind: str) -> set[str]:
    """The points beside `name`: those of its group, or of its level where the kind has them."""
    by_level = LAYERS[kind].x_axis == "groupFactorB"
    (_, group, level, _) = next(row for row in TABLE if row[0] == name)
    return {row[0] for row in TABLE if row[1] == group and (not by_level or row[2] == level)}


def moved(before: dict[str, float], after: dict[str, float]) -> set[str]:
    return {name for name in before.keys() & after.keys() if before[name] != after[name]}


def drawn(result: dict[str, Any]) -> list[tuple[float, float]]:
    marks = build_research_plan(result)["panels"][0]["marks"]
    return [
        point
        for mark in marks
        if mark["kind"] == "points"
        for point in zip(mark["x"], mark["y"], strict=True)
    ]


def test_the_kinds_with_offsets_are_those_tested() -> None:
    assert set(KINDS) == set(LAYERS) - {
        "paired",
        "xy",
        "peaks",
        "frequency",
        "heat_grid",
        "offset_lines",
    }


@pytest.mark.parametrize("kind", KINDS)
def test_one_edited_value_moves_one_point(kind: str) -> None:
    before = new_chart(prepared(TABLE), kind)
    rows = [(*row[:3], 9.5) if row[0] == "A4" else row for row in TABLE]
    after = new_chart(prepared(rows), kind)
    assert places(before) == places(after)
    assert moved(places(before, "y"), places(after, "y")) == {"A4"}
    # Drawn in the same order too, so the same point is the one that changes.
    pairs = list(zip(drawn(before), drawn(after), strict=True))
    assert len(pairs) == len(TABLE)
    assert [now for was, now in pairs if was != now] == [(places(after)["A4"], 9.5)]


@pytest.mark.parametrize("kind", KINDS)
def test_a_row_added_at_the_end_of_a_group_moves_no_point(kind: str) -> None:
    before = places(new_chart(prepared(TABLE), kind))
    end = next(i for i, row in enumerate(TABLE) if row[0] == "A5") + 1
    after = places(
        new_chart(prepared([*TABLE[:end], ("new", "A", "High", 8.0), *TABLE[end:]]), kind)
    )
    assert after.keys() - before.keys() == {"new"}
    assert not moved(before, after)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", ["insert", "delete"])
def test_a_row_put_in_or_taken_out_moves_only_the_later_points_of_its_group(
    kind: str, change: str
) -> None:
    before = places(new_chart(prepared([*TABLE, ("B6", "B", "Low", 6.0)]), kind))
    at = next(i for i, row in enumerate(TABLE) if row[0] == "B1")
    rows = [*TABLE, ("B6", "B", "Low", 6.0)]
    if change == "insert":
        rows.insert(at, ("new", "B", "Low", 7.0))
    else:
        del rows[at]
    after = places(new_chart(prepared(rows), kind))
    later = (cell("B1", kind) | {"B6"}) - {"B0", "B1"}
    assert moved(before, after) == later | ({"B1"} if change == "insert" else set())


@pytest.mark.parametrize("kind", KINDS)
def test_an_excluded_value_keeps_its_position_until_it_is_restored(kind: str) -> None:
    before = new_chart(prepared(TABLE), kind)
    # A violin needs three values in each group, and each level has three.
    without = places(new_chart(prepared(TABLE, ("A1", "B0")), kind))
    assert places(before).keys() - without.keys() == {"A1", "B0"}
    assert not moved(places(before), without)
    assert new_chart(prepared(TABLE), kind)["resultSha256"] == before["resultSha256"]


@pytest.mark.parametrize("kind", KINDS)
def test_groups_in_another_order_take_their_points_with_them(kind: str) -> None:
    before = new_chart(prepared(TABLE), kind)
    chosen = new_chart(prepared(TABLE), kind, groupOrder=["B", "A"])
    in_the_table = new_chart(prepared([*TABLE[6:], *TABLE[:6]]), kind)
    for after in (chosen, in_the_table):
        assert [group["label"] for group in after["groups"]] == ["B", "A"]
        assert places(after, "jitterOffset") == places(before, "jitterOffset")
        assert moved(places(before), places(after)) == places(before).keys()


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_table_from_another_file_gives_the_same_points(kind: str) -> None:
    before = new_chart(prepared(TABLE), kind)
    assert new_chart(prepared(TABLE), kind)["resultSha256"] == before["resultSha256"]
    # Saved again with a blank line at the end, the file is another one and so is every ID.
    text = "\n".join(["name,g,d,v", *(",".join(map(str, row)) for row in TABLE), "", ""])
    again = new_chart(
        prepare(
            parse_sources("another project", [("copy.csv", text.encode())]),
            PreparationPlan.model_validate({"mapping": MAPPING}),
        ),
        kind,
    )
    ids = [{p["observation"]["id"] for p in result["points"]} for result in (before, again)]
    assert not ids[0] & ids[1]
    assert drawn(again) == drawn(before)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("replicates", ["experimental_units", "technical_repeats"])
def test_one_replicate_edited_in_a_typed_table_moves_one_point(kind: str, replicates: str) -> None:
    factor = LAYERS[kind].x_axis == "groupFactorB"
    columns = {label: [label, f"{label} (2)", f"{label} (3)"] for label in ("WT", "KO")}
    step = {
        "kind": "table_to_long",
        "tableType": "grouped" if factor else "column",
        "blocks": [{"label": label, "columns": names} for label, names in columns.items()],
        "rowField": "Dose" if factor else None,
        "replicates": replicates,
    }
    roles = {"value": "value", "group": "group", "sample": "sample", "experimentalUnit": "unit"}
    if replicates == "technical_repeats":
        roles["technicalRepeat"] = "repeat"
    if factor:
        roles["factorB"] = "Dose"

    def chart(*rows: str) -> dict[str, Any]:
        lines = [",".join((["Dose"] if factor else []) + columns["WT"] + columns["KO"])]
        lines += [f"{name},{row}" if factor else row for name, row in zip("LMH", rows, strict=True)]
        return new_chart(
            prepare(
                parse_sources("tests", [("typed.csv", "\n".join(lines).encode())]),
                PreparationPlan.model_validate({"mapping": roles, "steps": [step]}),
            ),
            kind,
        )

    # The second row has two replicates of KO.
    before = drawn(chart("1,2,3,4,5,6", "2,3,4,5,6,", "3,4,6,7,8,9"))
    after = drawn(chart("1,2,3,4,5,6", "2,3,4,5,6,", "3,4,6,7,8.5,9"))
    changed = [(was, now) for was, now in zip(before, after, strict=True) if was != now]
    assert [(was[0] == now[0], was[1], now[1]) for was, now in changed] == [(True, 8.0, 8.5)]
    assert len({x for x, _ in before}) == len(before) == 17


@pytest.mark.parametrize("seed", ["labviz-strip-v1", "other", "种子"])
def test_a_small_group_stays_apart_and_a_large_one_fills_the_width(seed: str) -> None:
    def fractions(count: int, group: str) -> list[float]:
        rows = [(f"{i}", group, "", 1.0) for i in range(count)]
        spec = StripSpec(jitter_seed=seed, jitter_method="group_position")
        strip = build_strip(prepared(rows), spec)
        assert strip["jitterMethod"] == GEOMETRY["jitter"]["positionRule"]
        return sorted(point["jitterOffset"] / 0.6 + 0.5 for point in strip["points"])

    for count, group in itertools.product(range(3, 13), ("A", "B", "")):
        offsets = fractions(count, group)
        # Offsets drawn at random come closer than this in most groups of six or more.
        assert min(b - a for a, b in itertools.pairwise(offsets)) > 0.05
    offsets = fractions(1000, "A")
    assert offsets[0] >= 0 and offsets[-1] <= 1
    for tenth in range(10):
        assert abs(sum(tenth <= 10 * offset < tenth + 1 for offset in offsets) - 100) <= 3


def test_groups_and_seeds_do_not_repeat_one_pattern() -> None:
    offsets = places(new_chart(prepared(TABLE), "grouped_strip"), "jitterOffset")
    assert offsets["A0"] != offsets["B0"]
    other = places(new_chart(prepared(TABLE), "grouped_strip", jitterSeed="other"), "jitterOffset")
    assert moved(offsets, other) == offsets.keys()


def test_levels_a_strip_does_not_draw_apart_share_its_spread() -> None:
    """The strip has both levels in one column, so they take positions of one group."""
    one_level: list[Row] = [(name, group, "Low", value) for name, group, _, value in TABLE]
    both = places(new_chart(prepared(TABLE), "grouped_strip"))
    assert both == places(new_chart(prepared(one_level), "grouped_strip"))


@pytest.mark.parametrize("kind", KINDS)
def test_a_figure_draws_the_points_where_the_chart_has_them(kind: str) -> None:
    result = new_chart(prepared(TABLE), kind)
    plan = build_research_plan(result)
    assert plan["geometry"]["jitter"] == GEOMETRY["jitter"]["positionRule"]
    exported = planned(render([source(result)], FigureSpec.model_validate(figure(["c"], "A"))))
    points = [
        [(mark["x"], mark["y"]) for mark in item["panels"][0]["marks"] if mark["kind"] == "points"]
        for item in (plan, exported)
    ]
    assert points[0] and points[0] == points[1]


@pytest.mark.parametrize("kind", KINDS)
def test_a_chart_without_the_method_places_points_by_their_id(kind: str) -> None:
    result = new_chart(prepared(TABLE), kind, jitterMethod=None)
    assert "jitterMethod" not in result["spec"]
    assert "jitterMethod" not in chart_spec(result).model_dump()
    assert result["jitterMethod"] == "sha256-first-uint32-v1"
    assert build_research_plan(result)["geometry"]["jitter"] == GEOMETRY["jitter"]["rule"]
    ids = [point["observation"]["id"] for point in result["points"]]
    assert ids == sorted(ids)


def test_a_created_chart_and_its_template_hold_the_method(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        base, revision, _, template = setup(client)
        (created,) = client.get(base + "/charts").json()["charts"]
        assert created["spec"]["jitterMethod"] == "group_position"
        recipe = client.get(base + f"/templates/{template}").json()
        assert recipe["charts"][0]["chart"]["jitterMethod"] == "group_position"
        check = preview(client, base, template, revision)
        body = {"token": check["token"], "expectedRevision": revision}
        made = client.post(base + "/template-apply", json=body).json()["chartIds"][0]
        spec = client.get(f"{base}/charts/{made}").json()["spec"]
        assert spec["jitterMethod"] == "group_position"
