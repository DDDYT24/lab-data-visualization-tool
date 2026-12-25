"""Every point, mean, curve and bracket names the cells it comes from, drawn or saved."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from statistics import geometric_mean, mean, median
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_chart_draft import (
    FIXTURES,
    PAIRED,
    TABLE,
    TABLES,
    Workbench,
    readings,
    rows,
    test_of,
)
from test_research_api import settings, unlock

from labviz_api.engine.stats.methods import METHODS
from labviz_api.main import create_app
from labviz_api.research_trace import runs

Cells = set[tuple[int, int, int]]
SMALL: list[dict[str, Any]] = [
    {"kind": kind, "summary": "mean_ci95", "summaryUnit": "observation"}
    for kind in ("grouped_strip", "bar_points", "box_points", "violin")
]
XY = {"kind": "xy", "summary": "mean_sd", "summaryUnit": "observation"}


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workbench]:
    config = settings(tmp_path_factory.mktemp("trace"))
    with TestClient(create_app(config)) as client:
        unlock(client)
        yield Workbench(client, config)


def spread(found: list[list[int]]) -> Cells:
    return {(source, row, at) for source, at, low, high in found for row in range(low, high + 1)}


def places(view: dict[str, Any], result: dict[str, Any], keep: Any) -> Cells:
    """The cells of the observations kept, from the lineage stored with the chart."""
    sources = [source["id"] for source in result["sources"]]
    found = set()
    for item in (point["observation"] for point in result["points"]):
        if keep(item):
            cell = item["lineage"][0]
            at = view["columns"].index(cell["column"])
            found.add((sources.index(cell["sourceId"]), cell["row"] - 1, at))
    return found


def belongs(entry: dict[str, Any]) -> Any:
    """Whether a value is one of those an entry is about, by its group, level, x or time."""

    def keep(item: dict[str, Any]) -> bool:
        labels, at = entry["groups"], entry["at"]
        own = item["group"] in labels and (
            at is None or at in (item.get("factorB"), item.get("xValue"))
        )
        within = item["group"] == at and bool({item.get("factorB"), item["time"]} & set(labels))
        return own or within

    return keep


def check(view: dict[str, Any], saved: Any) -> list[dict[str, Any]]:
    """The entries of a chart, each compared with the stored result and its plan."""
    _, plan, result = saved
    marks = {mark["id"]: mark for mark in plan["panels"][0]["marks"]}
    # Every single value that is drawn, in every layer, stands in the cell its lineage names.
    drawn = {
        ref for mark in marks.values() if mark["kind"] == "points" for ref in mark["sourceRefs"]
    }
    drawn |= {
        ref
        for mark in marks.values()
        if mark["kind"] == "segments"
        for pair in mark["sourceRefs"]
        for ref in pair
    }
    assert set(view["cells"]) == {p["observation"]["id"] for p in result["points"]}
    assert drawn == (set(view["cells"]) if result["spec"]["showPoints"] else set())
    for point in result["points"]:
        item = point["observation"]
        own = places(view, result, lambda other, id=item["id"]: other["id"] == id)
        assert own == {tuple(view["cells"][item["id"]])}
    brackets = [n for n in plan["panels"][0].get("notes", []) if n["kind"] == "bracket"]
    entries = view["traced"]
    told = {mark for entry in entries for mark in entry["marks"]}
    assert {mark for mark in told if mark.startswith("bracket:")} == {
        f"bracket:{index}" for index in range(len(brackets))
    }
    # What a reader can point at has an entry, and an entry has something to point at.
    wanted = ("summary:", "interval:", "xy-mean:", "xy-error:", "xy-fit:", "xy-regression")
    assert {mark for mark in marks if mark.startswith(wanted)} == told & set(marks)
    for entry in entries:
        keep = belongs(entry)
        assert spread(entry["cells"]) == places(view, result, keep)
        for bracket in (brackets[int(m[8:])] for m in entry["marks"] if m.startswith("bracket:")):
            assert entry["pText"] == bracket["label"]
        for mark in (marks[name] for name in entry["marks"] if name in marks):
            if mark["kind"] == "summary":
                assert (entry["estimate"], entry["n"]) == (mark["y"], [mark["n"]])
            if mark["id"].startswith("xy-mean:"):
                at = entry["index"]
                assert (entry["at"], entry["estimate"]) == (mark["x"][at], mark["y"][at])
    return list(entries)


def numbers(table: dict[str, Any], entry: dict[str, Any]) -> list[float]:
    return [float(table["cells"][row][at]) for _, row, at in spread(entry["cells"])]


@pytest.mark.parametrize("name", TABLES)
def test_a_drawn_and_a_saved_chart_name_the_same_cells(shared: Workbench, name: str) -> None:
    table, specs = TABLES[name]
    marked = [{"marks": {"show": "all", "label": "p"}, **spec} for spec in specs]
    typed = [shared.draft(table=table, spec=spec) for spec in marked]
    revision = shared.save(table)
    for spec, draft in zip(marked, typed, strict=True):
        view, plan, result = shared.chart(revision, spec)
        found = shared.send("GET", f"/charts/{view['id']}/trace")
        assert found == {key: draft[key] for key in ("columns", "cells", "excludedCells", "traced")}
        check(found, (view, plan, result))


@pytest.mark.parametrize("spec", SMALL, ids=lambda spec: spec["kind"])
def test_a_mean_is_the_mean_of_its_cells(shared: Workbench, spec: dict[str, Any]) -> None:
    spec = {
        **spec,
        **test_of("welch_anova", "games_howell"),
        "marks": {"show": "all", "label": "p"},
    }
    entries = shared.draft(table=TABLE, spec=spec)["traced"]
    means = [entry for entry in entries if entry["kind"] == "summary"]
    assert [entry["groups"] for entry in means] == [["Control"], ["Drug"], ["Late"]]
    for entry in means:
        assert entry["estimate"] == pytest.approx(mean(numbers(TABLE, entry)))
        assert entry["n"] == [len(numbers(TABLE, entry))]
        assert entry["lower"] < entry["estimate"] < entry["upper"]
    compared = [entry for entry in entries if entry["kind"] == "comparison"]
    assert len(compared) == 3
    by_group = {entry["groups"][0]: entry for entry in means}
    for entry in compared:
        first, second = (by_group[group] for group in entry["groups"])
        assert entry["estimate"] == pytest.approx(first["estimate"] - second["estimate"])
        assert spread(entry["cells"]) == spread(first["cells"]) | spread(second["cells"])
        assert entry["n"] == [*first["n"], *second["n"]]


def test_a_mean_at_an_x_value_has_the_cells_of_its_row(shared: Workbench) -> None:
    table = TABLES["R12"][0]
    entries = shared.draft(table=table, spec=XY)["traced"]
    assert {len({row for _, row, _ in spread(entry["cells"])}) for entry in entries} == {1}
    for entry in entries:
        (row,) = {row for _, row, _ in spread(entry["cells"])}
        assert float(table["cells"][row][0]) == entry["at"]
        assert entry["estimate"] == pytest.approx(mean(numbers(table, entry)))


def test_brackets_between_levels_have_the_cells_of_one_group(shared: Workbench) -> None:
    table = rows("grouped", "R09", "treatment", "value", "genotype")
    spec = {"kind": "factor_strip", **test_of("two_way_anova", "within_group")}
    entries = shared.draft(table=table, spec=spec | {"marks": {"show": "all", "label": "p"}})
    compared = [entry for entry in entries["traced"] if entry["kind"] == "comparison"]
    assert compared
    for entry in compared:
        header = table["cells"][0]
        names = {next(n for n in header[at::-1] if n) for _, _, at in spread(entry["cells"])}
        levels = {table["cells"][row][0] for _, row, _ in spread(entry["cells"])}
        assert {entry["at"]} | set(entry["groups"]) == names | levels
        assert min(len(names), len(levels)) == 1


@pytest.mark.parametrize("name", PAIRED)
def test_a_paired_chart_names_the_two_readings_of_each_sample(shared: Workbench, name: str) -> None:
    unit, times, method = PAIRED[name]
    (path,) = FIXTURES.glob(f"{name}_*.csv")
    mapping = {"value": "value", "sample": unit, "pair": unit, "time": "condition"}
    plan = {"mapping": {**mapping, "experimentalUnit": unit}}
    revision = shared.apply(path.name, path.read_bytes(), plan)
    spec = {"kind": "paired", "pairTimes": times, **test_of(method)}
    saved = shared.chart(revision, spec | {"marks": {"show": "all", "label": "p"}})
    (entry,) = check(shared.send("GET", f"/charts/{saved[0]['id']}/trace"), saved)
    assert entry["n"] == [len(saved[2]["pairs"])] and entry["groups"] == times
    assert len(spread(entry["cells"])) == 2 * entry["n"][0]


def comparing_tables() -> list[Any]:
    """Every test of a chart, each of its comparisons where a figure can mark one, and a gap."""
    column = readings("column", 3)
    column["cells"][2][1] = ""
    repeated: dict[str, Any] = copy.deepcopy(readings("grouped", 2))
    # Of each group another unit is not read at another level.
    repeated["cells"][2][2] = repeated["cells"][3][7] = ""
    units = copy.deepcopy(repeated) | {"replicates": "experimental_units"}
    cases = []
    for name, method in METHODS.items():
        table, kind = {
            "two_groups": (column, "bar_points"),
            "groups": (column, "grouped_strip"),
            "two_factor": (units, "factor_strip"),
            "repeated": (repeated, "factor_bar"),
        }.get(method.family, (None, ""))
        if table is None:
            assert method.family in {
                "one_sample",
                "association",
                "paired_readings",  # its own test above
                "contingency",
                "survival",
            }
            continue
        for follow_up in method.follow_ups:
            if follow_up == "none" and method.family != "two_groups":
                continue
            named = {"groups": ["A", "B"]} if method.family == "two_groups" else {}
            spec = {"kind": kind, **test_of(name, follow_up, **named)}
            cases.append(pytest.param(table, spec, id=f"{name} {follow_up}"))
    return cases


@pytest.mark.parametrize(("table", "spec"), comparing_tables())
def test_the_n_of_a_comparison_is_that_of_its_cells_and_of_its_means(
    shared: Workbench, table: dict[str, Any], spec: dict[str, Any]
) -> None:
    spec = {**spec, "summary": "mean_sd", "marks": {"show": "all", "label": "p"}}
    entries = shared.draft(table=table, spec=spec)["traced"]
    means = {(e["groups"][0], e["at"]): e for e in entries if e["kind"] == "summary"}
    compared = [entry for entry in entries if entry["kind"] == "comparison"]
    assert compared
    for entry in compared:
        at = entry["at"]
        sides = [means.get((side, at)) or means[at, side] for side in entry["groups"]]
        assert entry["n"] == [side["n"][0] for side in sides]
        assert spread(entry["cells"]) == spread(sides[0]["cells"]) | spread(sides[1]["cells"])
        # One value for each unit, so there are as many cells.
        assert sum(entry["n"]) == len(numbers(table, entry)) == len(spread(entry["cells"]))
    assert any(entry["n"][0] != entry["n"][1] for entry in compared)


def test_technical_repeats_count_as_the_units_the_comparison_names(shared: Workbench) -> None:
    table = TABLES["R10"][0]
    spec = {"marks": {"show": "all", "label": "p"}, **test_of("welch_t")}
    (entry,) = [
        e for e in shared.draft(table=table, spec=spec)["traced"] if e["kind"] == "comparison"
    ]
    rows_of = {row for _, row, _ in spread(entry["cells"])}
    assert entry["unit"] == "experimental_unit" and entry["n"] == [len(rows_of)] * 2
    assert len(spread(entry["cells"])) > sum(entry["n"])


def test_the_ec50s_of_two_curves_stand_with_the_curves(shared: Workbench) -> None:
    table, (spec,) = TABLES["R13 by unit"]
    draft = shared.draft(table=table, spec=spec)
    first, second, entry = draft["traced"]
    result = draft["chart"]["analysis"]["result"]
    assert (first["kind"], second["kind"], entry["kind"]) == ("curve", "curve", "comparison")
    assert entry["marks"] == [*first["marks"], *second["marks"]]
    assert entry["statistic"] == "ec50_ratio" and entry["p"] == result["p"]
    for name in ("lower", "upper", "level"):
        assert entry[name] == result["estimate"][name]
    ec50s = [unit["ec50"] for unit in result["unitEc50s"]]
    n = entry["n"][0]
    ratio = geometric_mean(ec50s[:n]) / geometric_mean(ec50s[n:])
    assert entry["estimate"] == result["estimate"]["value"] == pytest.approx(ratio)
    assert entry["unit"] == "experimental_unit" and sum(entry["n"]) == len(ec50s)
    assert spread(entry["cells"]) == spread(first["cells"]) | spread(second["cells"])
    # Without units there is no comparison: only the curves, each with its own EC50.
    alone = shared.draft(table=table | {"replicates": "experimental_units"}, spec=spec)
    assert [e["kind"] for e in alone["traced"]] == ["curve", "curve"]


def test_an_edited_an_inserted_and_an_excluded_value(shared: Workbench) -> None:
    def cells_of(table: dict[str, Any]) -> tuple[Cells, dict[Any, Cells]]:
        view = shared.draft(table=table, spec=SMALL[0])
        means = {e["groups"][0]: spread(e["cells"]) for e in view["traced"]}
        for entry in view["traced"]:
            assert entry["estimate"] == pytest.approx(mean(numbers(table, entry)))
        return {tuple(cell) for cell in view["cells"].values()}, means

    before, means = cells_of(TABLE)
    edited: dict[str, Any] = copy.deepcopy(TABLE)
    edited["cells"][2][2] = "6"
    assert cells_of(edited) == (before, means)

    longer: dict[str, Any] = copy.deepcopy(TABLE)
    longer["cells"].insert(2, ["", "", "", ""])
    moved = {(source, row + (row >= 2), at) for source, row, at in before}
    assert cells_of(longer)[0] == moved

    left_out = copy.deepcopy(TABLE) | {"excluded": [{"row": 2, "column": 2, "reason": "spilled"}]}
    drawn, means = cells_of(left_out)
    assert drawn == before - {(0, 2, 2)} and (0, 2, 2) not in means["Drug"]


def test_a_median_with_quartiles_and_a_chart_without_a_summary(shared: Workbench) -> None:
    quartiles = {"kind": "grouped_strip", "summary": "median_iqr", "summaryUnit": "observation"}
    for entry in shared.draft(table=TABLE, spec=quartiles)["traced"]:
        assert entry["statistic"] == "median_iqr"
        assert entry["estimate"] == pytest.approx(median(numbers(TABLE, entry)))
    none = shared.draft(table=TABLE, spec={"kind": "grouped_strip", "summary": "none"})
    assert none["traced"] == []


def test_the_trace_of_a_chart_of_another_project_is_not_told(shared: Workbench) -> None:
    response = shared.client.get(f"{shared.url}/charts/unknown/trace")
    assert response.status_code == 404


def test_cells_are_told_as_stretches_of_a_column() -> None:
    cells = [[0, 3, 1], [0, 1, 1], [0, 2, 1], [0, 5, 1], [0, 4, 2], [1, 6, 1]]
    assert runs(cells) == [[0, 1, 1, 3], [0, 1, 5, 5], [0, 2, 4, 4], [1, 1, 6, 6]]


def test_a_stored_plan_and_its_hash_know_nothing_of_the_trace(tmp_path: Path) -> None:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        bench = Workbench(client, config)
        view, plan, result = bench.chart(bench.save(TABLE), SMALL[0])
        before = bench.stored()
        bench.send("GET", f"/charts/{view['id']}/trace")
        assert bench.stored() == before
        assert "traced" not in view and "traced" not in plan and "traced" not in result
