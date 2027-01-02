"""New charts draw their groups as the table has them, and no order changes a number."""

from __future__ import annotations

import csv
import io
import itertools
import json
import random
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock
from test_research_chart_api import applied

from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import (
    COVERING_POINTS,
    ScientificChartSpec,
    compute_chart,
    new_chart_spec,
)
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_store import ResearchStore, current_view, present
from labviz_api.saved_work import chart_spec

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
R05 = {"value": "value", "group": "treatment", "sample": "well", "experimentalUnit": "well"}
(DUNNETT,) = [
    case
    for case in json.loads(
        (ROOT / "tests/fixtures/answer_keys/groups.json").read_text(encoding="utf-8")
    )["cases"]
    if case["case"] == "R05 ANOVA Dunnett"
]
GROUPS = ["Vehicle", "Drug 1", "Drug 10"]


def prepared(data: bytes, mapping: dict[str, str], steps: Any = ()) -> dict[str, Any]:
    plan = PreparationPlan.model_validate({"mapping": mapping, "steps": list(steps)})
    return prepare(parse_sources("tests", [("data.csv", data)]), plan)


def shuffled(name: str) -> bytes:
    header, *rows = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    random.Random(7).shuffle(rows)
    return "\n".join([header, *rows]).encode()


def new_chart(data: dict[str, Any], **spec: Any) -> dict[str, Any]:
    return compute_chart(data, new_chart_spec(data, ScientificChartSpec.model_validate(spec)))


def drawn(result: Any) -> list[str]:
    return [group["label"] for group in result["groups"]]


def tumour() -> bytes:
    """Three groups whose names sort with the vehicle last."""
    rows = [
        f"{group[0]}{i}-{j},{group},{800 - 90 * j + 17 * i}"
        for j, group in enumerate(GROUPS)
        for i in range(8)
    ]
    return "\n".join(["mouse,treatment,volume", *rows]).encode()


TUMOUR = {"value": "volume", "group": "treatment", "sample": "mouse", "experimentalUnit": "mouse"}


def test_points_that_would_cover_a_shape_are_left_out_of_a_new_chart() -> None:
    def shown(count: int, kind: str = "violin", **spec: Any) -> bool:
        rows = "".join(f"{i % 97},{'ab'[i % 2]},{i}\n" for i in range(count))
        mapping = {"value": "v", "group": "g"} | ({"x": "x"} if kind == "xy" else {})
        data = prepared(f"v,g,x\n{rows}".encode(), mapping)
        return new_chart_spec(data, ScientificChartSpec(kind=kind, **spec)).show_points

    assert [shown(count) for count in (COVERING_POINTS, COVERING_POINTS + 1)] == [True, False]
    assert shown(COVERING_POINTS + 1, show_points=True)
    # Without its points nothing would be left of these.
    assert shown(COVERING_POINTS + 1, "xy") and shown(COVERING_POINTS + 1, "box_points")


def test_a_new_chart_follows_the_table_or_the_order_it_is_given() -> None:
    data = prepared(tumour(), TUMOUR)
    test = {"method": "one_way_anova", "comparisons": "dunnett"}
    result = new_chart(data, kind="bar_points", summary="mean_sd", test=test)
    assert drawn(result) == GROUPS
    assert result["spec"]["groupOrder"] == "table"
    assert result["spec"]["comparisonOrder"] == GROUPS
    assert result["spec"]["test"]["control"] == "Vehicle"
    panel = build_research_plan(result)["panels"][0]
    assert [tick["label"].split("\n")[0] for tick in panel["axes"]["x"]["ticks"]] == GROUPS
    # Groups not named follow as in the table.
    given = new_chart(data, kind="bar_points", summary="mean_sd", test=test, groupOrder=["Drug 10"])
    assert drawn(given) == ["Drug 10", "Vehicle", "Drug 1"]
    assert given["spec"]["comparisonOrder"] == GROUPS


def test_a_blank_first_cell_does_not_move_its_column() -> None:
    names = ["Zeta", "Alpha", "Mid"]
    step = {
        "kind": "table_to_long",
        "tableType": "column",
        "blocks": [{"label": name, "columns": [name]} for name in names],
    }
    mapping = {
        "value": "value",
        "group": "group",
        "sample": "sample",
        "experimentalUnit": "unit",
    }
    data = prepared(b"Zeta,Alpha,Mid\n,2,3\n4,5,6\n7,8,9\n", mapping, [step])
    assert drawn(new_chart(data)) == names
    assert present(data)["groups"] == names


def test_a_spec_of_2_6_keeps_the_order_of_the_labels() -> None:
    data = prepared(tumour(), TUMOUR)
    old = compute_chart(data, ScientificChartSpec.model_validate({}))
    assert drawn(old) == ["Drug 1", "Drug 10", "Vehicle"]
    assert not {"groupOrder", "comparisonOrder"} & old["spec"].keys()
    # An order named null is that of the labels too.
    assert drawn(new_chart(data, groupOrder=None)) == drawn(old)


def numbers(result: dict[str, Any]) -> dict[str, Any]:
    """The analysis by group and comparison, whatever order they are listed in."""
    analysis: dict[str, Any] = json.loads(json.dumps(result["analysis"]))
    for rows in (analysis["groups"], (analysis["assumptions"] or {}).get("normality", [])):
        rows.sort(key=lambda row: json.dumps([row["group"], row.get("level")]))
    if comparisons := analysis["result"].get("comparisons"):
        comparisons["rows"].sort(key=lambda row: json.dumps([row["groups"], row.get("at")]))
    return analysis


CASES: dict[str, tuple[str, dict[str, str], dict[str, Any]]] = {
    "two groups": (
        "R01_two_groups_unpaired.csv",
        {"value": "value", "group": "group", "sample": "animal", "experimentalUnit": "animal"},
        {"test": {"method": "welch_t"}},
    ),
    "tukey": (
        "R05_treatments_vs_control.csv",
        R05,
        {"test": {"method": "one_way_anova", "comparisons": "tukey"}},
    ),
    "dunnett": (
        "R05_treatments_vs_control.csv",
        R05,
        {"test": {"method": "one_way_anova", "comparisons": "dunnett"}},
    ),
    "games_howell": (
        "R07_unequal_variances.csv",
        {"value": "value", "group": "group"},
        {"test": {"method": "welch_anova", "comparisons": "games_howell", "unit": "observation"}},
    ),
    "dunn": (
        "R08_groups_nonnormal.csv",
        {"value": "value", "group": "group"},
        {"test": {"method": "kruskal_wallis", "comparisons": "dunn", "unit": "observation"}},
    ),
    "two factors": (
        "R09_two_factor.csv",
        {
            "value": "value",
            "group": "genotype",
            "factorB": "treatment",
            "sample": "animal",
            "experimentalUnit": "animal",
        },
        {
            "kind": "factor_bar",
            "summary": "mean_sem",
            "test": {"method": "two_way_anova", "comparisons": "none"},
        },
    ),
    "two factors, groups": (
        "R09_two_factor.csv",
        {
            "value": "value",
            "group": "genotype",
            "factorB": "treatment",
            "sample": "animal",
            "experimentalUnit": "animal",
        },
        {
            "kind": "factor_bar",
            "summary": "mean_sem",
            "test": {"method": "two_way_anova", "comparisons": "within_group"},
        },
    ),
    "repeated": (
        "R12_time_course.csv",
        {
            "value": "glucose",
            "group": "group",
            "sample": "animal",
            "experimentalUnit": "animal",
            "x": "time_min",
        },
        {
            "kind": "xy",
            "summary": "mean_sem",
            "test": {"method": "repeated_anova", "comparisons": "per_time"},
        },
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_the_order_drawn_changes_no_estimate_sign_or_p(name: str) -> None:
    file, mapping, spec = CASES[name]
    data = prepared((FIXTURES / file).read_bytes(), mapping)
    first = new_chart(data, **spec)
    analysis = numbers(first)
    orders = list(itertools.permutations(drawn(first)))
    for order in random.Random(3).sample(orders, min(4, len(orders))):
        other = new_chart(data, **spec, groupOrder=list(order))
        assert drawn(other) == list(order)
        assert numbers(other) == analysis
        listed = [row["group"] for row in other["analysis"]["groups"]]
        # Two groups are listed as they are compared.
        assert list(dict.fromkeys(listed)) == (
            drawn(first) if name == "two groups" else list(order)
        )


def test_the_ratio_of_ec50s_keeps_its_direction() -> None:
    mapping = {
        "value": "viability_pct",
        "group": "compound",
        "x": "concentration_uM",
        "sample": "replicate",
        "experimentalUnit": "replicate",
    }
    data = prepared((FIXTURES / "R13_dose_response.csv").read_bytes(), mapping)
    spec = {"kind": "xy", "fit": {"model": "four_parameter_logistic", "compareEc50": True}}
    first = new_chart(data, **spec)
    names = first["spec"]["comparisonOrder"]
    other = new_chart(data, **spec, groupOrder=names[::-1])
    assert drawn(other) == names[::-1]
    assert other["analysis"]["result"] == first["analysis"]["result"]
    # A named order of comparison turns the ratio around.
    turned = new_chart(data, **spec, comparisonOrder=names[::-1])
    ratio = first["analysis"]["result"]["estimate"]["value"]
    assert turned["analysis"]["result"]["estimate"]["value"] == pytest.approx(1 / ratio)


@pytest.mark.parametrize("control", ["Untreated", None])
def test_dunnett_matches_r_whatever_the_order_of_the_table(control: str | None) -> None:
    """R's key has Untreated as its control, which sorts last and is not first in the rows."""
    raw = shuffled("R05_treatments_vs_control.csv")
    if control is None:
        # The control is the first group of the table when none is named.
        rows = list(csv.reader(io.StringIO(raw.decode())))
        rows[1:] = sorted(rows[1:], key=lambda row: row[1] != "Untreated")
        raw = "\n".join(map(",".join, rows)).encode()
    data = prepared(raw, R05)
    test = {"method": "one_way_anova", "comparisons": "dunnett", "control": control}
    result = new_chart(data, test=test)
    assert result["spec"]["test"]["control"] == "Untreated"
    rows_of = {
        tuple(row["groups"]): row for row in result["analysis"]["result"]["comparisons"]["rows"]
    }
    assert len(rows_of) == 3
    for expected in DUNNETT["comparisons"]:
        row = rows_of[tuple(expected["groups"])]
        assert row["estimate"] == pytest.approx(expected["estimate"], rel=1e-8)
        assert row["statistic"] == pytest.approx(expected["statistic"], rel=1e-8)
        for key in ("p", "lower", "upper"):
            assert row[key] == pytest.approx(expected[key], abs=1e-3), key


def test_a_control_the_data_do_not_have_is_refused() -> None:
    data = prepared(tumour(), TUMOUR)
    test = {"method": "one_way_anova", "comparisons": "dunnett", "control": "Saline"}
    with pytest.raises(PreparationError, match="Saline"):
        new_chart(data, test=test)


NO_ORDER = {"kind": "bar_points", "test": {"method": "one_way_anova"}, "groupOrder": None}


@pytest.mark.parametrize("order", [["Vehicle", "Drug 1"], [*GROUPS, "Saline"], ["Saline"]])
def test_an_order_of_comparison_that_leaves_out_a_group_is_refused(order: list[str]) -> None:
    data = prepared(tumour(), TUMOUR)
    with pytest.raises(PreparationError) as refused:
        new_chart(data, **NO_ORDER, comparisonOrder=order)
    assert refused.value.code == "chart-comparison-order"
    assert refused.value.params == {"groups": "Drug 1, Drug 10, Vehicle"}
    # A stored spec that says so can still be read.
    stored = ScientificChartSpec.model_validate({**NO_ORDER, "comparisonOrder": order})
    assert stored.comparison_order == order


def test_an_order_of_comparison_never_shortens_a_test() -> None:
    data = prepared(tumour(), TUMOUR)
    whole = new_chart(data, **NO_ORDER)["analysis"]["result"]
    assert whole["df"] == [2, 21]
    named = new_chart(data, **NO_ORDER, comparisonOrder=GROUPS[::-1])
    assert named["analysis"]["result"]["df"] == [2, 21]
    # With an order to draw them in, the groups left out follow as the table has them.
    part = new_chart(data, **{**NO_ORDER, "groupOrder": "table"}, comparisonOrder=["Drug 10"])
    assert part["spec"]["comparisonOrder"] == ["Drug 10", "Vehicle", "Drug 1"]
    assert part["analysis"]["result"]["df"] == [2, 21]
    assert compute_chart(data, chart_spec(part))["resultSha256"] == part["resultSha256"]


def test_a_created_chart_and_the_list_of_groups_follow_the_table(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with TestClient(create_app(app_settings)) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        revision = applied(client, identifier, tumour(), {"mapping": TUMOUR})
        created = client.post(f"{base}/charts", json={"revisionId": revision, "spec": {}}).json()
        assert created["spec"]["groupOrder"] == "table"
        assert drawn(created) == GROUPS
        view = client.get(base).json()
        assert view["data"]["groups"] == GROUPS


def listed_and_drawn(client: TestClient, base: str) -> tuple[list[str], list[str]]:
    view = client.get(base).json()
    body = {"revisionId": view["revisionId"], "spec": {}}
    return view["data"]["groups"], drawn(client.post(f"{base}/charts", json=body).json())


def test_the_list_of_groups_is_in_the_order_of_the_chart(tmp_path: Path) -> None:
    """The rows of the first group name no sample."""
    rows = "g,s,v\nB,,1\nB,,2\nB,,3\nA,a1,5\nA,a2,6\nA,a3,7"
    mapping = {"value": "v", "group": "g", "sample": "s"}
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        applied(client, identifier, rows.encode(), {"mapping": mapping})
        base = f"/api/v1/projects/{identifier}/research"
        assert listed_and_drawn(client, base) == (["B", "A"], ["B", "A"])
        with stored_views(tmp_path) as connection:
            connection.execute("DELETE FROM research_public_views")
        assert listed_and_drawn(client, base) == (["B", "A"], ["B", "A"])


@contextmanager
def stored_views(root: Path) -> Iterator[sqlite3.Connection]:
    (path,) = [p for p in root.rglob("*") if p.suffix in {".db", ".sqlite3", ".sqlite"}]
    with ResearchStore(path).connect() as connection:
        yield connection


@pytest.mark.parametrize("rows", [8, 60])
def test_the_list_of_a_project_of_2_6_is_in_the_order_of_the_chart(
    tmp_path: Path, rows: int
) -> None:
    """2.6 stored it sorted. With 60 rows a group the last one is not among those a view shows."""
    lines = [f"{g}{i},{g},{i}" for g in GROUPS for i in range(rows)]
    data = "\n".join(["mouse,treatment,volume", *lines]).encode()
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        applied(client, identifier, data, {"mapping": TUMOUR})
        with stored_views(tmp_path) as connection:
            connection.execute(
                "UPDATE research_public_views SET data_json=json_set(data_json,'$.groups',json(?))",
                (json.dumps(sorted(GROUPS)),),
            )
        base = f"/api/v1/projects/{identifier}/research"
        assert listed_and_drawn(client, base) == (GROUPS, GROUPS)


@pytest.mark.parametrize("rows", [3, 60])
def test_a_project_of_2_5_lists_its_groups_and_levels(tmp_path: Path, rows: int) -> None:
    """2.5 stored neither list. With 60 rows a group a view does not show them all."""
    lines = [f"{g},{t},{i}" for t in ("late", "early") for g in GROUPS for i in range(rows)]
    data = "\n".join(["treatment,time,volume", *lines]).encode()
    mapping = {"value": "volume", "group": "treatment", "factorB": "time"}
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        applied(client, identifier, data, {"mapping": mapping})
        base = f"/api/v1/projects/{identifier}/research"
        now = client.get(base).json()
        assert (now["data"]["groups"], now["data"]["levels"]) == (GROUPS, ["late", "early"])
        with stored_views(tmp_path) as connection:
            connection.execute(
                "UPDATE research_public_views "
                "SET data_json=json_remove(data_json,'$.groups','$.levels','$.levelsOfTable')"
            )
        reply = client.get(base)
        assert reply.status_code == 200, reply.text
        assert reply.json() == now


def test_the_list_of_groups_is_the_same_without_the_stored_view(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with TestClient(create_app(app_settings)) as client:
        unlock(client)
        identifier = project(client)
        applied(client, identifier, tumour(), {"mapping": TUMOUR})
        (path,) = [p for p in tmp_path.rglob("*") if p.suffix in {".db", ".sqlite3", ".sqlite"}]
        store = ResearchStore(path)
        stored = current_view(store, identifier)
        with store.connect() as connection:
            connection.execute("DELETE FROM research_public_views")
        rebuilt = current_view(store, identifier)
        assert rebuilt["data"]["groups"] == GROUPS == stored["data"]["groups"]
