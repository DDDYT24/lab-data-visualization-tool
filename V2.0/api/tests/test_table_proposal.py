"""What a new table is taken for before anybody said so, and which chart is drawn of it first."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from labviz_api.engine.layers import LAYERS, first_chart
from labviz_api.engine.layers.base import FirstOf
from labviz_api.main import create_app
from labviz_api.table_proposal import propose_roles, propose_table


def rows(text: str) -> list[list[str]]:
    return [line.split("|") for line in text.split()]


@pytest.mark.parametrize(
    ("table", "table_type", "kind"),
    [
        # Two groups of unequal size, and groups named by numbers of a dose.
        ("WT|KO 1.2|2.1 1.4|2.6 1.1|", "column", "grouped_strip"),
        ("Control|Drug|Drug+X 5.1|6.2|7.7 5.4|6.0|7.9 4.9|6.6|8.1", "column", "grouped_strip"),
        # A curve by its header, by its unit, and by a first column that only rises.
        ("Time|Control|Drug 0|1.0|1.1 2|1.5|2.4 4|2.2|4.9", "xy", "xy"),
        ("浓度(µM)|吸光度 0.1|0.11 1|0.35 10|0.92", "xy", "xy"),
        ("s|a|b 1|3.1|3.0 2|3.4|3.9 4|3.9|5.2 8|4.4|7.1 16|4.6|8.8", "xy", "xy"),
        ("Date|Level 2026-01-02|3.1 2026-01-05|3.4 2026-01-09|2.8", "xy", "xy"),
        # Conditions by groups: with replicates, with one value each, and many of them.
        ("|WT|WT|KO|KO Saline|1.1|1.3|2.0|2.2 Drug|1.9|2.1|4.0|4.4", "grouped", "factor_strip"),
        ("Region|Yield North|3.1 South|4.4 East|2.9", "grouped", "factor_bar"),
        (
            "Gene|S1|S2|S3 " + " ".join(f"G{i}|{i}.1|{i}.5|{i}.9" for i in range(9)),
            "grouped",
            "heat_grid",
        ),
        # Months by years are measured, though they are whole.
        ("Month|1973|1974 Jan|9007|7750 Feb|8106|6981 Mar|8928|8038", "grouped", "factor_strip"),
        # The number of the subject is no axis.
        ("Subject|Before|After 1|5.5|6.1 2|4.9|6.0 3|5.2|5.9", "grouped", "grouped_strip"),
        ("Outcome|Smoker|Never Cancer|12|3 Healthy|40|55", "contingency", None),
        ("Time|Event|Group 5|1|A 8|0|A 3|1|B", "survival", None),
        # Nothing to go by.
        ("WT 1.5", "column", "grouped_strip"),
    ],
)
def test_what_a_pasted_table_seems_to_be(table: str, table_type: str, kind: str | None) -> None:
    assert propose_table(rows(table)) == (table_type, kind)


def test_too_many_values_for_points_show_their_shape() -> None:
    body = [[str(i % 37 + 0.5), str(i % 41 + 0.25)] for i in range(300)]
    assert propose_table([["A", "B"], *body]) == ("column", "violin")


def records(header: str, make: Any, count: int = 40) -> list[list[str]]:
    return [header.split("|"), *([str(cell) for cell in make(i)] for i in range(count))]


@pytest.mark.parametrize(
    ("file", "roles"),
    [
        # The identifier is on no axis, and a code is a group and no measurement.
        (
            records("id|arm|weight", lambda i: (i + 1, "ab"[i % 2], 20.5 + i % 7)),
            {"value": "weight", "kind": "grouped_strip", "group": "arm"},
        ),
        (
            records("sex|age|score", lambda i: (i % 2, 30 + i % 23, i % 5)),
            {"value": "score", "kind": "grouped_strip", "group": "sex"},
        ),
        # The weight and the dose of a subject describe it; what was read is over time.
        (
            records(
                "Subject|Wt|Dose|Time|conc",
                lambda i: (i // 10, 60.5 + i // 10, 4.1, i % 10, 1.5 + (i * 7) % 13),
            ),
            {"value": "conc", "kind": "xy", "x": "Time"},
        ),
        # A repeat is no group, and neither is a sample that has one row.
        (
            records("replicate|dose|rate", lambda i: (f"r{i % 3}", 2 ** (i // 3), 1.5 + i % 17)),
            {"value": "rate", "kind": "xy", "x": "dose"},
        ),
        (
            records("sample|day|v", lambda i: (f"s{i}", i % 6, 1.5 + i % 5), count=8),
            {"value": "v", "kind": "xy", "x": "day"},
        ),
        # What was set comes again and again.
        (
            records("species|humidity|deaths", lambda i: ("ab"[i % 2], 60.5 + i % 4, i % 17)),
            {"value": "deaths", "kind": "grouped_strip", "group": "species"},
        ),
        (
            records("length|width", lambda i: (i % 11 + 0.5, i % 13 + 0.25)),
            {"value": "width", "kind": "xy", "x": "length"},
        ),
        (records("yield", lambda i: (i % 11 + 0.5,)), {"value": "yield", "kind": "frequency"}),
        (
            records("yield", lambda i: (i % 11 + 0.5,), count=5),
            {"value": "yield", "kind": "grouped_strip"},
        ),
        # Each column may be a group of its own.
        (records("WT|KO", lambda i: (i % 11 + 0.5, i % 13 + 0.25)), None),
        (records("name|town", lambda i: (f"n{i}", "ab"[i % 2])), None),
    ],
)
def test_which_columns_of_a_file_are_what(
    file: list[list[str]], roles: dict[str, str] | None
) -> None:
    found = propose_roles(file)
    assert (found and {k: v for k, v in found._asdict().items() if v is not None}) == roles


def test_every_sight_of_a_new_table_has_one_chart() -> None:
    named = [layer.first_for for layer in LAYERS.values() if layer.first_for]
    assert sorted(named) == sorted(get_args(FirstOf))
    assert all(LAYERS[first_chart(shows)].first_for == shows for shows in named)


def test_the_routes_propose_and_store_nothing(tmp_path: Any, monkeypatch: Any) -> None:
    monkeypatch.setenv("LABVIZ_DATABASE_PATH", str(tmp_path / "labviz.db"))
    monkeypatch.setenv("LABVIZ_OBJECT_STORAGE_ROOT", str(tmp_path / "objects"))
    with TestClient(create_app()) as client:
        made = client.post("/api/v1/projects/table", json={"locale": "en", "table": None})
        base = f"/api/v1/projects/{made.json()['projectId']}/research"
        # Spare cells around a range that was copied say nothing.
        cells = [["Time", "A", ""], ["0", "1", ""], ["2", "3", ""], ["", "", ""]]
        answer = client.post(f"{base}/table/proposal", json={"cells": cells})
        assert answer.json() == {"tableType": "xy", "kind": "xy"}
        file = "id,arm,weight\n" + "\n".join(f"{i},{'ab'[i % 2]},{i % 7}.5" for i in range(40))
        read = client.post(f"{base}/inspect", files={"files": ("a.csv", file)}).json()
        assert read["proposal"] == {"value": "weight", "kind": "grouped_strip", "group": "arm"}
        assert client.get(base).json()["revisionId"] is None
