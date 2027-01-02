"""What a new table is taken for before anybody said so, and which chart is drawn of it first."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from labviz_api.engine.layers import LAYERS, first_chart
from labviz_api.engine.layers.base import FirstOf
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.table_proposal import (
    are_records,
    labels_below,
    names_and_values,
    one_name_each,
    propose_roles,
    propose_table,
    proposed_roles,
    unlike_units,
)
from labviz_api.table_rules import canonical


def rows(text: str) -> list[list[str]]:
    return [line.replace("_", " ").split("|") for line in text.split()]


@pytest.mark.parametrize(
    ("table", "table_type", "kind"),
    [
        # Two groups of unequal size, and groups named by numbers of a dose.
        ("WT|KO 1.2|2.1 1.4|2.6 1.1|", "column", "grouped_strip"),
        ("Control|Drug|Drug+X 5.1|6.2|7.7 5.4|6.0|7.9 4.9|6.6|8.1", "column", "grouped_strip"),
        # Neither sorted values nor a strong effect make a group an axis; units and numbers in
        # brackets that both share do not either.
        ("WT|KO 4.9|6.2 5.0|6.0 5.1|6.6 5.4|7.1 5.9|6.8", "column", "grouped_strip"),
        (
            "Control|Low|High 1.1|2.0|3.3 1.2|2.2|3.1 1.4|2.1|3.9 1.9|2.6|3.0",
            "column",
            "grouped_strip",
        ),
        ("siCtrl|siTP53 100|12 96|14 103|11", "column", "grouped_strip"),
        ("Control(mg)|Drug(mg) 1.02|8.4 0.95|7.9 1.10|9.1", "column", "grouped_strip"),
        ("WT(n=3)|KO(n=4) 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("Vehicle|Drug_(10_mg/kg) 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("DMSO_(0.1%)|Drug_(10_µM) 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("WT_(male)|WT_(female) 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("对照|药物（10_µM） 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("Low_dose|High_dose 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        ("Day_0|Day_7 1.02|1.4 0.95|1.9 1.10|1.1", "column", "grouped_strip"),
        # Small whole numbers under the name of a group are its values.
        ("Control|Drug 1|4 2|5 3|6", "column", "grouped_strip"),
        ("WT|KO|Rescue 3|7|4 1|8|2 2|6|3", "column", "grouped_strip"),
        # A curve by its header, by its unit, and by a first column that rises evenly.
        ("Time|Temperature 0|20.1 5|24.5 30|31.0", "xy", "xy"),
        ("µM|Viability 0|100 1|96 5|71 10|44", "xy", "xy"),
        ("Load_(kN)|Shift 0|0 1.5|0.2 1.9|0.7", "xy", "xy"),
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
        ("Eye|Black|Brown|Red Brown|68|119|26 Blue|20|84|17", "contingency", None),
        ("Outcome|Drug|Placebo Improved|40|20 Not_improved|10|30", "contingency", None),
        ("结果|对照|处理 存活|12|20 死亡|8|2", "contingency", None),
        ("Genotype|Case|Control AA|30|28 Aa|70|72", "contingency", None),
        ("Sex|Alive|Dead Male|30|28 Female|70|72", "contingency", None),
        # Whole numbers that were measured, and no cases.
        ("Cell_line|DMSO|Paclitaxel A|1200|300 B|1100|500", "grouped", "factor_strip"),
        ("Strain|LB|M9 A|1200|300 B|1100|500", "grouped", "factor_strip"),
        ("Treatment|Rep1|Rep2|Rep3 Vehicle|120|130|125 Drug|60|55|70", "grouped", "factor_strip"),
        ("Mouse|Day1|Day2 M1|120|230 M2|110|40", "grouped", "factor_strip"),
        ("Line|WT|KO A|120|230 B|110|40", "grouped", "factor_strip"),
        ("Item|Rater_A|Rater_B Q1|3|4 Q2|5|1", "grouped", "factor_strip"),
        # The number of a mouse is no axis, and a name in each row waits for the offer to part it.
        ("Mouse|Tumor 1|120.5 2|130.2 3|118.1 4|140.4", "grouped", "grouped_strip"),
        ("小鼠|肿瘤 1|120.5 2|130.2 3|118.1 4|140.4", "grouped", "grouped_strip"),
        ("Treatment|Value A|1.1 A|1.2 B|2.1 B|2.2", "column", "grouped_strip"),
        ("Time|Event|Group 5|1|A 8|0|A 3|1|B", "survival", None),
        # Runs beside each other: none of them names the rows.
        ("Run_1|Run_2|Run_3 850|960|880 740|940|880 900|960|880 850|930|890", "column", None),
        ("Run_1_(ms)|Run_2_(ms) 850|960 740|940 900|960 850|930", "column", None),
        # Nothing to go by.
        ("WT 1.5", "column", "grouped_strip"),
    ],
)
def test_what_a_pasted_table_seems_to_be(table: str, table_type: str, kind: str | None) -> None:
    found = propose_table(rows(table))
    assert (found.table_type, found.replicates) == (table_type, None)
    assert kind is None or found.kind == kind
    assert (found.kind is None) == (table_type in ("contingency", "survival"))


@pytest.mark.parametrize("again", ["Length", "", "Length ({})"])
def test_replicates_are_known_however_their_name_comes_again(again: str) -> None:
    # A paste numbers the names that come again: "Length (2)".
    header = ["Ferulic acid (mM)", "Length", again.format(2), again.format(3)]
    body = [["0", "7.6", "8", "8.3"], ["0.94", "8.4", "6.9", ""], ["7.5", "1.2", "0.9", "1.1"]]
    assert propose_table([header, *body]) == ("xy", "xy", None)
    named = ["Tension", "Wool A", "Wool A (2)", "Wool B", "Wool B (2)"]
    body = [["L", "26", "30", "27", "14"], ["M", "18", "21", "42", "26"]]
    assert propose_table([named, *body]) == ("grouped", "factor_strip", None)


@pytest.mark.parametrize(
    ("table", "long"),
    [
        ("Treatment|Value A|1.1 A|1.2 B|2.1 B|2.2", {"group": "Treatment", "value": "Value"}),
        ("长度|品种 1.4|甲 1.3|甲 4.5|乙 4.1|乙", {"group": "品种", "value": "长度"}),
        # Another column would be lost, and a name in each row is no group.
        ("Treatment|Dose|Value A|1|1.1 A|2|1.2 B|1|2.1 B|2|2.2", None),
        ("Gene|Value Actb|1.1 Tp53|1.2 Myc|2.1 Gapdh|2.2", None),
        ("WT|KO 1.5|2.5 1.6|2.4 1.4|2.2 1.5|2.1", None),
        # By the names the columns are read with: two can share one, or have none.
        ("Value|Value 1.5|WT 1.6|WT 2.5|KO 2.4|KO", {"group": "Value (2)", "value": "Value"}),
        ("Line| WT|1.5 WT|1.6 KO|2.5 KO|2.4", {"group": "Line", "value": "Line (2)"}),
        # What stands in a column without a name is not lost either.
        ("Line|Value| WT|1.5|NA WT|1.6| KO|2.5| KO|2.4|", None),
    ],
)
def test_names_and_values_alone_are_parted(table: str, long: dict[str, str] | None) -> None:
    assert names_and_values(rows(table)) == long


def test_a_long_table_is_parted_beyond_the_rows_that_are_looked_at() -> None:
    body = [["Ctrl" if i < 2500 else "Drug", f"{i % 37}.5", ""] for i in range(5000)]
    header = ["Arm", "Value", ""]
    assert names_and_values([header, *body]) == {"group": "Arm", "value": "Value"}
    assert propose_table([header, *body]).kind == "violin"
    body[-1][2] = "late"
    assert names_and_values([header, *body]) is None


def test_the_shape_of_a_group_is_shown_where_the_group_has_many_values() -> None:
    few = [["ABC"[i % 3], f"{i % 37}.5"] for i in range(300)]
    assert propose_table([["Arm", "Value"], *few]) == ("column", "grouped_strip", None)


@pytest.mark.parametrize("again", ["{}", "", "{} ({})"])
def test_replicates_without_names_of_rows_are_groups(again: str) -> None:
    # The first column is a replicate like the others, also where its values rise.
    header = [again.format(g, n) if n > 1 else g for g in ("WT", "KO") for n in (1, 2, 3)]
    body = [["11", "15", "11", "20", "22", "25"], ["12", "13", "16", "21", "24", "23"]]
    body += [["14", "12", "18", "26", "27", "22"], ["19", "12", "17", "26", "28", "21"]]
    assert propose_table([header, *body]) == ("column", "grouped_strip", None)


@pytest.mark.parametrize("name", ["Sample", "Mouse ID", "Plate", "Distance (mm)", "Time"])
def test_a_first_column_of_numbers_beside_one_without_a_name_is_no_replicate(name: str) -> None:
    body = [["1", "4.1", "4.3"], ["2", "5.2", "5.0"], ["3", "3.9", "4.4"], ["4", "4.8", "4.6"]]
    assert propose_table([[name, "", ""], *body]).table_type != "column"


def test_rows_of_subjects_at_their_times_are_records() -> None:
    # As ChickWeight in R: weight, Time, Chick, Diet.
    body = [
        [str(40 + 7 * t + c), str(2 * t), str(c), str(c % 2 + 1)]
        for c in range(1, 6)
        for t in range(4)
    ]
    header = ["weight", "Time", "Chick", "Diet"]
    assert are_records([header, *body])
    assert are_records([header, *body[:-3]])
    assert are_records([header, ["", *body[0][1:]], *body[1:]])
    # No word for a time, a time in front, words among them, or two of a name.
    assert not are_records([["weight", "Trial", "Chick", "Diet"], *body])
    assert not are_records([["Time", "weight", "Chick", "Diet"], *body])
    assert not are_records([["weight", "Time", "Chick", "Chick"], *body])
    # Groups beside each other, one of them named by its dose: scores cross each other by chance.
    scores = [[str(i % 5 + 1), str(i * 3 % 5 + 1), str(i * 7 % 5 + 1)] for i in range(30)]
    assert not are_records([["Vehicle", "Placebo", "Dose"], *scores])
    values = [[f"{i}.1", f"{i * 7 % 31}.4", f"{i * 11 % 29}.7"] for i in range(30)]
    assert not are_records([["Vehicle", "Low", "High dose"], *values])


@pytest.mark.parametrize(
    ("header", "named"),
    [
        ("dose|rep1|rep2|rep3", "dose|rep|rep|rep"),
        ("dose|Replicate_1|Replicate_2", "dose|Replicate|Replicate"),
        ("dose|WT_rep1|WT_rep2|KO_rep1|KO_rep2", "dose|WT|WT|KO|KO"),
        ("剂量|对照重复1|对照重复2|药物重复1", "剂量|对照|对照|药物"),
        # Groups with a number, one reading of each, a series in two places, and other columns.
        ("dose|Drug_1|Drug_2", None),
        ("dose|WT_rep1|KO_rep1", None),
        ("dose|WT_rep1|KO_rep1|WT_rep2|KO_rep2", None),
        ("dose|rep1|rep2|mean", None),
        ("rep1|rep2|rep3", None),
    ],
)
def test_names_that_only_number_repeats_are_one_name(header: str, named: str | None) -> None:
    names = header.replace("_", " ").split("|")
    body = [[str(at), *(f"{at}.{i}" for i in range(1, len(names)))] for at in (1, 3, 10)]
    assert one_name_each([names, *body]) == (named and named.split("|"))


def test_an_age_is_not_drawn_beside_a_concentration() -> None:
    """Trial of 2.9, T3: sex, age and a light chain were two groups on one axis of values."""
    file = [["性别", "年龄", "kappa 轻链 (mg/dL)"]] + [
        ["女" if i % 2 else "男", str(50 + i * 7 % 41), f"{i * 13 % 50 / 10 + 0.4:.2f}"]
        for i in range(60)
    ]
    assert are_records(file)
    roles = propose_roles(file)
    assert roles is not None
    assert (roles.value, roles.group) == ("kappa 轻链 (mg/dL)", "性别")


@pytest.mark.parametrize(
    ("names", "mixed"),
    [
        ("Temperature (C)|Nitrate|Turbidity|Oxygen", True),
        ("Length (cm)|Mass (g)", True),
        ("温度（摄氏度）|硝酸盐 (mg/L)", True),
        ("OD600|Glucose (mM)", True),
        ("Sepal (cm)|Petal (cm)", False),
        ("Control|Drug (10 mg/kg)|Drug (50 mg/kg)", False),
        ("Mice (M)|Mice (F)", False),
        ("Weight (M)|Weight (F)", False),
        ("0 h|24 h|48 h", False),
        ("min|max", False),
        ("Ctrl (DMSO)|Drug A", False),
    ],
)
def test_names_of_different_units_have_no_axis_in_common(names: str, mixed: bool) -> None:
    assert unlike_units(names.split("|")) == (names.split("|") if mixed else [])


def test_a_column_that_names_the_groups_makes_records_of_the_rows() -> None:
    # As ToothGrowth in R, with the number of the row in front and without.
    body = [
        [str(i + 1), "VC" if i < 30 else "OJ", str([0.5, 1, 2][i // 10 % 3]), str(4.2 + i % 9)]
        for i in range(60)
    ]
    assert are_records([["id", "supp", "dose", "len"], *body])
    assert are_records([["supp", "dose", "len"], *(row[1:] for row in body)])
    # A name in front of its own values is a grouped table, and two columns are parted.
    assert not are_records([["supp", "len"], *([row[1], row[3]] for row in body)])


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        # Groups beside each other, with a word about each row: a person says which it is.
        ("Control|Drug A|Drug B|Operator", False),
        ("WT|KO|Sex", False),
        ("Sample|Control|Drug|Sex", False),
        ("Vehicle|High dose|Sex", False),
        ("Mouse|Placebo|Metformin|Sex", False),
        ("Mouse|Day 1|Day 7|Sex", False),
        ("ID|0 h|24 h|Sex", False),
        ("编号|低剂量|高剂量|性别", False),
        ("Weight Sham|Weight MCAO|Sex", False),
        ("Weight|Length|Sex", False),
        # One reading in each row, and at most the dose or time it was read at.
        ("Mouse|Weight|Sex", True),
        ("ID|Dose (mg/m2)|Weight|Sex", True),
        # Columns of different quantities have no axis in common: one of them is drawn.
        ("Age|Kappa (mg/dL)|Sex", True),
        ("Height (cm)|Weight (kg)|Sex", True),
        ("Sepal (cm)|Petal (cm)|Sex", False),
    ],
)
def test_groups_beside_a_column_of_names_stay_groups(header: str, expected: bool) -> None:
    names = header.split("|")
    body = [
        [
            *(
                str(i + 1) if name in {"Sample", "Mouse", "ID", "编号"} else f"{i % 5}.{at + 1}"
                for at, name in rest
            ),
            "Ann" if i % 2 else "Bob",
        ]
        for i in range(8)
        for rest in [list(enumerate(names[:-1]))]
    ]
    assert are_records([names, *body]) is expected


def test_too_many_values_for_points_show_their_shape() -> None:
    body = [[str(i % 37 + 0.5), str(i % 41 + 0.25)] for i in range(300)]
    assert propose_table([["A", "B"], *body]) == ("column", "violin", None)


def records(header: str, make: Any, count: int = 40) -> list[list[str]]:
    return [header.split("|"), *([str(cell) for cell in make(i)] for i in range(count))]


@pytest.mark.parametrize(
    ("name", "number"),
    [
        *((name, lambda i: i + 1) for name in ("mouse", "tree", "specimen", "a", "小鼠", "sample")),
        ("MRN", lambda i: 700000 + 37 * i),
        ("patientid", lambda i: 1003 + 3 * i),
        ("学号", lambda i: 20230001 + i),
        ("ear tag", lambda i: 4000 + 3 * i),
        # Each subject has several rows.
        ("animal", lambda i: i // 2 + 1),
    ],
)
def test_what_tells_records_apart_is_on_no_axis(name: str, number: Any) -> None:
    file = records(f"{name}|arm|weight", lambda i: (number(i), "ab"[i % 2], 20.5 + i % 7))
    assert propose_roles(file) == ("weight", first_chart("groups"), "arm", None)
    # Wherever it stands, and beside a column that would be its curve.
    file = records("income|tel", lambda i: (50000 + (i * 77) % 901, 13900000000 + 7123 * i))
    assert propose_roles(file) == ("income", first_chart("values"), None, None)


@pytest.mark.parametrize("name", ["concentration", "浓度", "temperature"])
def test_the_only_numbers_are_the_measurement_though_named_like_an_x(name: str) -> None:
    file = records(f"{name}|arm|day", lambda i: (20 + i * 0.37, "ab"[i % 2], f"day {i % 3}"))
    assert propose_roles(file) == (name, first_chart("groups"), "arm", None)
    file = records(f"{name}|response|arm", lambda i: (i // 5, 5 + i * 1.3, "ab"[i % 2]))
    assert propose_roles(file) == ("response", first_chart("curve"), "arm", name)
    # Weeks that come again and again were set.
    file = records("week|arm", lambda i: (i % 5 * 2, "ab"[i % 2]))
    assert propose_roles(file) == ("week", first_chart("values"), None, None)


def test_a_long_file_in_the_order_of_its_groups_still_shows_them() -> None:
    def proposed(arm: Any, count: int = 9000) -> dict[str, str] | None:
        file = records("row|weight|arm", lambda i: (i + 1, 20.5 + i % 7 / 3, arm(i)), count)
        cells = [dict(zip(file[0], row, strict=True)) for row in file[1:]]
        return proposed_roles({"columns": file[0], "rows": [{"cells": row} for row in cells]})

    groups = {"value": "weight", "kind": first_chart("crowded"), "group": "arm"}
    assert proposed(lambda i: "abc"[i // 3000]) == groups
    assert proposed(lambda i: "abc"[i % 3]) == groups
    alone = {"value": "weight", "kind": first_chart("values")}
    assert proposed(lambda i: "a") == alone
    # Names that go on and on tell the rows apart.
    assert proposed(lambda i: f"batch {i // 30}") == alone


@pytest.mark.parametrize("header", ["id|sex|died", "time|event|arm", "months|status|arm"])
def test_an_answer_of_yes_or_no_is_not_drawn_as_a_measurement(header: str) -> None:
    first = [i + 1 if header.startswith("id") else (i * 7) % 23 + 1 for i in range(40)]
    assert propose_roles(records(header, lambda i: (first[i], i % 2, i // 3 % 2))) is None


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
        named = [["dose", "rep1", "rep2"], ["1", "2", "3"], ["10", "5", "6"]]
        answer = client.post(f"{base}/table/proposal", json={"cells": named})
        assert answer.json() == {"tableType": "xy", "kind": "xy", "header": ["dose", "rep", "rep"]}
        file = "id,arm,weight\n" + "\n".join(f"{i},{'ab'[i % 2]},{i % 7}.5" for i in range(40))
        read = client.post(f"{base}/inspect", files={"files": ("a.csv", file)}).json()
        assert read["proposal"] == {"value": "weight", "kind": "grouped_strip", "group": "arm"}
        assert client.get(base).json()["revisionId"] is None


CURVES = [["0", "1.0", "0.2", "2.0", "0.3"], ["5", "3.1", "0.2", "4.4", "0.1"]] * 2
UNITS = ["h", "mV", "mV", "mV", "mV"]


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ([UNITS], 1),
        ([UNITS, ["", "batch 2", "", "batch 3", ""]], 2),
        ([["", "batch 2", "", "batch 3", ""], UNITS], 2),
        ([["", "mV", "mV", "mV", "mV"]], 1),
        # Words that are no units may be values that are missing.
        ([["", "n.d.", "", "n.d.", ""]], None),
        ([["low", "failed", "", "", ""]], None),
        ([], None),
        ([UNITS] * 4, None),
    ],
)
def test_units_below_the_names_join_them(labels: list[list[str]], expected: int | None) -> None:
    found = labels_below([["Time", "Control", "SD", "Drug (V)", "SD"], *labels, *CURVES])
    assert (found and found[1]) == expected
    if found:
        first = "Time (h)" if UNITS in labels else "Time"
        assert found[0] == [first, "Control (mV)", "SD (mV)", "Drug (V)", "SD (mV)"]


@pytest.mark.parametrize(
    ("names", "comments", "expected"),
    [
        # One long name above all samples, as an instrument writes it: it and the unit are said by
        # the axis.
        (["Intensity"] * 4, ["0 h", "1 h", "4 h", "8 h"], ["0 h", "1 h", "4 h", "8 h"]),
        # Numbers of repeats are no names, alone or behind the name of a sample.
        (["Intensity"] * 4, ["rep1", "rep2", "rep3", "rep4"], ["Intensity (a.u.)"] * 4),
        (
            ["Intensity"] * 4,
            ["wt 重复1", "wt 重复2", "ko 重复1", "ko 重复2"],
            ["wt", "wt", "ko", "ko"],
        ),
        # Between other samples a repeat keeps its number: its name is taken.
        (["Intensity"] * 4, ["wt rep1", "ko rep1", "wt rep2", "ko rep2"], None),
        # Several long names are the groups, and what tells their columns apart joins them.
        (
            ["WT", "WT", "KO", "KO"],
            ["rep1", "rep2"] * 2,
            ["WT (a.u.)", "WT (a.u.)", "KO (a.u.)", "KO (a.u.)"],
        ),
        (
            ["A", "A", "B", "B"],
            ["1 uM", "5 uM"] * 2,
            ["A, 1 uM (a.u.)", "A, 5 uM (a.u.)", "B, 1 uM (a.u.)", "B, 5 uM (a.u.)"],
        ),
        # Repeats of two samples stay repeats of each.
        (["Intensity"] * 4, ["wt", "wt", "ko", "ko"], ["wt", "wt", "ko", "ko"]),
        (["Intensity"] * 4, ["", "1 h", "4 h", "8 h"], ["Intensity (a.u.)", "1 h", "4 h", "8 h"]),
        (["Intensity"] * 4, ["same"] * 4, ["Intensity (a.u.)"] * 4),
        (["A", "B", "C", "D"], ["1 h"] * 4, ["A (a.u.)", "B (a.u.)", "C (a.u.)", "D (a.u.)"]),
        # An error keeps the name it is known by.
        (["Mean", "SD"] * 2, ["wt", "wt", "ko", "ko"], ["wt", "SD", "ko", "SD"]),
    ],
)
def test_samples_under_one_long_name_are_told_apart_by_their_comments(
    names: list[str], comments: list[str], expected: list[str] | None
) -> None:
    rows = [["Shift", *names], ["cm-1", *["a.u."] * 4], ["", *comments], *CURVES]
    assert labels_below(rows) == (["Shift (cm-1)", *(expected or comments)], 2)


@pytest.mark.parametrize(
    ("names", "units", "labels", "groups"),
    [
        # A long name stands above each column, or once above those it belongs to.
        ("WT|WT|KO|KO", "mV|mV|mV|mV", ["rep1|rep2|rep1|rep2"], "WT (mV) 2|KO (mV) 2"),
        ("WT||KO|", "mV|mV|mV|mV", ["rep1|rep2|rep1|rep2"], "WT (mV) 2|KO (mV) 2"),
        ("WT||KO|", "mV||mV|", ["rep1|rep2|rep1|rep2"], "WT (mV) 2|KO (mV) 2"),
        ("WT||KO|", "mV||mV|", [], "WT (mV) 2|KO (mV) 2"),
        ("V|||", "mV|||", ["a|b|c|d"], "a 1|b 1|c 1|d 1"),
        ("|||", "mV|mV|mV|mV", ["a|b|c|d"], "a 1|b 1|c 1|d 1"),
        (
            "WT||KO|",
            "mV||mV|",
            ["0 uM|5 uM|0 uM|5 uM"],
            "WT, 0 uM (mV) 1|WT, 5 uM (mV) 1|KO, 0 uM (mV) 1|KO, 5 uM (mV) 1",
        ),
        ("V|V|V|V", "mV|||", ["a|b|c|d"], "a 1|b 1|c 1|d 1"),
        ("V|V|V|V", "mV|mV|%|%", ["rep1|rep2|rep1|rep2"], "V (mV) 2|V (%) 2"),
        # Which columns repeat each other can stand in any row.
        ("V|V|V|V", "mV|mV|mV|mV", ["A|A|B|B", "rep1|rep2|rep1|rep2"], "A 2|B 2"),
        ("rep1|rep2|rep1|rep2", "mV|mV|mV|mV", ["A|A|B|B"], "A 2|B 2"),
        ("rep1|rep2|rep3|rep4", "mV|mV|mV|mV", [], "rep (mV) 4"),
        ("V|V|V|V", "mV|mV|mV|mV", ["A, rep1|A, rep2|B, rep1|B, rep2"], "A 2|B 2"),
        # A mean and its error, named in either row.
        ("Mean|SD|Mean|SD", "mV|mV|mV|mV", ["A|A|B|B"], "A 2|B 2"),
        ("Mean|SD|Mean|SD", "mV|mV|mV|mV", ["A||B|"], "A 2|B 2"),
        ("A||B|", "mV||mV|", ["Mean|SD|Mean|SD"], "A (mV) 2|B (mV) 2"),
        ("V|V|V|V", "mV|mV|mV|mV", ["A|A|B|B", "Mean|SD|Mean|SD"], "A 2|B 2"),
        ("V|V|V|V", "mV|mV|mV|mV", ["Mean|SD|Mean|SD", "A|A|B|B"], "A 2|B 2"),
        ("V|V|V|V", "mV|mV|mV|mV", ["A mean|A SD|B mean|B SD"], "A 2|B 2"),
        ("A Mean|A SD|B Mean|B SD", "mV|mV|mV|mV", [], "A (mV) 2|B (mV) 2"),
        # A number that comes twice begins a second sample, and nothing says which.
        ("V|V|V|V", "mV|mV|mV|mV", ["rep1|rep2|rep1|rep2"], None),
        ("V|V|V|V", "mV|mV|mV|mV", ["rep1|rep1|rep2|rep2"], None),
        ("V|V|V|V", "mV|mV|mV|mV", ["rep1|rep1|rep1|rep1"], None),
        ("V|V|V|V", "mV|mV|mV|mV", ["A rep1|A rep2|A rep1|A rep2"], None),
        # Lengths and elements are no repeats and no errors.
        (
            "V|V|V|V",
            "mV|mV|mV|mV",
            ["CAG repeat 20|CAG repeat 45|CAG repeat 72|CAG repeat 90"],
            "CAG repeat 20 1|CAG repeat 45 1|CAG repeat 72 1|CAG repeat 90 1",
        ),
        ("As|Se|Pb|Cd", "mV|mV|mV|mV", [], "As (mV) 1|Se (mV) 1|Pb (mV) 1|Cd (mV) 1"),
    ],
)
def test_labels_never_join_two_samples(
    names: str, units: str, labels: list[str], groups: str | None
) -> None:
    """The whole way of a paste, to the groups that are saved."""
    head = [["Time", *names.split("|")[:4]], ["h", *units.split("|")]]
    found = labels_below([*head, *(["", *row.split("|")] for row in labels), *CURVES])
    if groups is None:
        assert found is None
        return
    assert found is not None and found[1] == 1 + len(labels)
    header = one_name_each([found[0], *CURVES]) or found[0]
    proposal = propose_table([header, *CURVES])
    given = proposal.replicates or "experimental_units"
    said = any("SD" in row for row in (names, *labels))
    assert proposal.replicates == ("mean_sd" if said else None)
    blocks = canonical(proposal.table_type, header, replicates=given)[2]
    assert "|".join(f"{block.label} {len(block.columns)}" for block in blocks) == groups


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ("rep1|rep2|rep3", "rep|rep|rep"),
        ("WT rep1|WT rep2|KO rep1|KO rep2", "WT|WT|KO|KO"),
        ("rep1|rep2|rep1|rep2", None),
        ("WT rep1|WT rep2|WT rep1|WT rep2", None),
        ("rep1|rep1|rep2|rep2", None),
        ("CAG repeat 20|CAG repeat 45|CAG repeat 72", None),
    ],
)
def test_repeats_that_begin_again_keep_their_names(names: str, expected: str | None) -> None:
    header = names.split("|")
    rows = [["Dose", *header], *([str(at), *["1"] * len(header)] for at in range(1, 5))]
    assert one_name_each(rows) == (["Dose", *expected.split("|")] if expected else None)


DOSES = ["", "5", "5", "10", "10"]
SIGNALS = ["V", "V", "V", "V"]


@pytest.mark.parametrize(
    ("head", "body", "expected", "row"),
    [
        # Doses in a row of their own are no readings, with and without the units above them.
        ([["Time", *SIGNALS], UNITS, DOSES], CURVES, "table-invalid-x", 2),
        ([["Time", *SIGNALS], DOSES], CURVES, "table-invalid-x", 2),
        ([["Time", "A", "B", "C", "D"], UNITS, DOSES], CURVES, "table-invalid-x", 2),
        (
            [["Time", *SIGNALS], UNITS, ["", "a", "a", "b", "b"], DOSES],
            CURVES,
            "table-invalid-x",
            2,
        ),
        ([["Time", *SIGNALS], ["-", *DOSES[1:]]], CURVES, "table-invalid-x", 2),
        ([["Time", *SIGNALS], DOSES, ["", "1", "2", "1", "2"]], CURVES, "table-invalid-x", 2),
        ([["Time", *SIGNALS], DOSES], CURVES[:1], "table-invalid-x", 2),
        # A spectrum can fall, and its name need not be one that is known.
        (
            [["Width", *SIGNALS], DOSES],
            [[str(at), *CURVES[0][1:]] for at in (40, 20, 10, 5, 0)],
            "table-invalid-x",
            2,
        ),
        (
            [["Strain", *SIGNALS], DOSES],
            [["WT", *CURVES[0][1:]], ["KO", *CURVES[1][1:]]],
            "table-row-label",
            2,
        ),
        # A group may lack its first value.
        ([["WT", "WT", "KO", "KO", "KO"], DOSES], CURVES, None, None),
        ([["WT", "", "KO", "", ""], DOSES], CURVES, None, None),
        ([["A", "B", "C", "D", "E"], ["mV"] * 5, DOSES], CURVES[::-1], None, None),
    ],
)
def test_a_row_of_numbers_without_x_is_no_reading(
    head: list[list[str]], body: list[list[str]], expected: str | None, row: int | None
) -> None:
    rows = [*head, *body]
    header, labels = labels_below(rows) or (rows[0], 0)
    rows = [header, *rows[1 + labels :]]
    found = propose_table(rows)
    request = TableRequest(table_type=found.table_type, cells=rows)
    if not rows[1][0]:
        # Nothing is drawn before the user has said that the row is data.
        assert read_pasted(request)["refusal"]["code"] == "table-labels-open"
        request.data_rows = rows[1:4]
    read = read_pasted(request)["table"]
    raw = parse_sources("a" * 32, [("table.tsv", read["text"].encode())])
    plan = PreparationPlan.model_validate(read["plan"])
    if expected is None:
        assert found.table_type == "column"
        assert len(prepare(raw, plan)["observations"]) == sum(
            bool(cell) for line in rows[1:] for cell in line
        )
        return
    with pytest.raises(PreparationError) as refused:
        prepare(raw, plan)
    assert (refused.value.code, refused.value.params) == (expected, {"row": row})


FOUR = [[str(at), "1.1", "1.2", "5.1", "5.2"] for at in range(4)]


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        # N is nitrogen beside C, and counts are measured: the labels name them as the others.
        (
            "Depth|C|C|N|N cm|%|%|%|% |WT|KO|WT|KO",
            "Depth (cm)|C, WT (%)|C, KO (%)|N, WT (%)|N, KO (%)",
        ),
        (
            "Time|OD|OD|Count|Count h|mM|mM|| |WT|KO|WT|KO",
            "Time (h)|OD, WT (mM)|OD, KO (mM)|Count, WT|Count, KO",
        ),
        # A label by which two columns differ is not dropped.
        (
            "Time|WT|WT|KO|KO h||mV||mV |n|Mean|n|Mean",
            "Time (h)|WT, n|WT, Mean (mV)|KO, n|KO, Mean (mV)",
        ),
        ("Time|V|V|V|V h|mV|%|mV|% |a|b|c|d", "Time (h)|a (mV)|b (%)|c (mV)|d (%)"),
        # A and B are units as well, but not here.
        ("Time|V|V|V|V |A|A|B|B h|mV|mV|mV|mV", "Time (h)|A|A|B|B"),
        # The errors stand in an order that does not tell whose they are.
        ("Time|Mean|Mean|SD|SD h|mV|mV|mV|mV |WT|KO|WT|KO", None),
        # Of the last two nothing is said, though they stand beside others that are named.
        ("Time|V|V|V|V h|mV|mV|mV|mV |WT|KO||", None),
        ("Time|A|B|C|D h|mV|mV|mV|mV s|V|V|V|V", None),
    ],
)
def test_every_label_that_tells_columns_apart_is_kept(head: str, expected: str | None) -> None:
    found = labels_below([*rows(head), *FOUR])
    assert (found and found[0]) == (expected and expected.split("|"))


@pytest.mark.parametrize(
    "table",
    [
        "WT|KO ng/mL|ng/mL <LOQ|<LOQ 1.2|2.5 2.3|3.1 3.4|4.2",
        "WT|KO ng/mL|ng/mL NA|NA 1.2|2.5 2.3|3.1 3.4|4.2",
        "Time|A|B min|mV|mV 0,5|1,5|2,5 1|2|3 2|3|4 3|4|5",
        "Time|A|B min|%|% 1,5|10%|20% 2|12|22 3|14|24 4|15|25",
    ],
)
def test_a_first_row_of_values_is_no_label(table: str) -> None:
    found = labels_below(rows(table))
    assert found and found[1] == 1


@pytest.mark.parametrize(
    ("table", "table_type"),
    [
        # The unit tells X also where a value is missing.
        ("Shift_(cm-1)|A|B |5|10 100|1|2 200|2| 300|4|4 400|5|5", "xy"),
        # Means below the values have no X.
        ("Time|WT|WT|KO|KO 0|1|2|3|4 5|1|2|3|4 10|2|2|3|4 |1.3|2|3|4", "xy"),
        # A comma may be the decimal sign; that is asked when the numbers are read.
        ("Time|V|V 0,5|1,1|1,2 1,5|2,1|2,2 2,5|3,1|3,2", "xy"),
        # The first of two groups that are lettered, and one that is smaller.
        ("Plot_A|Plot_B 12|14 15|18 11|17 19|13", "column"),
        ("Control|Drug 5.1|6 4.9|6.3 |7 |6.6", "column"),
    ],
)
def test_x_is_told_from_a_group_that_lacks_values(table: str, table_type: str) -> None:
    assert propose_table(rows(table)).table_type == table_type


def test_an_n_without_a_unit_stands_beside_its_mean() -> None:
    header = [
        "Time (h)",
        "WT mean (mV)",
        "WT SD (mV)",
        "WT n",
        "KO mean (mV)",
        "KO SD (mV)",
        "KO n",
    ]
    body = [[str(at), "1", "0.1", "3", "2", "0.2", "4"] for at in range(4)]
    assert propose_table([header, *body]) == ("xy", "xy", "mean_sd")
    assert [block.label for block in canonical("xy", header, replicates="mean_sd")[2]] == [
        "WT (mV)",
        "KO (mV)",
    ]


def test_two_errors_in_a_row_are_not_averaged() -> None:
    header = ["Time", "WT", "KO", "SD", "SD"]
    found = propose_table([header, *FOUR])
    read = read_pasted(
        TableRequest(table_type=found.table_type, cells=[header, *FOUR], replicates="mean_sd")
    )
    assert found.replicates == "mean_sd"
    if not read["refusal"]:
        raw = parse_sources("a" * 32, [("table.tsv", read["table"]["text"].encode())])
        with pytest.raises(PreparationError):
            prepare(raw, PreparationPlan.model_validate(read["table"]["plan"]))


def test_two_letters_below_the_names_are_no_units() -> None:
    header = ["", "m1", "m2", "m3", "m4"]
    assert labels_below([header, ["", "M", "F", "M", "F"], *CURVES]) is None
    assert labels_below([header, ["", "V", "V", "V", "V"], *CURVES]) is not None
    assert labels_below([header, ["s", "A", "V", "A", "V"], *CURVES]) is not None


def test_labels_are_only_looked_for_above_numbers() -> None:
    names = [["wt", "1", "2"], ["ko", "3", "4"], ["het", "5", "6"]]
    assert labels_below([["Strain", "Mass", "Width"], ["", "g", "mm"], *names]) is None
    assert labels_below([["Time", "Mass"], ["h", "g"], ["1", "2"]]) is None


@pytest.mark.parametrize("unit", ["mV", "a.u.", "ng/mL"])
def test_an_error_that_repeats_the_unit_stands_beside_its_mean(unit: str) -> None:
    header = ["Time (h)", f"Control ({unit})", f"SD ({unit})", f"Drug ({unit})", f"SD ({unit})"]
    assert propose_table([header, *CURVES]) == ("xy", "xy", "mean_sd")
    # Another unit than the mean has is no error of it.
    header[2] = "SD (%)"
    assert propose_table([header, *CURVES]).replicates is None
