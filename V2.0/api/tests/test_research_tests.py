"""A chart's statistical test reads the chart's units and stores its analysis with the result."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_research_api import project, settings, unlock
from test_research_chart_api import applied

from labviz_api import research_tests
from labviz_api.engine.levels import ordered_levels
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_store import told_analysis
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_outputs import analysis_method
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_store import listed_labels, present

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT.parent / "contracts/fixtures/v25"
KEYS = {
    case["case"]: case
    for case in json.loads(
        (ROOT / "tests/fixtures/answer_keys/location.json").read_text(encoding="utf-8")
    )["cases"]
}


def reference(name: str, mapping: dict[str, str]) -> dict[str, Any]:
    raw = parse_sources("tests", [(f"{name}.csv", (FIXTURES / f"{name}.csv").read_bytes())])
    return prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))


def r01() -> dict[str, Any]:
    return reference(
        "R01_two_groups_unpaired",
        {"value": "value", "group": "group", "sample": "animal", "experimentalUnit": "animal"},
    )


def chart(prepared: dict[str, Any], **spec: Any) -> dict[str, Any]:
    return compute_chart(prepared, ScientificChartSpec.model_validate(spec))


def test_a_chart_without_a_test_keeps_its_spec_and_has_no_analysis() -> None:
    result = chart(r01())
    assert "analysis" not in result and "test" not in result["spec"]


def test_two_groups_read_the_units_and_store_the_analysis() -> None:
    result = chart(r01(), test={"method": "welch_t", "groups": ["Control", "Treated"]})
    analysis = result["analysis"]
    key = KEYS["R01 Welch"]
    assert analysis["result"]["statistic"]["value"] == pytest.approx(key["statistic"], rel=1e-12)
    assert analysis["result"]["p"] == pytest.approx(key["p"], rel=1e-12)
    assert analysis["groups"] == [{"group": "Control", "n": 8}, {"group": "Treated", "n": 8}]
    assert (analysis["method"], analysis["methodVersion"], analysis["analysisUnit"]) == (
        "welch_t",
        "1",
        "experimental_unit",
    )
    assert analysis["observationCount"] == analysis["independentUnitCount"] == 16
    assert len(analysis["inputObservationIds"]) == 16 and analysis["repeats"] is None
    # The second group first reverses the difference.
    reversed_ = chart(r01(), test={"method": "welch_t", "groups": ["Treated", "Control"]})
    assert reversed_["analysis"]["result"]["statistic"]["value"] == pytest.approx(
        -key["statistic"], rel=1e-12
    )
    # The analysis is part of the fingerprinted result.
    assert result["resultSha256"] != chart(r01())["resultSha256"]


def test_technical_repeats_are_tested_as_unit_means_unless_observations_are_chosen() -> None:
    prepared = reference(
        "R10_technical_repeats",
        {
            "value": "value",
            "group": "group",
            "sample": "animal",
            "experimentalUnit": "animal",
            "technicalRepeat": "technical_repeat",
        },
    )
    units = chart(prepared, test={"method": "welch_t"})["analysis"]
    assert units["result"]["statistic"]["value"] == pytest.approx(
        KEYS["R10 Welch on unit means"]["statistic"], rel=1e-12
    )
    assert [group["n"] for group in units["groups"]] == [5, 5] and units["repeats"] is None
    repeats = chart(prepared, test={"method": "welch_t", "unit": "observation"})["analysis"]
    assert [group["n"] for group in repeats["groups"]] == [20, 20]
    assert repeats["repeats"] == {"observations": 40, "units": 10}


def test_paired_readings_compare_the_second_time_minus_the_first() -> None:
    prepared = reference(
        "R03_paired",
        {
            "value": "value",
            "sample": "slice",
            "experimentalUnit": "slice",
            "pair": "slice",
            "time": "condition",
        },
    )
    result = chart(
        prepared, kind="paired", pair_times=["Before", "After"], test={"method": "paired_t"}
    )
    key = KEYS["R03 paired t"]
    assert result["analysis"]["result"]["statistic"]["value"] == pytest.approx(
        key["statistic"], rel=1e-12
    )
    assert result["analysis"]["result"]["estimate"]["value"] == pytest.approx(
        key["estimate"], rel=1e-12
    )
    assert result["analysis"]["analysisUnit"] == "sample"


def test_one_sample_compares_a_group_with_a_value() -> None:
    # A blot holds both conditions, so its ratios are read one per observation.
    prepared = reference("R19_normalised", {"value": "ratio", "group": "condition"})
    result = chart(
        prepared,
        test={"method": "one_sample_t", "groups": ["Treated"], "mu": 1, "unit": "observation"},
    )
    assert result["analysis"]["result"]["p"] == pytest.approx(
        KEYS["R19 one-sample t"]["p"], rel=1e-12
    )


@pytest.mark.parametrize(
    ("spec", "code", "params"),
    [
        (
            {"test": {"method": "welch_t", "groups": ["Control", "Mutant"]}},
            "stats-unknown-group",
            {"group": "Mutant"},
        ),
        (
            {"test": {"method": "welch_t", "groups": ["Control", "Control"]}},
            "stats-choose-groups",
            {},
        ),
        ({"test": {"method": "one_sample_t"}}, "stats-choose-groups", {}),
    ],
)
def test_groups_the_chart_does_not_have_are_refused(
    spec: dict[str, Any], code: str, params: dict[str, Any]
) -> None:
    with pytest.raises(PreparationError) as refused:
        chart(r01(), **spec)
    assert (refused.value.code, refused.value.params) == (code, params)


def test_too_few_units_and_no_variation_are_refused() -> None:
    few = prepare(
        parse_sources("tests", [("few.csv", b"g,v\nA,1\nB,2\nB,3\n")]),
        PreparationPlan.model_validate(
            {"mapping": {"value": "v", "group": "g"}, "analysisUnit": "observation"}
        ),
    )
    with pytest.raises(PreparationError) as refused:
        chart(few, test={"method": "welch_t", "unit": "observation"})
    assert (refused.value.code, refused.value.params) == (
        "stats-too-few",
        {"group": "A", "n": 1, "minimum": 2},
    )
    flat = prepare(
        parse_sources("tests", [("flat.csv", b"g,v\nA,1\nA,1\nB,1\nB,1\n")]),
        PreparationPlan.model_validate(
            {"mapping": {"value": "v", "group": "g"}, "analysisUnit": "observation"}
        ),
    )
    with pytest.raises(PreparationError) as refused:
        chart(flat, test={"method": "welch_t", "unit": "observation"})
    assert refused.value.code == "stats-zero-variance"


def test_a_paired_test_needs_a_paired_chart() -> None:
    with pytest.raises((PreparationError, ValidationError)) as refused:
        ScientificChartSpec.model_validate({"test": {"method": "paired_t"}})
    assert "stats-method-kind" in str(refused.value) or "Paired tests" in str(refused.value)


def test_a_saved_chart_reopens_with_its_stored_analysis(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        url = f"/api/v1/projects/{identifier}/research"
        body = (FIXTURES / "R01_two_groups_unpaired.csv").read_bytes()
        plan = {
            "mapping": {
                "value": "value",
                "group": "group",
                "sample": "animal",
                "experimentalUnit": "animal",
            }
        }
        preview = client.post(
            url + "/preview",
            data={"plan": json.dumps(plan)},
            files={"files": ("R01.csv", body, "text/csv")},
        )
        assert preview.status_code == 200, preview.text
        view = client.post(url + "/apply", json={"token": preview.json()["token"]}).json()
        spec = {
            "kind": "grouped_strip",
            "test": {"method": "mann_whitney", "groups": ["Control", "Treated"]},
        }
        saved = client.post(url + "/charts", json={"revisionId": view["revisionId"], "spec": spec})
        assert saved.status_code == 200, saved.text
        stored = saved.json()
        assert stored["analysis"]["result"]["p"] == pytest.approx(
            KEYS["R01 Mann-Whitney"]["p"], rel=1e-12
        )
        reopened = client.get(f"{url}/charts/{stored['id']}")
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["analysis"] == stored["analysis"]
        assert reopened.json()["resultSha256"] == stored["resultSha256"]


GROUP_KEYS = {
    case["case"]: case
    for case in json.loads(
        (ROOT / "tests/fixtures/answer_keys/groups.json").read_text(encoding="utf-8")
    )["cases"]
}


def test_several_groups_compare_every_group_and_store_their_comparisons() -> None:
    prepared = reference(
        "R06_all_pairs",
        {"value": "value", "group": "treatment", "sample": "sample", "experimentalUnit": "sample"},
    )
    result = chart(prepared, test={"method": "one_way_anova", "comparisons": "tukey"})
    analysis = result["analysis"]
    key = GROUP_KEYS["R06 ANOVA Tukey"]
    assert analysis["result"]["statistic"]["value"] == pytest.approx(key["statistic"], rel=1e-10)
    assert analysis["result"]["df"] == key["parameter"]
    rows = {tuple(row["groups"]): row for row in analysis["result"]["comparisons"]["rows"]}
    assert len(rows) == 10 and analysis["seed"] == 0
    first = key["comparisons"][0]
    assert rows[tuple(first["groups"])]["p"] == pytest.approx(first["p"], abs=1e-8)
    assert [group["n"] for group in analysis["groups"]] == [6] * 5


def test_dunnett_has_no_seed_and_takes_a_named_control() -> None:
    prepared = reference(
        "R05_treatments_vs_control",
        {"value": "value", "group": "treatment", "sample": "well", "experimentalUnit": "well"},
    )
    test = {"method": "one_way_anova", "comparisons": "dunnett", "control": "Untreated"}
    analysis = chart(prepared, test=test)["analysis"]
    # The version says that these numbers are not those of 2.6; Tukey's are.
    assert (analysis["seed"], analysis["methodVersion"]) == (0, "2")
    tukey = chart(prepared, test={"method": "one_way_anova", "comparisons": "tukey"})["analysis"]
    assert tukey["methodVersion"] == "1"
    rows = analysis["result"]["comparisons"]["rows"]
    assert {row["groups"][1] for row in rows} == {"Untreated"} and len(rows) == 3
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={**test, "control": "Missing"})
    assert refused.value.code == "stats-unknown-group"


def test_comparisons_must_follow_their_test() -> None:
    with pytest.raises((PreparationError, ValidationError)) as refused:
        ScientificChartSpec.model_validate(
            {"test": {"method": "kruskal_wallis", "comparisons": "tukey"}}
        )
    assert "stats-follow-up" in str(refused.value) or "do not follow" in str(refused.value)
    with pytest.raises(PreparationError) as chosen:
        chart(r01(), test={"method": "one_way_anova", "groups": ["Control", "Treated"]})
    assert chosen.value.code == "stats-choose-groups"


def design_keys(name: str) -> dict[str, Any]:
    path = ROOT / f"tests/fixtures/answer_keys/{name}.json"
    return {case["case"]: case for case in json.loads(path.read_text(encoding="utf-8"))["cases"]}


def drop_lines(name: str, *prefixes: bytes) -> bytes:
    lines = (FIXTURES / f"{name}.csv").read_bytes().split(b"\n")
    return b"\n".join(line for line in lines if not line.startswith(prefixes))


R09 = {
    "value": "value",
    "group": "genotype",
    "factorB": "treatment",
    "sample": "animal",
    "experimentalUnit": "animal",
}
R12 = {"value": "glucose", "group": "group", "sample": "animal", "experimentalUnit": "animal"}


def assert_effects(result: dict[str, Any], expected: list[dict[str, Any]]) -> None:
    assert [effect["term"] for effect in result["effects"]] == [e["term"] for e in expected]
    for mine, theirs in zip(result["effects"], expected, strict=True):
        assert mine["statistic"]["value"] == pytest.approx(theirs["statistic"], rel=1e-10)
        assert mine["p"] == pytest.approx(theirs["p"], rel=1e-8)


def test_two_factors_are_the_chart_groups_by_factor_b() -> None:
    key = design_keys("two_factor")["R09 genotype x treatment"]
    test = {"method": "two_way_anova", "comparisons": "within_group"}
    analysis = chart(reference("R09_two_factor", R09), test=test)["analysis"]
    assert analysis["design"] == {"between": ["group", "factorB"], "within": None}
    assert analysis["groups"] == [
        {"group": "Knockout", "level": "Drug", "n": 5},
        {"group": "Knockout", "level": "Vehicle", "n": 6},
        {"group": "Wild type", "level": "Drug", "n": 6},
        {"group": "Wild type", "level": "Vehicle", "n": 6},
    ]
    assert_effects(analysis["result"], key["effects"])
    rows = {row["at"]: row for row in analysis["result"]["comparisons"]["rows"]}
    for expected in key["comparisons"]["holm"]:
        assert rows[expected["at"]]["groups"] == expected["groups"]
        assert rows[expected["at"]]["p"] == pytest.approx(expected["p"], rel=1e-8)


def test_two_factors_refuse_an_empty_cell_and_a_missing_factor() -> None:
    # Knockout under Drug is a4-01 to a4-05.
    raw = parse_sources("tests", [("R09.csv", drop_lines("R09_two_factor", b"a4-"))])
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": R09}))
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={"method": "two_way_anova"})
    assert (refused.value.code, refused.value.params) == (
        "stats-empty-cell",
        {"group": "Knockout", "level": "Drug"},
    )
    with pytest.raises(PreparationError) as refused:
        chart(r01(), test={"method": "two_way_anova"})
    assert refused.value.code == "stats-needs-factor"


def r12_by_reading() -> bytes:
    """R12 as a grouped table of repeated units gives it: one sample per reading, the animal the
    unit followed over the rows (factor B)."""
    lines = (FIXTURES / "R12_time_course.csv").read_text(encoding="utf-8").splitlines()
    rows = [line.split(",") for line in lines[1:]]
    return "\n".join(
        ["animal,group,time_min,glucose,reading"]
        + [",".join([*row, f"{row[0]} / {row[2]}"]) for row in rows]
    ).encode()


@pytest.mark.parametrize(("role", "within"), [("factorB", "factorB"), ("x", "xValue")])
def test_repeated_measures_follow_each_unit_over_factor_b_or_x(role: str, within: str) -> None:
    key = design_keys("repeated")["R12 group x time"]
    if role == "factorB":
        mapping = {**R12, "sample": "reading", "factorB": "time_min"}
        raw = parse_sources("tests", [("R12.csv", r12_by_reading())])
        prepared = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    else:
        prepared = reference("R12_time_course", {**R12, "x": "time_min"})
    test = {"method": "repeated_anova", "comparisons": "per_time", "adjustment": "sidak"}
    analysis = chart(prepared, test=test)["analysis"]
    assert analysis["design"] == {"between": ["group"], "within": within}
    assert [str(level).removesuffix(".0") for level in analysis["result"]["levels"]] == key["times"]
    assert analysis["groups"] == [{"group": g, "n": 8} for g in key["groups"]]
    assert_effects(analysis["result"], key["effects"])
    rows = {
        (str(row["at"]).removesuffix(".0"), tuple(row["groups"])): row
        for row in analysis["result"]["comparisons"]["rows"]
    }
    for expected in key["comparisons"]["sidak"]:
        row = rows[expected["at"], tuple(expected["groups"])]
        assert row["p"] == pytest.approx(expected["p"], rel=1e-8)
        assert row["lower"] == pytest.approx(expected["lower"], rel=1e-8)


def test_one_group_over_time_is_the_one_way_design() -> None:
    key = design_keys("repeated")["R12 one-way, Control"]
    raw = parse_sources("tests", [("R12.csv", drop_lines("R12_time_course", b"g2-", b"g3-"))])
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": {**R12, "x": "time_min"}}))
    analysis = chart(prepared, test={"method": "repeated_anova"})["analysis"]
    assert_effects(analysis["result"], key["effects"])
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={"method": "repeated_anova", "comparisons": "per_time"})
    assert refused.value.code == "stats-follow-up"


def test_a_missing_reading_gets_the_mixed_model_and_the_result_names_it() -> None:
    case = {
        entry["case"]: entry
        for entry in json.loads(
            (ROOT / "tests/fixtures/answer_keys/mixed.json").read_text(encoding="utf-8")
        )["cases"]
    }["drop-out"]
    data = reference("R12_time_course", {**R12, "x": "time_min"})
    animals = sorted({item["experimentalUnit"] for item in data["observations"]})
    gone = [
        f"{animal},{label},{time},".encode()
        for animal, label, row in zip(animals, case["labels"], case["readings"], strict=True)
        for time, value in zip(case["times"], row, strict=True)
        if value is None
    ]
    raw = parse_sources("tests", [("R12.csv", drop_lines("R12_time_course", *gone))])
    assert len(raw["rows"]) == 134
    mapping = {**R12, "x": "time_min"}
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    for asked in ("repeated_anova", "mixed_model"):
        test = {"method": asked, "comparisons": "per_time"}
        analysis = chart(prepared, test=test)["analysis"]
        assert (analysis["method"], analysis["parameters"]["method"]) == ("mixed_model", asked)
        assert analysis["groups"] == [{"group": g, "n": 8} for g in case["groups"]]
        assert analysis["observationCount"] == 134
        assert analysis["result"]["missing"]["dropOut"] is True
        for mine, theirs in zip(analysis["result"]["effects"], case["effects"], strict=True):
            assert mine["statistic"]["value"] == pytest.approx(theirs["statistic"], rel=1e-6)
        footnote = analysis_method(analysis, "en")
        assert footnote.startswith("We used Mixed model (REML) (Kenward–Roger degrees of freedom, ")
        assert "10 of 144 readings missing, 4 units without readings after some level" in footnote
        assert "comparisons at each time on the fitted model, Holm adjustment" in footnote
        assert "144 个读数中缺失 10 个，4 个单位从某个水平起不再有读数" in analysis_method(
            analysis, "zh"
        )
    # Complete readings keep the analysis they had, unless the mixed model is asked for.
    assert chart(data, test={"method": "repeated_anova"})["analysis"]["method"] == "repeated_anova"
    assert chart(data, test={"method": "mixed_model"})["analysis"]["method"] == "mixed_model"


def days(labels: tuple[str, ...], units: int = 3) -> dict[str, Any]:
    rows = [
        f"{g},{g}{u},{g}{u} {day},{day},{10 * k + u + (u * k) % 3 + (g == 'B')}"
        for g in "AB"
        for u in range(1, units + 1)
        for k, day in enumerate(labels)
    ]
    raw = parse_sources("tests", [("days.csv", "\n".join(["g,u,reading,day,v", *rows]).encode())])
    mapping = {
        "value": "v",
        "group": "g",
        "sample": "reading",
        "experimentalUnit": "u",
        "factorB": "day",
    }
    return prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))


def test_text_levels_are_ordered_as_the_chart_says_and_as_text_without_an_order() -> None:
    prepared = days(("Day 14", "Day 7", "Day -3"))
    test = {"method": "repeated_anova", "comparisons": "levels_first"}

    def drawn(**spec: Any) -> tuple[list[str], list[list[str]]]:
        result = chart(prepared, kind="factor_strip", test=test, **spec)
        assert result["factorLevels"] == result["analysis"]["result"]["levels"]
        rows = result["analysis"]["result"]["comparisons"]["rows"]
        assert [row["at"] for row in rows] == ["A", "A", "B", "B"]
        return result["factorLevels"], [row["groups"] for row in rows[:2]]

    assert drawn() == (["Day -3", "Day 14", "Day 7"], [["Day 14", "Day -3"], ["Day 7", "Day -3"]])
    assert drawn(level_order="natural")[0] == ["Day -3", "Day 7", "Day 14"]
    # That of the table, unless the levels differ by their number alone.
    assert drawn(level_order="table")[0] == ["Day -3", "Day 7", "Day 14"]
    # The levels named come first, the others after them in natural order.
    assert drawn(level_order=["Day 14", "Gone"])[0] == ["Day 14", "Day -3", "Day 7"]
    # A chart without an order holds no field for it, so its hash is V2.5's.
    assert "levelOrder" not in chart(prepared, kind="factor_strip")["spec"]
    with pytest.raises(ValidationError):
        ScientificChartSpec.model_validate({"level_order": ["a", "a"]})


def test_the_levels_of_a_new_chart_follow_the_table() -> None:
    prepared = days(("Vehicle", "10 µM", "Combination"))
    test = {"method": "repeated_anova", "comparisons": "levels_first"}
    result = chart(prepared, kind="factor_strip", test=test, level_order="table")
    assert result["factorLevels"] == ["Vehicle", "10 µM", "Combination"]
    analysis = result["analysis"]["result"]
    assert analysis["levels"] == result["factorLevels"]
    # Each is compared with the first of them.
    assert {row["groups"][1] for row in analysis["comparisons"]["rows"]} == {"Vehicle"}
    assert listed_labels(prepared)["levels"] == result["factorLevels"]


@pytest.mark.parametrize(
    ("labels", "ordered"),
    [
        (("10 µM", "2.5 µM", "Vehicle"), ["2.5 µM", "10 µM", "Vehicle"]),
        (("Day-14", "Day-7"), ["Day-7", "Day-14"]),  # a hyphen, not a sign
        (("8-24 h", "0-8 h"), ["0-8 h", "8-24 h"]),
        (("a10b2", "a10b10", "a9"), ["a9", "a10b2", "a10b10"]),
        (("10", "9", "x"), ["9", "10", "x"]),
        (("1e-9 M", "1e-3 M", "1e-10 M"), ["1e-10 M", "1e-9 M", "1e-3 M"]),
        (("1,000 nM", "200 nM", "30 nM"), ["30 nM", "200 nM", "1,000 nM"]),
    ],
)
def test_natural_order_reads_the_numbers_in_a_label(
    labels: tuple[str, ...], ordered: list[str]
) -> None:
    assert ordered_levels(set(labels), "natural") == ordered


def test_a_comparison_without_variation_is_refused_by_name() -> None:
    # Tumours that have not grown yet: every volume is 0 on the first two days.
    rows = [f"{u},{day},{v}" for u in range(4) for day, v in ((0, 0), (3, 0), (7, 5 + u * u))]
    raw = parse_sources("tests", [("flat.csv", "\n".join(["u,day,v", *rows]).encode())])
    mapping = {"value": "v", "sample": "u", "experimentalUnit": "u", "x": "day"}
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    assert chart(prepared, test={"method": "repeated_anova"})["analysis"]
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={"method": "repeated_anova", "comparisons": "levels_first"})
    assert (refused.value.code, refused.value.params) == (
        "stats-comparison-variance",
        {"comparison": "3 − 0"},
    )


def test_the_footnote_names_the_first_level() -> None:
    result = chart(
        days(("Day 0", "Day 7", "Day 14")),
        kind="factor_strip",
        test={"method": "repeated_anova", "comparisons": "levels_first"},
        level_order=["Day 7"],
    )
    assert "each level with Day 7 within each group" in analysis_method(result["analysis"], "en")
    assert "各水平与 Day 7 比较（在各组内）" in analysis_method(result["analysis"], "zh")


def test_a_view_lists_every_level_though_it_shows_the_first_rows() -> None:
    view = present(days(tuple(f"Day {k}" for k in range(20)), units=5))
    assert len(view["observations"]) == 100 and len(view["levels"]) == 20
    assert view["groups"] == ["A", "B"]


def test_too_many_level_comparisons_are_refused_before_they_are_computed() -> None:
    prepared = days(tuple(f"Day {k}" for k in range(40)))
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={"method": "repeated_anova", "comparisons": "levels_all"})
    assert (refused.value.code, refused.value.params) == (
        "stats-many-comparisons",
        {"n": 1560, "limit": 1000},
    )


def test_repeated_measures_refuse_an_empty_cell_and_observations_as_n() -> None:
    gone = [f"g2-{animal},Diet,60,".encode() for animal in range(1, 9)]
    raw = parse_sources("tests", [("R12.csv", drop_lines("R12_time_course", *gone))])
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": {**R12, "x": "time_min"}}))
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test={"method": "repeated_anova"})
    assert (refused.value.code, refused.value.params) == (
        "stats-empty-cell",
        {"group": "Diet", "level": "60.0"},
    )
    with pytest.raises((PreparationError, ValidationError)) as invalid:
        ScientificChartSpec.model_validate(
            {"test": {"method": "repeated_anova", "unit": "observation"}}
        )
    assert "stats-repeated-unit" in str(invalid.value) or "not observations" in str(invalid.value)


ASSOCIATION_KEYS = design_keys("association")
R18 = {"value": "response", "x": "predictor", "sample": "sample", "experimentalUnit": "sample"}


def test_association_reads_each_unit_s_x_against_its_value() -> None:
    prepared = reference("R18_association", R18)
    for method, case in (("pearson", "R18 Pearson"), ("spearman", "R18 Spearman")):
        analysis = chart(prepared, test={"method": method})["analysis"]
        key = ASSOCIATION_KEYS[case]
        assert analysis["result"]["estimate"]["value"] == pytest.approx(key["estimate"], rel=1e-12)
        assert analysis["result"]["p"] == pytest.approx(key["p"], rel=1e-10)
        assert analysis["groups"] == [{"group": None, "n": 12}]
        assert analysis["assumptions"] is None
    with pytest.raises(PreparationError) as refused:
        chart(r01(), test={"method": "pearson", "groups": ["Control"]})
    assert refused.value.code == "stats-needs-factor"
    anonymous = reference("R18_association", {"value": "response", "x": "predictor"})
    with pytest.raises(PreparationError) as refused:
        chart(anonymous, test={"method": "pearson"})
    assert refused.value.code == "chart-unknown-summary-unit"


def test_the_assumption_checks_are_stored_beside_the_test() -> None:
    checks = chart(r01(), test={"method": "welch_t"})["analysis"]["assumptions"]
    shapiro = {
        test["group"]: test
        for test in ASSOCIATION_KEYS["Shapiro-Wilk"]["tests"]
        if test["data"] == "R01_two_groups_unpaired"
    }
    for entry in checks["normality"]:
        assert entry["n"] == 8
        assert entry["shapiroWilk"]["p"] == pytest.approx(shapiro[entry["group"]]["p"], rel=1e-10)
    (spread,) = [
        test
        for test in ASSOCIATION_KEYS["Brown-Forsythe"]["tests"]
        if test["data"] == "R01_two_groups_unpaired"
    ]
    assert checks["brownForsythe"]["p"] == pytest.approx(spread["p"], rel=1e-10)


R19 = {"value": "ratio", "group": "condition"}
TREATED = {"method": "one_sample_t", "groups": ["Treated"], "mu": 1, "unit": "observation"}


@pytest.mark.parametrize(
    ("mapping", "by", "case"),
    [
        ({**R19, "batch": "blot"}, "batch", "R19 normalised by blot, one-sample t"),
        (R19, "chart", "R19 normalised to the control mean, one-sample t"),
    ],
)
def test_values_normalised_to_the_control_are_drawn_and_tested(
    mapping: dict[str, str], by: str, case: str
) -> None:
    prepared = reference("R19_normalised", mapping)
    result = chart(prepared, normalise={"control": "Control"}, test=TREATED)
    assert result["normalisation"]["by"] == by and result["unit"] == "fold"
    assert len(result["normalisation"]["divisors"]) == (4 if by == "batch" else 1)
    key = KEYS[case]
    assert result["analysis"]["result"]["p"] == pytest.approx(key["p"], rel=1e-10)
    treated = sorted(p["y"] for p in result["points"] if p["observation"]["group"] == "Treated")
    assert treated == pytest.approx(sorted(key["inputs"]["x"]), rel=1e-12)
    controls = [p["y"] for p in result["points"] if p["observation"]["group"] == "Control"]
    if by == "batch":
        assert controls == pytest.approx([1.0] * 4, rel=1e-12)
    percent = chart(
        prepared, normalise={"control": "Control", "scale": "percent"}, test={**TREATED, "mu": 100}
    )
    assert percent["unit"] == "%"
    assert percent["analysis"]["result"]["p"] == pytest.approx(key["p"], rel=1e-10)


def test_welch_anova_names_constant_groups_after_batch_normalisation() -> None:
    prepared = reference("R19_normalised", {**R19, "batch": "blot"})
    with pytest.raises(PreparationError) as refused:
        chart(
            prepared,
            normalise={"control": "Control"},
            test={"method": "welch_anova", "unit": "observation", "comparisons": "games_howell"},
        )
    assert refused.value.code == "stats-welch-zero-variance"
    assert refused.value.params == {"groups": "Control"}
    assert (
        "choose a test that accepts constant groups or use a different normalisation"
        in str(refused.value).lower()
    )


def test_a_chart_without_normalisation_keeps_its_values_and_spec() -> None:
    result = chart(reference("R19_normalised", R19))
    assert "normalisation" not in result and "normalise" not in result["spec"]
    assert result["unit"] != "fold"


def test_normalisation_refuses_a_batch_without_control_and_a_zero_control() -> None:
    raw = parse_sources("tests", [("R19.csv", drop_lines("R19_normalised", b"b3,Control"))])
    prepared = prepare(raw, PreparationPlan.model_validate({"mapping": {**R19, "batch": "blot"}}))
    with pytest.raises(PreparationError) as refused:
        chart(prepared, normalise={"control": "Control"})
    assert (refused.value.code, refused.value.params) == (
        "chart-normalise-control",
        {"batch": "b3"},
    )
    with pytest.raises(PreparationError) as refused:
        chart(reference("R19_normalised", R19), normalise={"control": "Vehicle"})
    assert (refused.value.code, refused.value.params) == (
        "stats-unknown-group",
        {"group": "Vehicle"},
    )
    zero = prepare(
        parse_sources("tests", [("zero.csv", b"g,v\nControl,0\nControl,0\nTreated,2\n")]),
        PreparationPlan.model_validate({"mapping": {"value": "v", "group": "g"}}),
    )
    with pytest.raises(PreparationError) as refused:
        chart(zero, normalise={"control": "Control"})
    assert refused.value.code == "chart-normalise-zero"


@pytest.mark.parametrize(
    ("body", "mapping", "test"),
    [
        (
            b"g,b,v\nA,u,1\nA,u,1\nA,w,2\nA,w,2\nB,u,3\nB,u,3\nB,w,4\nB,w,4\n",
            {"value": "v", "group": "g", "factorB": "b"},
            {"method": "two_way_anova", "unit": "observation"},
        ),
        (
            b"g,u,t,v\nA,1,0,1\nA,1,1,2\nA,2,0,3\nA,2,1,4\nA,3,0,5\nA,3,1,6\n",
            {"value": "v", "group": "g", "sample": "u", "experimentalUnit": "u", "x": "t"},
            {"method": "repeated_anova"},
        ),
        (
            b"x,v\n1,1\n1,2\n1,3\n1,4\n",
            {"value": "v", "x": "x"},
            {"method": "pearson", "unit": "observation"},
        ),
    ],
)
def test_designs_that_do_not_vary_are_refused(
    body: bytes, mapping: dict[str, str], test: dict[str, Any]
) -> None:
    plan = {"mapping": mapping, "analysisUnit": "observation"}
    prepared = prepare(
        parse_sources("tests", [("flat.csv", body)]), PreparationPlan.model_validate(plan)
    )
    with pytest.raises(PreparationError) as refused:
        chart(prepared, test=test)
    assert refused.value.code == "stats-zero-variance"


def flat_plan(body: bytes, mapping: dict[str, str]) -> dict[str, Any]:
    plan = {"mapping": mapping, "analysisUnit": "observation"}
    return prepare(
        parse_sources("tests", [("data.csv", body)]), PreparationPlan.model_validate(plan)
    )


@pytest.mark.parametrize(
    ("method", "kind", "choose", "n", "units"),
    [
        ("welch_t", "grouped_strip", [], 12, 6),
        ("one_sample_t", "grouped_strip", ["A"], 6, 3),
        ("pearson", "xy", ["A"], 6, 3),
        ("two_way_anova", "grouped_strip", [], 12, 6),
    ],
)
def test_counted_values_warn_when_they_share_units(
    method: str, kind: str, choose: list[str], n: int, units: int
) -> None:
    rows = ["g,s,u,b,x,v"]
    for g, shift in (("A", 0), ("B", 4)):
        for level, b in enumerate(("low", "high")):
            for u in range(3):
                rows.append(f"{g},{g}-{b}-{u},{u},{b},{u + level},{u**2 + level + shift}")
    mapping = {"group": "g", "sample": "s", "experimentalUnit": "u", "factorB": "b", "x": "x"}
    options = {"method": method, "groups": choose}
    # For two-factor ANOVA, the same unit contributes once in each factor B cell.
    unit = "experimental_unit" if method == "two_way_anova" else "sample"
    prepared = flat_plan("\n".join(rows).encode(), {"value": "v", **mapping})
    result = chart(prepared, kind=kind, test={**options, "unit": unit})
    assert result["analysis"]["repeats"] == {"observations": n, "units": units}


def test_group_tests_do_not_warn_for_reused_labels_or_unknown_units() -> None:
    body = b"g,s,u,v\nA,a1,1,1\nA,a2,2,2\nA,a3,3,3\nB,b1,1,2\nB,b2,2,4\nB,b3,3,5\n"
    mapping = {"group": "g", "sample": "s", "value": "v"}
    test = {"method": "welch_t", "unit": "observation"}
    for unit in ({"experimentalUnit": "u"}, {}):
        prepared = flat_plan(body, {**mapping, **unit})
        assert chart(prepared, test=test)["analysis"]["repeats"] is None


@pytest.mark.parametrize("method", ["welch_t", "one_way_anova", "two_way_anova", "one_sample_t"])
def test_xy_group_tests_require_a_single_x(method: str) -> None:
    rows = ["g,b,x,v"]
    for g, shift in (("A", 0), ("B", 3)):
        for x in (1, 2):
            for b, offset in (("low", 0), ("high", 1)):
                for y in (1, 2, 4):
                    rows.append(f"{g},{b},{x},{y + shift + offset + x}")
    mapping = {"group": "g", "x": "x", "value": "v", "factorB": "b"}
    body = "\n".join(rows).encode()
    test: dict[str, Any] = {"method": method, "unit": "observation"}
    if method == "one_sample_t":
        test["groups"] = ["A"]
    with pytest.raises(PreparationError) as error:
        chart(flat_plan(body, mapping), kind="xy", test=test)
    assert error.value.code == "stats-xy-pooling"
    at_one_x = [row for row in rows[1:] if row.split(",")[2] == "1"]
    result = chart(
        flat_plan("\n".join([rows[0], *at_one_x]).encode(), mapping), kind="xy", test=test
    )
    assert result["analysis"]["method"] == method
    assert build_research_plan(result)["panels"][0]["axes"]["x"]["domain"][0] < 1


def test_saved_xy_results_reopen_and_export_after_pooling_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        revision = applied(
            client,
            identifier,
            b"g,x,v\nA,1,1\nA,1,2\nA,2,4\nB,1,2\nB,2,4\nB,2,5\n",
            {"mapping": {"group": "g", "x": "x", "value": "v"}},
        )
        url = f"/api/v1/projects/{identifier}/research/charts"
        body = {
            "revisionId": revision,
            "spec": {"kind": "xy", "test": {"method": "welch_t", "unit": "observation"}},
        }
        # Save a chart under the previous policy, then restore the current creation gate.
        with monkeypatch.context() as previous:
            previous.setattr(research_tests, "X_POOLING_FAMILIES", set(), raising=False)
            saved = client.post(url, json=body)
        assert saved.status_code == 200, saved.text
        stored = saved.json()
        frozen = f"{url}/{stored['id']}"
        plan = client.get(f"{frozen}/plan")
        svg = client.get(f"{frozen}/artifact/svg")
        assert plan.status_code == svg.status_code == 200

        refused = client.post(url, json=body)
        assert refused.status_code == 422, refused.text
        assert refused.json()["code"] == "stats-xy-pooling"
        assert "Use AUC, filter to one X value" in refused.json()["message"]
        assert client.get(frozen).json()["analysis"] == stored["analysis"]
        # The screen is told each p in words as well; the file holds the numbers alone.
        kept = client.get(f"{frozen}/artifact/json").json()["result"]["analysis"]
        assert told_analysis(kept) == stored["analysis"]
        assert client.get(f"{frozen}/plan").content == plan.content
        assert client.get(f"{frozen}/artifact/svg").content == svg.content


REPEATED_MAPPING = {"value": "v", "group": "g", "sample": "u", "experimentalUnit": "u", "x": "t"}


@pytest.mark.parametrize(
    ("body", "mapping", "test", "value"),
    [
        pytest.param(
            b"g,b,v\nA,u,1\nA,u,{value}\nA,w,2\nA,w,2\nB,u,3\nB,u,3\nB,w,4\nB,w,4\n",
            {"value": "v", "group": "g", "factorB": "b"},
            {"method": "two_way_anova", "unit": "observation"},
            1.0,
            id="two-way",
        ),
        pytest.param(
            b"g,u,t,v\nA,1,0,1\nA,1,1,2\nA,2,0,3\nA,2,1,4\nA,3,0,5\nA,3,1,{value}\n",
            REPEATED_MAPPING,
            {"method": "repeated_anova"},
            6.0,
            id="repeated-within",
        ),
        pytest.param(
            b"g,u,t,v\nA,1,0,0\nA,1,1,4\nA,2,0,0\nA,2,1,{value}\n"
            b"B,3,0,4\nB,3,1,6\nB,4,0,5\nB,4,1,5\n",
            REPEATED_MAPPING,
            {"method": "repeated_anova"},
            4.0,
            id="repeated-between",
        ),
        pytest.param(
            b"g,u,t,v\nA,1,0,1\nA,1,1,2\nA,2,0,{value}\nA,2,1,4\n"
            b"B,3,0,3\nB,3,1,5\nB,4,0,3\nB,4,1,6\n",
            REPEATED_MAPPING,
            {"method": "repeated_anova", "comparisons": "per_time"},
            1.0,
            id="repeated-per-time",
        ),
        pytest.param(
            b"x,v\n1,1\n1,2\n1,3\n{value},4\n",
            {"value": "v", "x": "x"},
            {"method": "pearson", "unit": "observation"},
            1.0,
            id="pearson",
        ),
    ],
)
@pytest.mark.parametrize("rounding_only", [True, False], ids=["one-ulp", "real-variation"])
def test_rounding_residue_is_distinct_from_real_variation(
    body: bytes, mapping: dict[str, str], test: dict[str, Any], value: float, rounding_only: bool
) -> None:
    reading = math.nextafter(value, math.inf) if rounding_only else value + 1e-6
    prepared = flat_plan(body.replace(b"{value}", str(reading).encode()), mapping)
    if rounding_only:
        with pytest.raises(PreparationError) as refused:
            chart(prepared, test=test)
        named = test.get("comparisons") == "per_time"  # only the groups at one level agree
        assert refused.value.code == (
            "stats-comparison-variance" if named else "stats-zero-variance"
        )
    else:
        result = chart(prepared, test=test)["analysis"]["result"]
        for row in result.get("effects", [result]):
            assert math.isfinite(row["statistic"]["value"])
            assert math.isfinite(row["p"])


def test_degenerate_designs_get_their_own_refusal() -> None:
    single = flat_plan(
        b"g,b,v\nA,u,1\nA,w,2\nB,u,3\nB,w,5\n", {"value": "v", "group": "g", "factorB": "b"}
    )
    with pytest.raises(PreparationError) as refused:
        chart(single, test={"method": "two_way_anova", "unit": "observation"})
    assert refused.value.code == "stats-no-replicates"
    line = flat_plan(b"x,v\n1,2\n2,4\n3,6\n4,8\n", {"value": "v", "x": "x"})
    with pytest.raises(PreparationError) as refused:
        chart(line, test={"method": "pearson", "unit": "observation"})
    assert refused.value.code == "stats-perfect-correlation"
    one = flat_plan(b"g,v\nA,1\nA,2\nA,4\n", {"value": "v", "group": "g"})
    with pytest.raises(PreparationError) as refused:
        chart(one, test={"method": "one_way_anova", "unit": "observation"})
    assert refused.value.code == "stats-needs-groups"
    with pytest.raises((PreparationError, ValidationError)) as invalid:
        ScientificChartSpec.model_validate(
            {"test": {"method": "one_way_anova", "alternative": "less"}}
        )
    assert "stats-two-sided-only" in str(invalid.value) or "two-sided" in str(invalid.value)


def test_pairs_sharing_units_record_how_many_units() -> None:
    rows = ["sample,unit,pair,time,v"]
    for s in range(6):
        rows += [f"s{s},U{s // 2},p{s},before,{s}", f"s{s},U{s // 2},p{s},after,{s * 1.5 + 1}"]
    mapping = {
        "value": "v",
        "sample": "sample",
        "experimentalUnit": "unit",
        "pair": "pair",
        "time": "time",
    }
    prepared = prepare(
        parse_sources("tests", [("pairs.csv", "\n".join(rows).encode())]),
        PreparationPlan.model_validate({"mapping": mapping, "analysisUnit": "sample"}),
    )
    analysis = chart(
        prepared, kind="paired", pair_times=["before", "after"], test={"method": "paired_t"}
    )["analysis"]
    assert analysis["groups"] == [{"group": None, "n": 6}]
    assert analysis["repeats"] == {"observations": 6, "units": 3}


def test_repeated_measures_store_the_units_followed() -> None:
    prepared = reference("R12_time_course", {**R12, "x": "time_min"})
    analysis = chart(prepared, test={"method": "repeated_anova"})["analysis"]
    assert analysis["result"]["units"] == 24
    assert analysis["repeats"] is None
