from __future__ import annotations

import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from labviz_api.engine.layers import violin
from labviz_api.engine.precision import canonical
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures/v23"


def prepared_csv(body: str, **mapping: str) -> dict[str, Any]:
    return prepare(
        parse_sources("chart-test", [("test.csv", body.encode())]),
        PreparationPlan.model_validate({"mapping": {"value": "v", **mapping}}),
    )


def paired_data() -> dict[str, Any]:
    return prepared_csv(
        "s,p,t,v,g,u\na,p1,before,1,A,mV\na,p1,after,3,A,mV\n"
        "b,p2,before,4,B,mV\nb,p2,after,6,B,mV\n",
        sample="s",
        experimentalUnit="s",
        pair="p",
        time="t",
        group="g",
        unit="u",
    )


def test_schema_matches_checked_in_contract() -> None:
    expected = ScientificChartSpec.model_json_schema(by_alias=True)
    assert (
        json.loads((FIXTURES.parents[1] / "scientific-chart-v1.schema.json").read_text())
        == expected
    )


def test_fixture_group_unit_means_and_density_retain_all_observations() -> None:
    raw = parse_sources(
        "answer-key",
        [(name, (FIXTURES / name).read_bytes()) for name in ("batch-1.csv", "batch-2.csv")],
    )
    plan = PreparationPlan.model_validate(
        {
            "mapping": {
                "value": "value",
                "sample": "sampleId",
                "experimentalUnit": "sampleId",
                "technicalRepeat": "technicalRepeat",
                "unit": "unit",
            },
            "steps": [{"kind": "filter", "field": "timePoint", "values": ["baseline"]}],
        }
    )
    prepared = prepare(raw, plan)
    inventory = json.loads((FIXTURES / "research.valid.json").read_text())
    declared_groups = {item["id"]: item["group"] for item in inventory["samples"]}
    for observation in prepared["observations"]:
        observation["group"] = declared_groups[observation["sampleLabel"]]
    original = copy.deepcopy(prepared)
    result = compute_chart(prepared, ScientificChartSpec(summary="mean"))
    assert sorted(g["summary"] for g in result["groups"]) == [3.5, 13.5, 23.5]
    assert all(g["summaryN"] == g["independentUnits"] == 6 for g in result["groups"])
    assert len(result["points"]) == 54
    assert prepared == original


def test_gaussian_density_has_independent_analytic_answer_and_recorded_support() -> None:
    prepared = prepared_csv("v\n0\n1\n2\n")
    result = compute_chart(prepared, ScientificChartSpec(kind="violin", bandwidth=1.0))
    d = result["densities"][0]
    assert d["support"] == [-3, 5]
    assert d["grid"][64] == 1
    assert d["density"][64] == pytest.approx(
        (1 + 2 * math.exp(-0.5)) / (3 * math.sqrt(2 * math.pi))
    )
    integral = sum(
        (a + b) / 2 * (y - x)
        for a, b, x, y in zip(
            d["density"][:-1], d["density"][1:], d["grid"][:-1], d["grid"][1:], strict=True
        )
    )
    assert 0.998 < integral < 1
    assert max(d["halfWidths"]) == pytest.approx(0.4)
    assert d["observationIds"] == [p["observation"]["id"] for p in result["points"]]
    prepared["observations"].reverse()
    assert compute_chart(prepared, ScientificChartSpec(kind="violin", bandwidth=1.0)) == result


def test_scott_and_common_density_scale() -> None:
    prepared = prepared_csv("v,g\n0,A\n1,A\n2,A\n0,B\n10,B\n20,B\n", group="g")
    result = compute_chart(
        prepared, ScientificChartSpec(kind="violin", density_scale="common_density")
    )
    a, b = result["densities"]
    assert a["bandwidth"] == pytest.approx(3**-0.2)
    assert b["bandwidth"] == pytest.approx(10 * 3**-0.2)
    assert max(a["halfWidths"]) == pytest.approx(0.4)
    assert max(b["halfWidths"]) == pytest.approx(0.04)


def test_the_last_bits_of_exp_and_pow_do_not_reach_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [math.sin(i) * 7 + i / 3 for i in range(40)]
    prepared = prepared_csv("v\n" + "\n".join(map(str, values)) + "\n")
    spec = ScientificChartSpec(kind="violin")
    result = compute_chart(prepared, spec)
    exact = np.exp
    noise = np.random.default_rng(1)

    def other_processor(x: Any) -> Any:
        y = exact(x)
        return np.nextafter(y, np.where(noise.random(y.shape) < 0.5, np.inf, 0))

    monkeypatch.setattr(np, "exp", other_processor)
    monkeypatch.setattr(
        violin, "stdev", lambda data: math.nextafter(statistics.stdev(data), math.inf)
    )
    again = compute_chart(prepared, spec)
    assert again["resultSha256"] == result["resultSha256"]
    assert build_research_plan(again)["planHash"] == build_research_plan(result)["planHash"]


def test_only_computed_numbers_are_rounded() -> None:
    prepared = prepared_csv("v\n0.123456789012345\n1\n2\n")
    result = compute_chart(
        prepared, ScientificChartSpec(kind="violin", bandwidth=0.987654321098765)
    )
    (density,) = result["densities"]
    assert density["bandwidth"] == 0.987654321098765
    assert 0.123456789012345 in [point["y"] for point in result["points"]]
    assert all(value == canonical(value) for value in density["density"])
    assert canonical(1.23456789012345e-7) == 1.23456789e-7


def test_pairs_use_sample_identity_and_explicit_time_order() -> None:
    prepared = paired_data()
    result = compute_chart(
        prepared, ScientificChartSpec(kind="paired", pair_times=["before", "after"])
    )
    assert [p["delta"] for p in result["pairs"]] == [2, 2]
    assert len({p["sampleId"] for p in result["pairs"]}) == 2
    prepared["observations"].reverse()
    assert (
        compute_chart(prepared, ScientificChartSpec(kind="paired", pair_times=["before", "after"]))
        == result
    )
    reversed_result = compute_chart(
        prepared, ScientificChartSpec(kind="paired", pair_times=["after", "before"])
    )
    assert [p["delta"] for p in reversed_result["pairs"]] == [-2, -2]


def test_pairs_without_a_group_column_name_no_group() -> None:
    prepared = paired_data()
    for row in (*prepared["observations"], *prepared["samples"]):
        row["group"] = None
    result = compute_chart(
        prepared, ScientificChartSpec(kind="paired", pair_times=["before", "after"])
    )
    plan = build_research_plan(result)
    assert plan["panels"][0]["legend"] == []
    assert "Undeclared" not in json.dumps([plan["panels"][0]["axes"], plan["disclosures"]])


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "key", "sample", "time", "unit", "group"]
)
def test_pair_failures_do_not_invent_partners(fault: str) -> None:
    prepared = paired_data()
    first = prepared["observations"][0]
    if fault == "missing":
        first["exclusionReason"] = "reviewed"
    elif fault == "duplicate":
        first["time"] = "after"
    elif fault == "key":
        first["pairKey"] = "p2"
    elif fault == "sample":
        first["sampleId"] = None
    elif fault == "time":
        first["time"] = "unknown"
    elif fault == "unit":
        first["unit"] = "V"
    else:
        first["group"] = "wrong"
    with pytest.raises(PreparationError):
        compute_chart(prepared, ScientificChartSpec(kind="paired", pair_times=["before", "after"]))


@pytest.mark.parametrize(
    "values,code", [("1\n2", "chart-density-small"), ("1\n1\n1", "chart-density-degenerate")]
)
def test_invalid_density_is_actionable(values: str, code: str) -> None:
    with pytest.raises(PreparationError) as error:
        compute_chart(prepared_csv("v\n" + values + "\n"), ScientificChartSpec(kind="violin"))
    assert error.value.code == code


def test_nonobserved_and_unknown_or_ambiguous_summary_units_are_rejected() -> None:
    data = prepared_csv("v\n1\n2\n3\n")
    with pytest.raises(PreparationError, match="identities"):
        compute_chart(data, ScientificChartSpec(summary="mean"))
    data["observations"][0]["state"] = "below_detection"
    with pytest.raises(PreparationError, match="non-observed"):
        compute_chart(data, ScientificChartSpec(kind="violin"))
    data = paired_data()
    with pytest.raises(PreparationError, match="technical repeats"):
        compute_chart(data, ScientificChartSpec(summary="median"))


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "paired"},
        {"kind": "paired", "pairTimes": ["x", "x"]},
        {"bandwidth": 1.0},
        {"kind": "violin", "bandwidth": 0.0},
        {"kind": "violin", "bandwidth": float("nan")},
        {"formula": "execute"},
    ],
)
def test_invalid_spec(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScientificChartSpec.model_validate(body)


def test_unresolvable_density_bandwidth_and_overflow_are_actionable() -> None:
    with pytest.raises(PreparationError, match="bandwidth"):
        compute_chart(
            prepared_csv("v\n0\n1\n2\n"), ScientificChartSpec(kind="violin", bandwidth=1e-20)
        )
    data = paired_data()
    data["observations"][0]["value"] = -1e308
    data["observations"][1]["value"] = 1e308
    with pytest.raises(PreparationError, match="Rescale"):
        compute_chart(data, ScientificChartSpec(kind="paired", pair_times=["before", "after"]))


def test_category_style_survives_subset_chart_and_keeps_explicit_override() -> None:
    both = compute_chart(prepared_csv("v,g\n1,A\n2,B\n3,B\n", group="g"), ScientificChartSpec())
    subset = compute_chart(prepared_csv("v,g\n2,B\n3,B\n", group="g"), ScientificChartSpec())
    assert (
        next(style for style in both["spec"]["categoryStyles"] if style["group"] == "B")
        == subset["spec"]["categoryStyles"][0]
    )
    explicit = compute_chart(
        prepared_csv("v,g\n2,B\n3,B\n", group="g"),
        ScientificChartSpec.model_validate(
            {"categoryStyles": [{"group": "B", "color": "#abcdef", "marker": "D"}]}
        ),
    )
    assert explicit["spec"]["categoryStyles"] == [{"group": "B", "color": "#abcdef", "marker": "D"}]


def test_versioned_compiled_fingerprint_binds_complete_result_without_order_or_float_loss() -> None:
    import hashlib

    from pydantic_core import to_json

    from labviz_api.research_charts import result_fingerprint

    prepared = prepared_csv("v\n0\n1e-7\n1.2345678901234567\n")
    first = compute_chart(prepared, ScientificChartSpec())
    assert first["resultFingerprintVersion"] == "canonical-utf8-json-v2"
    without_hash = {key: value for key, value in first.items() if key != "resultSha256"}

    def canonical(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: canonical(value[key]) for key in sorted(value)}
        if isinstance(value, list):
            return [canonical(item) for item in value]
        return value

    encoded = to_json(canonical(without_hash), round_trip=True)
    assert json.loads(encoded) == without_hash
    assert hashlib.sha256(encoded).hexdigest() == first["resultSha256"]
    assert (
        compute_chart(json.loads(json.dumps(prepared, sort_keys=True)), ScientificChartSpec())
        == first
    )
    # Reordering dictionary keys and observations does not change the new hash.
    prepared["observations"] = [
        dict(reversed(list(item.items()))) for item in reversed(prepared["observations"])
    ]
    assert compute_chart(prepared, ScientificChartSpec()) == first
    for path in ["reportedText", "notes", "exclusionReason", "value", "limit"]:
        changed = copy.deepcopy(first)
        changed["points"][0]["observation"][path] = 123 if path in {"value", "limit"} else "changed"
        assert result_fingerprint(changed) != first["resultSha256"]
    for key in ["spec", "sources", "densities", "pairs", "groups"]:
        changed = copy.deepcopy(first)
        changed[key] = {"changed": True}
        assert result_fingerprint(changed) != first["resultSha256"]


def test_native_frozen_decode_keeps_full_values_and_fingerprint() -> None:
    import json

    from pydantic_core import from_json, to_json

    prepared = prepared_csv("v\n-0.0\n1.0000000000000002\n1e-308\n1e100\n")
    result = compute_chart(prepared, ScientificChartSpec())
    serialized = to_json(result, ensure_ascii=False, round_trip=True)
    native = from_json(serialized, cache_strings="keys", allow_inf_nan=False)
    assert native == json.loads(serialized)
    from labviz_api.research_charts import result_fingerprint

    assert result_fingerprint(native) == result["resultSha256"]


def test_missing_values_are_refused_once_and_left_out_by_one_rule() -> None:
    raw = parse_sources(
        "project",
        [("air.csv", b"ozone,month,temp\n41,5,67\nNA,5,72\n,5,74\n12,6,\n18,6,62\n20,6,66\n")],
    )
    plan = {"mapping": {"value": "ozone", "group": "month", "x": "temp"}}
    strip = ScientificChartSpec(kind="grouped_strip", summary="none")
    xy = ScientificChartSpec(kind="xy", summary="none")

    seen = prepare(raw, PreparationPlan.model_validate(plan))
    assert seen["summary"]["states"] == {"observed": 4, "missing": 2}
    assert [item["reportedText"] for item in seen["observations"]][1:3] == ["NA", ""]
    assert seen["summary"]["excluded"] == 0 and "missingReason" not in seen["plan"]
    at = {"file": "air.csv", "files": 1, "row": 3}
    # A value without its X is missing only where the chart places it by X.
    for spec, count, x in ((strip, 2, 0), (xy, 3, 1)):
        with pytest.raises(PreparationError) as refused:
            compute_chart(seen, spec)
        params = {"count": count, "x": x, "half": 0, "group": 0, **at}
        assert (refused.value.code, refused.value.params) == ("missing-values", params)

    # One rule leaves out as many as were counted; the reason given by hand stays.
    decision = {"observationId": seen["observations"][1]["id"], "reason": "Broken tube"}
    kept = prepare(
        raw,
        PreparationPlan.model_validate(
            plan | {"missingReason": "No value", "exclusions": [decision]}
        ),
    )
    reasons = [item["exclusionReason"] for item in kept["observations"]]
    assert reasons == [None, "Broken tube", "No value", None, None, None]
    assert kept["summary"]["excluded"] == 2 and kept["summary"]["withheldReasons"] == []
    for spec, excluded in ((strip, 2), (xy, 3)):
        result = compute_chart(kept, spec)
        assert len(result["points"]) == 6 - excluded and len(result["excluded"]) == excluded
        assert {item["exclusionReason"] for item in result["excluded"]} == {
            "Broken tube",
            "No value",
        }
    assert [item["exclusionReason"] for item in kept["observations"]] == reasons


def test_missing_values_are_told_before_the_control_and_by_file() -> None:
    files = [("a.csv", b"v,group,batch\n1,A,1\n2,B,1\n"), ("b.csv", b"v,group,batch\nNA,C,1\n")]
    data = prepare(
        parse_sources("project", files),
        PreparationPlan.model_validate({"mapping": {"value": "v", "group": "group"}}),
    )
    normal = {"control": "C", "scale": "fold"}
    with pytest.raises(PreparationError) as refused:
        spec = {"kind": "grouped_strip", "normalise": normal}
        compute_chart(data, ScientificChartSpec.model_validate(spec))
    params = {"count": 1, "x": 0, "half": 0, "group": 0, "file": "b.csv", "files": 2, "row": 2}
    assert (refused.value.code, refused.value.params) == ("missing-values", params)


@pytest.mark.parametrize("kind", ["grouped_strip", "xy"])
def test_the_rule_never_leaves_out_a_declared_state(kind: str) -> None:
    body = b"v,state,x\n1,observed,1\n2,observed,2\n,failed,\n,saturated,3\n"
    mapping = {"value": "v", "state": "state", "x": "x"}
    plan = PreparationPlan.model_validate({"mapping": mapping, "missingReason": "No value"})
    data = prepare(parse_sources("project", [("s.csv", body)]), plan)
    assert data["summary"]["excluded"] == 0
    with pytest.raises(PreparationError) as refused:
        compute_chart(data, ScientificChartSpec(kind=kind, summary="none"))
    assert refused.value.code == "strip-non-observed"


def test_values_without_a_group_are_no_group_of_a_test() -> None:
    # `Prestige` in small: jobs without their class are no fourth class of jobs.
    body = b"class,v\nbc,1\nbc,2\nbc,4\nwc,5\nwc,6\nwc,8\nprof,9\nprof,12\nprof,13\n,40\n,41\n"
    raw = parse_sources("project", [("jobs.csv", body)])
    plan = {"mapping": {"value": "v", "group": "class"}}
    drawn = {"kind": "grouped_strip", "summary": "none", "groupOrder": "table"}
    anova = drawn | {"test": {"method": "one_way_anova", "unit": "observation"}}
    welch = drawn | {"test": {"method": "welch_t", "unit": "observation", "groups": ["bc", "wc"]}}

    seen = prepare(raw, PreparationPlan.model_validate(plan))
    # The figure tells the value as undeclared, and two groups named by the user are compared.
    for spec in (drawn, welch):
        shown = compute_chart(seen, ScientificChartSpec.model_validate(spec))
        assert None in [group["label"] for group in shown["groups"]]
    # A chart that goes on from this one compares no more than the declared groups either.
    assert shown["spec"]["comparisonOrder"] == ["bc", "wc", "prof"]
    with pytest.raises(PreparationError) as refused:
        compute_chart(seen, ScientificChartSpec.model_validate(anova))
    params = {"count": 2, "x": 0, "half": 0, "group": 2, "file": "jobs.csv", "files": 1, "row": 11}
    assert (refused.value.code, refused.value.params) == ("missing-values", params)

    left = prepare(raw, PreparationPlan.model_validate(plan | {"missingReason": "No value"}))
    result = compute_chart(left, ScientificChartSpec.model_validate(anova))
    assert [group["label"] for group in result["groups"]] == ["bc", "wc", "prof"]
    assert [item["value"] for item in result["excluded"]] == [40, 41]
    # R 4.6.2: summary(aov(v ~ class)) of the nine jobs with a class.
    tested = result["analysis"]["result"]
    assert tested["df"] == [2, 6]
    assert tested["statistic"]["value"] == pytest.approx(20.333333333333, rel=1e-10)
    assert tested["p"] == pytest.approx(0.0021253644314869, rel=1e-9)

    # A stored chart keeps its numbers: 2.6 had no order, and 2.8 named the group in it.
    before: dict[str, Any] = anova | {"groupOrder": None}
    for old in (before, anova | {"comparisonOrder": ["bc", "wc", "prof", None]}):
        kept = compute_chart(seen, ScientificChartSpec.model_validate(old))
        assert kept["analysis"]["result"]["df"] == [3, 7]


@pytest.mark.parametrize(
    "asked",
    [
        {"test": {"method": "welch_t", "unit": "observation"}},
        {"test": {"method": "mann_whitney", "unit": "observation"}},
        {"kind": "xy", "fit": {"model": "four_parameter_logistic", "compareEc50": True}},
    ],
)
def test_one_group_is_not_compared_with_the_values_without_one(asked: dict[str, Any]) -> None:
    rows = "".join(f"{group},{x},{x * 2 + 1}\n" for group in ("A", "") for x in range(1, 7))
    data = prepared_csv("g,x,v\n" + rows, value="v", group="g", x="x")
    spec = {"kind": "grouped_strip", "summary": "none", "groupOrder": "table"} | asked
    with pytest.raises(PreparationError) as refused:
        compute_chart(data, ScientificChartSpec.model_validate(spec))
    assert (refused.value.code, refused.value.params["group"]) == ("missing-values", 6)


def test_only_an_x_is_missing() -> None:
    data = prepared_csv("v,dose\n1,1\n2,\n3,3\n", value="v", x="dose")
    with pytest.raises(PreparationError) as refused:
        compute_chart(data, ScientificChartSpec(kind="xy", summary="none"))
    assert (refused.value.code, refused.value.params) == (
        "missing-values",
        {"count": 1, "x": 1, "half": 0, "group": 0, "file": "test.csv", "files": 1, "row": 3},
    )


def test_a_declared_state_still_needs_its_own_decision() -> None:
    raw = parse_sources("project", [("s.csv", b"v,state\nNA,below_detection\n2,observed\n")])
    plan = {"mapping": {"value": "v", "state": "state", "limit": None}, "missingReason": "No value"}
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(plan))
    assert refused.value.code == "limit-required"
