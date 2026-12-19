"""Research summaries, side-by-side cells and the plans shared by both renderers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_render_plan import RESEARCH_KINDS, research_example
from test_research_charts import paired_data, prepared_csv
from test_research_tests import R09, reference

from labviz_api.engine.stats import SUMMARIES
from labviz_api.figure_spec import FigureBoardSpec
from labviz_api.plan_axes import apply_axis_controls, mark_values
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, result_fingerprint
from labviz_api.research_figure_render import check_layers, render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_outputs import method_detail
from labviz_api.research_panel_headers import scientific_header


@pytest.mark.parametrize(
    ("stat", "center", "ends"),
    [
        ("mean_sd", 4, (2, 6)),
        ("mean_sem", 4, (2.8452994616, 5.1547005384)),
        ("mean_ci95", 4, (-0.9682754234, 8.9682754234)),
        ("median_iqr", 4, (3, 5)),
    ],
)
@pytest.mark.parametrize("unit", ["sample", "experimental_unit"])
def test_intervals_summarise_repeat_means(
    stat: str, center: float, ends: tuple[float, float], unit: str
) -> None:
    # Six observations collapse to three unit means: 2, 4, 6. SD=2, t(2, .975)=4.30265.
    data = prepared_csv(
        "s,r,v\na,1,1\na,2,3\nb,1,3\nb,2,5\nc,1,5\nc,2,7\n",
        sample="s",
        experimentalUnit="s",
        technicalRepeat="r",
    )
    result = compute_chart(
        data, ScientificChartSpec.model_validate({"summary": stat, "summaryUnit": unit})
    )
    group = result["groups"][0]
    assert (group["summary"], group["observations"], group["summaryN"]) == (center, 6, 3)
    assert group["interval"] == pytest.approx(ends)
    panel = build_research_plan(result)["panels"][0]
    lo, hi = panel["axes"]["y"]["domain"]
    assert lo <= min(ends) and hi >= max(ends)
    assert panel["marks"][-1]["n"] == 3 and panel["marks"][-1]["summaryUnit"] == unit
    for locale in ("zh", "en"):
        result["spec"]["locale"] = locale
        label = getattr(SUMMARIES[stat].label, locale)
        assert label in method_detail(result["spec"], locale)
        assert label in build_research_plan(result)["disclosures"][-1]


@pytest.mark.parametrize("stat", ["mean_sd", "mean_sem", "mean_ci95", "median_iqr"])
def test_one_unit_even_with_two_readings_refuses_interval(stat: str) -> None:
    data = prepared_csv(
        "s,r,v\na,1,1\na,2,3\n", sample="s", experimentalUnit="s", technicalRepeat="r"
    )
    with pytest.raises(PreparationError) as error:
        compute_chart(data, ScientificChartSpec(summary=stat))
    assert error.value.code == "chart-interval-small"


@pytest.mark.parametrize("kind", RESEARCH_KINDS)
def test_geometry_exports_and_figure_sources(kind: str) -> None:
    result = research_example(kind)
    plan = build_research_plan(result)
    RenderPlan.model_validate_json(json.dumps(plan))
    fixture = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25-research-plans.json"
    assert json.loads(json.dumps(plan)) == json.loads(fixture.read_text(encoding="utf8"))[kind]
    panel = plan["panels"][0]
    low, high = panel["axes"]["y"]["domain"]
    for mark in panel["marks"]:
        assert all(low <= v <= high for v in mark_values(mark, "y"))
    source = scientific_source(result, "r")
    assert scientific_header(result, "r")["xSignature"] == source["xSignature"]
    artifacts, scene = render_board([source], FigureBoardSpec(panel_chart_ids=["one"]))
    assert artifacts["png"].startswith(b"\x89PNG") and artifacts["pdf"].startswith(b"%PDF")
    assert b"<svg" in artifacts["svg"] and scene["marks"]

    composed = json.loads(artifacts["plan:A"])
    assert composed["panels"][0]["legend"] == panel["legend"]
    assert composed["panels"][0]["marks"] == panel["marks"]
    points = [mark for mark in panel["marks"] if mark["kind"] == "points"]
    assert sum(len(mark["x"]) for mark in points) == 7
    if kind in ("bar_points", "factor_bar"):
        bars = [m for m in panel["marks"] if m["kind"] == "rects"]
        summaries = [m for m in panel["marks"] if m["kind"] == "summary"]
        assert all(m["y0"] == [0.0] for m in bars) and low <= 0 <= high
        assert [m["y1"][0] for m in bars] == [m["y"] for m in summaries]
        assert any(m["y1"][0] < 0 for m in bars)
        with pytest.raises(PreparationError) as error:
            apply_axis_controls(plan, [{"y": {"scale": "log10"}}])
        assert error.value.code == "axis-log-bars"
    if kind == "box_points":
        box = panel["marks"][0]
        assert [box[k] for k in ("low", "q1", "median", "q3", "high")] == [-5, -4, -3, -2, -2]
        assert box["outliers"] == [] and points[0]["y"].count(9) == 1
    if kind in ("factor_strip", "factor_bar"):
        assert [entry["label"] for entry in panel["legend"]] == ["2", "10"]
        assert [mark["color"] for mark in points] == [entry["color"] for entry in panel["legend"]]
        assert [m["group"] for m in points] == ["2", "10"]
        cells = [cell for group in result["groups"] for cell in group["cells"]]
        assert [(c["position"], c["summaryN"]) for c in cells] == [(-0.2, 3), (0.2, 2), (1.2, 2)]
        assert all(abs(x + 0.2) < 0.2 for x in points[0]["x"])
        ids = {r["id"]: r for r in source["rows"]}
        for m in source["marks"]:
            if m["kind"] == "aggregate":
                assert len({(ids[i]["group"], ids[i]["factorB"]) for i in m["rowIds"]}) == 1
        with pytest.raises(PreparationError) as refused:
            check_layers([[source, scientific_source(research_example("box_points"), "r")]])
        assert refused.value.code == "figure-layer-axis"


@pytest.mark.parametrize("kind", ["bar_points", "factor_bar"])
def test_bars_refuse_no_summary(kind: str) -> None:
    with pytest.raises(PreparationError) as refused:
        compute_chart(prepared_csv("v\n1\n2\n"), ScientificChartSpec(kind=kind))
    assert refused.value.code == "chart-bar-summary"


@pytest.mark.parametrize("kind", ["factor_strip", "factor_bar"])
def test_grouped_charts_require_factor_and_support_existing_tests(kind: str) -> None:
    with pytest.raises(PreparationError) as refused:
        compute_chart(
            prepared_csv("v\n1\n2\n"),
            ScientificChartSpec(kind=kind, summary="mean", summary_unit="observation"),
        )
    assert refused.value.code == "chart-missing-factor"
    data = reference("R09_two_factor", R09)
    for method in ("two_way_anova", "welch_t"):
        spec = {"summary": "mean", "test": {"method": method}}
        expected = compute_chart(data, ScientificChartSpec.model_validate(spec))
        actual = compute_chart(data, ScientificChartSpec.model_validate({**spec, "kind": kind}))
        assert actual["analysis"] == expected["analysis"]


@pytest.mark.parametrize("labels", [[], ["Undeclared", "B"], ["A", "B"]])
def test_paired_legend(labels: list[str]) -> None:
    data = paired_data()
    for row in data["observations"]:
        if not labels or (labels[0] == "Undeclared" and row["group"] == "A"):
            row["group"] = None
    result = compute_chart(data, ScientificChartSpec(kind="paired", pair_times=["before", "after"]))
    legend = build_research_plan(result)["panels"][0]["legend"]
    assert [entry["label"] for entry in legend] == labels


# Captured from the original registries before intervals and factor cells were added.
@pytest.mark.parametrize(
    ("kind", "stat", "result_hash", "plan_hash"),
    [
        (
            "grouped_strip",
            "none",
            "1e4c1dcfe175822cbe30886e48bd1760f3d140926ec38f14b672023d726c27ee",
            "be6f548d3c6ad052dead021c5a47ab7d14a5583cf998640a9183a278db94e1f2",
        ),
        (
            "grouped_strip",
            "mean",
            "68e47d95b28d4dea1937b60409a4951dd544130a546724c727a61fcee326ca4a",
            "7c15cc163936bb548dc3e4e03fd71399046f02280132289b50a652cf971897a0",
        ),
        (
            "grouped_strip",
            "median",
            "702e50fd8d4100ccbc06fd5181d070283714296f471ed20d4a172beff1fd1913",
            "b8a8636a9b1ea72e7f44929ed4cacf579e6c42091180303a06793c934251232a",
        ),
        (
            "violin",
            "none",
            "9412229464648f4edb53f522bcb6119b5b57359b7ece3a48ab287a16881c149a",
            "0b6cba935ae83d4a7a8ca77b7e55ed78f950bf4a196e20f57bad5ec3a1f3151c",
        ),
        (
            "violin",
            "mean",
            "f0de3c10cc60d6b7ef6f522abb1b656cd0db43812764deadf1be83aca4daa825",
            "77a052fadafa71de30982e9fe644f32d2e97b3c2c921d16c7da92c60cac53f36",
        ),
        (
            "violin",
            "median",
            "a387962f7dae63358a90bc3476cc279d89480ab7ea79cbd092a47c5c3fb73e78",
            "8d0a1d86d816947aa162b50ec58460eaeba76c857dcca4eb2d7b4f4740758f4d",
        ),
    ],
)
def test_existing_summary_fingerprints(
    kind: str, stat: str, result_hash: str, plan_hash: str
) -> None:
    result = compute_chart(
        prepared_csv("v\n1\n2\n4\n"),
        ScientificChartSpec(kind=kind, summary=stat, summary_unit="observation"),
    )
    # V2.6 adds the column name when no unit was given. Nothing else may differ from the capture.
    assert result.pop("valueField") == "v"
    result["resultSha256"] = result_fingerprint(result)
    assert result["resultSha256"] == result_hash
    assert build_research_plan(result)["planHash"] == plan_hash


def test_asymmetric_iqr_keeps_the_true_median_and_quartiles() -> None:
    result = compute_chart(
        prepared_csv("v\n0\n1\n2\n10\n"),
        ScientificChartSpec(summary="median_iqr", summary_unit="observation"),
    )
    interval, center = build_research_plan(result)["panels"][0]["marks"][-2:]
    assert interval["kind"] == "polyline" and interval["y"] == [0.75, 4.0]
    assert center["kind"] == "summary" and center["y"] == 1.5


@pytest.mark.parametrize("kind", ["bar_points", "factor_bar"])
@pytest.mark.parametrize("a,b", [(5, 6), (-5, -6), (-5, 6)])
def test_bar_domain(kind: str, a: int, b: int) -> None:
    result = compute_chart(
        prepared_csv(f"b,v\n2,{a}\n2,{b}\n", factorB="b"),
        ScientificChartSpec(kind=kind, summary="median", summary_unit="observation"),
    )
    panel = build_research_plan(result)["panels"][0]
    low, high = panel["axes"]["y"]["domain"]
    assert low <= min(a, b) and high >= max(a, b)
    assert (low == 0) == (min(a, b) > 0)
    assert (high == 0) == (max(a, b) < 0)
    assert all(low <= tick["value"] <= high for tick in panel["axes"]["y"]["ticks"])
    assert panel["marks"][0]["y1"] == [(a + b) / 2]


@pytest.mark.parametrize("kind", ["factor_strip", "factor_bar"])
@pytest.mark.parametrize("gray", [False, True])
def test_factor_palette(kind: str, gray: bool) -> None:
    levels = list("ABCDEF")
    data = prepared_csv("b,v\n" + "".join(f"{label},2\n" for label in levels), factorB="b")
    result = compute_chart(
        data, ScientificChartSpec(kind=kind, summary="mean", summary_unit="observation")
    )
    panel = build_research_plan(result, use_grayscale=gray)["panels"][0]
    legend = panel["legend"]
    assert [entry["label"] for entry in legend] == levels
    assert len({entry["color"] for entry in legend}) == len(levels)
    artifacts, _ = render_board(
        [scientific_source(result, "r")],
        FigureBoardSpec(panel_chart_ids=["one"], palette="grayscale" if gray else "blue_teal"),
    )
    assert json.loads(artifacts["plan:A"])["panels"][0]["legend"] == legend
