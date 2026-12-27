from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from scipy.special import expit
from scipy.stats import binomtest, t, ttest_ind
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv

from labviz_api import research_chart_render
from labviz_api.engine.fit import nonlinear
from labviz_api.engine.layers import xy
from labviz_api.engine.stats import fit_comparison
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan, check_stored_plan, plan_bytes
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, result_fingerprint
from labviz_api.research_outputs import chart_caption, statistical_annotation

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25"
ANSWER_KEY = Path(__file__).parent / "fixtures/answer_keys/fits.json"
PLAN_FIXTURE = FIXTURES.parent / "v25-nonlinear-plans.json"


def run(prepared: dict[str, Any], model: nonlinear.Model, **options: Any) -> dict[str, Any]:
    return compute_chart(
        prepared,
        ScientificChartSpec.model_validate(
            {
                "kind": "xy",
                "fit": {"model": model, **options},
            }
        ),
    )


def reference(case: str, *, compare: bool = False) -> dict[str, Any]:
    cases: dict[str, tuple[str, nonlinear.Model, str, str]] = {
        "R13": ("dose_response", "four_parameter_logistic", "concentration_uM", "viability_pct"),
        "R14": ("enzyme_kinetics", "michaelis_menten", "substrate_uM", "rate"),
        "R15": ("decay", "one_phase_decay", "time_h", "abundance"),
        "R15 reflected": ("decay", "one_phase_growth", "time_h", "abundance"),
    }
    name, model, x, y = cases[case]
    body = (FIXTURES / f"{case[:3]}_{name}.csv").read_text(encoding="utf-8")
    mapping = {"sample": "replicate", "x": x, "value": y}
    if case == "R13":
        mapping["group"] = "compound"
    if case == "R15 reflected":
        header, *rows = body.splitlines()
        body = "\n".join(
            [header, *(f"{row.rsplit(',', 1)[0]},-{row.rsplit(',', 1)[1]}" for row in rows)]
        )
    return run(prepared_csv(body, **mapping), model, compareEc50=compare)


def parameters(curve: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in curve["parameters"]}


def technical_fit_input() -> dict[str, Any]:
    doses = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
    rows = ["g,s,u,x,r,v"]
    for group in ("A", "B"):
        for dose in doses:
            for unit in range(3):
                sample = f"{group}-{dose}-{unit}"
                for repeat in range(1, 6):
                    rows.append(f"{group},{sample},{sample},{dose},{repeat},0")
    return prepared_csv(
        "\n".join(rows), group="g", sample="s", experimentalUnit="u", x="x", technicalRepeat="r"
    )


def test_declared_repeats_produce_the_same_fit_and_ec50_as_hand_averaged_values() -> None:
    prepared = technical_fit_input()
    averaged: list[dict[str, Any]] = []
    for items in np.array_split(prepared["observations"], 48):
        item = min(items, key=lambda reading: reading["id"])
        y = round(100 / (1 + item["xValue"] ** (1.6 if item["group"] == "A" else 1.3)))
        y += len(averaged) % 3
        for reading, offset in zip(items, (-2, -1, 0, 1, 2), strict=True):
            reading["value"] = y + offset
        averaged.append({**item, "value": y, "technicalRepeat": None})
    result = run(prepared, nonlinear.LOGISTIC, compareEc50=True)
    manual_input = {
        **prepared,
        "observations": averaged,
        "summary": {**prepared["summary"], "observations": len(averaged)},
    }
    manual = run(manual_input, nonlinear.LOGISTIC, compareEc50=True)
    analysis = result["analysis"]
    assert [row["n"] for row in analysis["groups"]] == [24, 24]
    assert result["fits"]["method"] == "nonlinear-least-squares-v2"
    assert analysis["methodVersion"] == "ec50-intervals-v1"
    assert analysis["result"] == manual["analysis"]["result"]
    assert analysis["repeats"] is None
    ids = []
    for curve, expected in zip(result["fits"]["curves"], manual["fits"]["curves"], strict=True):
        assert {k: v for k, v in curve.items() if k != "inputObservationIds"} == {
            k: v for k, v in expected.items() if k != "inputObservationIds"
        }
        assert curve["n"] == 24
        assert len(curve["inputObservationIds"]) == 120
        ids.extend(curve["inputObservationIds"])
    assert sorted(ids) == analysis["inputObservationIds"]

    # An undeclared reading remains an individual fit value even beside declared repeats.
    prepared["observations"][0]["technicalRepeat"] = None
    mixed = run(prepared, nonlinear.LOGISTIC, compareEc50=True)["analysis"]
    assert [row["n"] for row in mixed["groups"]] == [25, 24]


def unit_curves() -> dict[str, Any]:
    rows = ["g,s,u,x,r,v"]
    for group in ("A", "B"):
        for i in range(3):
            unit = f"{group}{i}"
            for dose in (0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
                sample = f"{unit}-{dose}"
                for repeat in (1, 2):
                    rows.append(f"{group},{sample},{unit},{dose},{repeat},0")
    return prepared_csv(
        "\n".join(rows), group="g", sample="s", experimentalUnit="u", x="x", technicalRepeat="r"
    )


def set_unit_responses(
    prepared: dict[str, Any], log_midpoints: dict[str, float], rng: np.random.Generator
) -> None:
    for item in prepared["observations"]:
        ec50 = math.exp(log_midpoints[item["experimentalUnit"]])
        item["value"] = float(5 + 90 / (1 + (item["xValue"] / ec50) ** 1.4) + rng.normal(0, 0.2))


def test_per_unit_ec50_null_with_between_unit_log_sd_of_point_two() -> None:
    rng = np.random.default_rng(9134)
    prepared = unit_curves()
    units = sorted({item["experimentalUnit"] for item in prepared["observations"]})
    groups: dict[str | None, list[dict[str, Any]]] = {
        group: [row for row in prepared["observations"] if row["group"] == group]
        for group in ("A", "B")
    }
    simulations = 250
    rejected = 0
    for _ in range(simulations):
        # Both groups draw independent unit midpoints from the same log-normal distribution.
        ln_ec50 = dict(zip(units, rng.normal(math.log(0.3), 0.2, size=6), strict=True))
        set_unit_responses(prepared, ln_ec50, rng)
        # Only the independent-unit fits contribute to the null statistic.
        comparison, fallback = fit_comparison.compare_ec50_by_unit(groups, 0.95)
        assert fallback is None and comparison is not None
        rejected += comparison["p"] < 0.05
    evidence = binomtest(rejected, simulations, 0.05, alternative="greater")
    print(f"Per-unit null simulation: {rejected}/{simulations} rejected, p = {evidence.pvalue:.3g}")
    assert evidence.pvalue >= 0.05


def test_per_unit_ec50_detects_shift_and_reports_geometric_mean_ratio() -> None:
    prepared = unit_curves()
    midpoints = {"A0": 0.09, "A1": 0.10, "A2": 0.11, "B0": 0.36, "B1": 0.4, "B2": 0.44}
    set_unit_responses(
        prepared,
        {unit: math.log(ec50) for unit, ec50 in midpoints.items()},
        np.random.default_rng(3),
    )
    chart = run(prepared, nonlinear.LOGISTIC, compareEc50=True)
    analysis = chart["analysis"]
    assert analysis["method"] == "ec50_per_unit_welch"
    assert analysis["methodVersion"] == "ec50-per-unit-welch-v1"
    assert analysis["analysisUnit"] == "experimental_unit"
    assert analysis["groups"] == [{"group": "A", "n": 3}, {"group": "B", "n": 3}]
    assert analysis["observationCount"] == 96
    assert analysis["repeats"] is None
    assert "ec50Fallback" not in analysis
    result = analysis["result"]
    unit_ec50s = {row["experimentalUnit"]: row["ec50"] for row in result["unitEc50s"]}
    assert unit_ec50s == pytest.approx(midpoints, rel=0.03)
    a, b = ([math.log10(unit_ec50s[f"{group}{i}"]) for i in range(3)] for group in ("A", "B"))
    expected = ttest_ind(a, b, equal_var=False)
    low, high = expected.confidence_interval()
    assert result["p"] == pytest.approx(expected.pvalue)
    assert result["p"] < 0.05
    assert result["estimate"] == {
        "name": "ec50_ratio",
        "value": pytest.approx(0.25, rel=0.03),
        "lower": pytest.approx(10**low),
        "upper": pytest.approx(10**high),
        "level": 0.95,
    }
    assert chart["fits"]["curves"] == run(prepared, nonlinear.LOGISTIC)["fits"]["curves"]
    notes = statistical_annotation(analysis, "test")
    assert "Geometric mean EC50 ratio" in notes["textEn"]
    assert "EC50 几何均值比" in notes["textZh"]


@pytest.mark.parametrize(
    ("reason", "english", "chinese"),
    [
        ("units-not-declared", "lack experimental unit IDs", "未声明实验单位"),
        ("too-few-units", "at least two experimental units", "至少需要两个实验单位"),
        ("incomplete-unit-curve", "A0 has fewer than five", "A0 的不同剂量少于五个"),
        ("unit-fit-failed", "4PL fit failed for unit A0", "A0 的 4PL 拟合失败"),
    ],
)
def test_curves_without_comparable_units_get_intervals_and_no_p(
    reason: str, english: str, chinese: str
) -> None:
    prepared = unit_curves()
    set_unit_responses(
        prepared,
        {f"{group}{i}": math.log(0.15 + 0.02 * i) for group in ("A", "B") for i in range(3)},
        np.random.default_rng(48),
    )
    observations = prepared["observations"]
    if reason == "units-not-declared":
        observations[0]["experimentalUnit"] = None
    elif reason == "too-few-units":
        for item in observations:
            if item["group"] == "A":
                item["experimentalUnit"] = "A0"
    elif reason == "incomplete-unit-curve":
        prepared["observations"] = [
            item
            for item in observations
            if item["experimentalUnit"] != "A0" or item["xValue"] <= 0.2
        ]
        prepared["summary"]["observations"] = len(prepared["observations"])
    else:
        for item in observations:
            if item["experimentalUnit"] == "A0":
                item["value"] = 45
    for locale, message in (("en", english), ("zh", chinese)):
        chart = compute_chart(
            prepared,
            ScientificChartSpec.model_validate(
                {
                    "kind": "xy",
                    "locale": locale,
                    "fit": {"model": nonlinear.LOGISTIC, "compareEc50": True},
                }
            ),
        )
        analysis = chart["analysis"]
        assert analysis["method"] == "ec50_intervals"
        fallback = {"reason": reason}
        if reason in {"incomplete-unit-curve", "unit-fit-failed"}:
            fallback.update(group="A", experimentalUnit="A0")
        assert analysis["ec50NotCompared"] == fallback
        numbers = analysis["result"]
        nothing = ("statistic", "df", "p", "exact", "estimate")
        assert [numbers.pop(key) for key in nothing] == [None] * 5
        curves = {curve["group"]: parameters(curve)["EC50"] for curve in chart["fits"]["curves"]}
        assert numbers == {
            "curveEc50s": [
                {
                    "group": group,
                    "ec50": curves[group]["estimate"],
                    "lower": curves[group]["lower"],
                    "upper": curves[group]["upper"],
                    "level": 0.95,
                }
                for group in ("A", "B")
            ]
        }
        # The reason, each EC50 with its interval, and what a comparison needs, wherever it is read.
        needed = "at least two units per group" if locale == "en" else "每组至少两个单位"
        interval = "95% CI [" if locale == "en" else "95% 置信区间 ["
        text_key = "textEn" if locale == "en" else "textZh"
        for text in (
            "\n".join(build_research_plan(chart)["disclosures"]),
            statistical_annotation(analysis, "test")[text_key],
        ):
            assert message in text and needed in text
            assert text.count(interval) == 2
            assert "p =" not in text and " F" not in text


@pytest.mark.parametrize("locale", ["en", "zh"])
def test_the_footer_with_the_intervals_stays_below_the_table(
    monkeypatch: pytest.MonkeyPatch, locale: str
) -> None:
    prepared = unit_curves()
    set_unit_responses(
        prepared,
        {f"{g}{i}": math.log(0.2) for g in "AB" for i in range(3)},
        np.random.default_rng(4),
    )
    prepared["observations"][0]["experimentalUnit"] = None
    chart = compute_chart(
        prepared,
        ScientificChartSpec.model_validate(
            {
                "kind": "xy",
                "locale": locale,
                "fit": {"model": nonlinear.LOGISTIC, "compareEc50": True},
            }
        ),
    )
    measured = []
    fit_margins = research_chart_render.fit_text_margins

    def measure(figure: Any, axes: list[Any]) -> None:
        fit_margins(figure, axes)
        renderer = figure.canvas.get_renderer()
        [footer], [_, table] = figure.texts, figure.axes
        measured.append(
            (
                footer.get_text().count("\n") + 1,
                footer.get_window_extent(renderer),
                table.get_window_extent(renderer),
            )
        )

    monkeypatch.setattr(research_chart_render, "fit_text_margins", measure)
    draw_plan(build_research_plan(chart), formats=("png",))
    [(lines, footer, table)] = measured
    assert lines == 8
    assert footer.y0 > 0
    assert footer.y1 <= table.y0


def test_reference_dose_response_without_declared_units() -> None:
    result = reference("R13", compare=True)
    first, second = result["fits"]["curves"]
    assert [first["group"], second["group"]] == ["Compound A", "Compound B"]
    assert [
        parameters(first)["EC50"]["estimate"],
        parameters(second)["EC50"]["estimate"],
    ] == pytest.approx([0.08, 0.6], rel=0.35)
    analysis = result["analysis"]
    assert analysis["method"] == "ec50_intervals"
    assert analysis["ec50NotCompared"] == {"reason": "units-not-declared"}
    assert len(analysis["inputObservationIds"]) == analysis["observationCount"] == 54
    assert (
        sorted(first["inputObservationIds"] + second["inputObservationIds"])
        == analysis["inputObservationIds"]
    )
    assert analysis["result"]["p"] is None
    assert [row["group"] for row in analysis["result"]["curveEc50s"]] == [
        "Compound A",
        "Compound B",
    ]
    assert build_research_plan(result)["panels"][0]["axes"]["x"]["scale"] == "log10"


def test_r14_and_r15_reference_models() -> None:
    mm = parameters(reference("R14")["fits"]["curves"][0])
    assert mm["Vmax"]["estimate"] == pytest.approx(1500, rel=0.12)
    assert mm["Km"]["estimate"] == pytest.approx(2, rel=0.4)
    decay = parameters(reference("R15")["fits"]["curves"][0])
    growth = parameters(reference("R15 reflected")["fits"]["curves"][0])
    assert 0 < decay["t½"]["se"] < decay["t½"]["estimate"]
    assert decay["t½"]["estimate"] == pytest.approx(0.25, rel=0.25)
    assert growth["Plateau"]["estimate"] == pytest.approx(-decay["Plateau"]["estimate"])
    for row in ("Span", "k", "t½"):
        assert growth[row]["estimate"] == pytest.approx(decay[row]["estimate"])
        assert growth[row]["se"] == pytest.approx(decay[row]["se"])


def test_r13_wald_errors_use_the_residual_jacobian() -> None:
    result = reference("R13")
    names = ("Hill", "Bottom", "Top", "EC50")
    for curve in result["fits"]["curves"]:
        rows = parameters(curve)
        hill, bottom, top, ec50 = (rows[name]["estimate"] for name in names)
        points = [
            point for point in result["points"] if point["observation"]["group"] == curve["group"]
        ]
        x, y = (np.array([point[axis] for point in points]) for axis in ("x", "y"))
        log_ratio = np.log(x / ec50)
        weight = expit(-hill * log_ratio)
        slope = (top - bottom) * weight * (1 - weight)
        jacobian = np.column_stack((-log_ratio * slope, 1 - weight, weight, slope * hill / ec50))
        residual = bottom + (top - bottom) * weight - y
        rss = float(residual @ residual)
        df = len(y) - len(names)
        errors = np.sqrt(np.diag(np.linalg.inv(jacobian.T @ jacobian)) * rss / df)
        assert curve["df"] == df
        assert curve["rss"] == pytest.approx(rss)
        for name, se in zip(names, errors, strict=True):
            row = rows[name]
            assert row["se"] == pytest.approx(se, rel=1e-7)
            half_width = t.ppf(0.975, df) * se
            assert (row["lower"], row["upper"]) == pytest.approx(
                (row["estimate"] - half_width, row["estimate"] + half_width)
            )


def test_4pl_supports_rising_responses() -> None:
    dose = np.repeat([0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0], 2)
    mean = 10.0 + 80.0 / (1.0 + (dose / 1.5) ** -1.3)
    noise = np.tile([-0.4, 0.4], len(dose) // 2)
    first = (mean + noise).tolist()
    second = (2 * mean - noise).tolist()
    x = dose.tolist()
    fit1 = nonlinear.fit_model(nonlinear.LOGISTIC, x, first, 0.95)
    fit2 = nonlinear.fit_model(nonlinear.LOGISTIC, x, second, 0.95)
    assert fit1.parameter("Hill") == pytest.approx(-1.3)
    assert fit2.parameter("EC50") == pytest.approx(1.5)


DOSES = np.repeat([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], 2)
SCATTER = np.array([2, -1, -2, 1, 1, -2, 2, 1, -1, 2, -2, 1])
EVEN = np.tile([1, -1], 6)


@pytest.mark.parametrize(
    ("model", "means", "undetermined"),
    [
        # Doses that stop where the curve has only begun to fall, and doses on both sides.
        (nonlinear.LOGISTIC, 100 / (1 + DOSES / 60), ["Bottom", "EC50", "Hill"]),
        (nonlinear.LOGISTIC, 100 / (1 + (DOSES / 5) ** 2), []),
        # Even readings, 101 and 99 or 1 and -1 at every dose: a step between two doses, where any
        # steep curve fits as well as any other.
        (nonlinear.LOGISTIC, np.where(DOSES < 5, 100, 0) + EVEN - SCATTER, ["EC50", "Hill"]),
        # Concentrations far below Km, and around it.
        ("michaelis_menten", 100 * DOSES / (300 + DOSES), ["Vmax", "Km"]),
        ("michaelis_menten", 100 * DOSES / (5 + DOSES), []),
        # Times that end long before the plateau, and well on it.
        ("one_phase_growth", 100 - 100 * np.exp(-DOSES / 100), ["k", "t½"]),
        ("one_phase_growth", 100 - 100 * np.exp(-DOSES / 5), []),
        ("one_phase_decay", 100 * np.exp(-DOSES / 5), []),
        # All of the fall before the second time: any faster rate fits as well. The first time is
        # not zero, so the height at zero is open too.
        ("one_phase_decay", 100 * np.exp(-4 * (DOSES - 1)), ["Span", "k", "t½"]),
        ("one_phase_growth", 100 - 100 * np.exp(-4 * (DOSES - 1)), ["Span", "k", "t½"]),
    ],
)
def test_a_fit_names_the_parameters_its_data_do_not_determine(
    model: nonlinear.Model, means: Any, undetermined: list[str]
) -> None:
    y = (means + SCATTER).tolist()
    fit = nonlinear.fit_model(model, DOSES.tolist(), y, 0.95)
    assert fit.undetermined == undetermined
    # Neither the interval that is shown, nor the units, nor a shifted scale change the data.
    assert nonlinear.fit_model(model, DOSES.tolist(), y, 0.5).undetermined == undetermined
    small = [value * 1e-6 for value in y]
    metres = (DOSES * 1e-9).tolist()
    assert nonlinear.fit_model(model, metres, small, 0.95).undetermined == undetermined
    if model != "michaelis_menten":
        moved = [value + 1e4 for value in y]
        assert nonlinear.fit_model(model, DOSES.tolist(), moved, 0.95).undetermined == undetermined


def test_a_rate_faster_than_the_first_interval_is_not_determined() -> None:
    # The interval of k is [2.5, 5.1], yet a fall that is over at once fits within the 5 % limit.
    x = np.repeat([0.0, 1, 2, 4, 8, 16], 2).tolist()
    y = [100.0, 98, 3, 2, -2, 1, 1, -2, 2, 1, -1, 2]
    fit = nonlinear.fit_model("one_phase_decay", x, y, 0.95)
    assert next(row["lower"] for row in fit.parameters if row["name"] == "k") > 2
    assert fit.undetermined == ["k", "t½"]


def test_a_chart_says_which_numbers_the_data_do_not_determine() -> None:
    rows = ["g,x,v"]
    for group, middle in (("Short", 60), ("Whole", 5)):
        values = 100 / (1 + (DOSES / middle) ** (1 if group == "Short" else 2)) + SCATTER
        rows += [f"{group},{x},{y}" for x, y in zip(DOSES, values, strict=True)]
    prepared = prepared_csv("\n".join(rows), group="g", x="x")
    texts = {
        "en": "The data do not determine these numbers of the fitted curve: Bottom, EC50, Hill "
        "(Short). Their errors are too large for them to be quoted.",
        "zh": "数据定不出拟合曲线的这些数值：Bottom、EC50、Hill（Short）。误差太大，不宜引用。",
    }
    for locale, text in texts.items():
        result = compute_chart(
            prepared,
            ScientificChartSpec.model_validate(
                {"kind": "xy", "fit": {"model": nonlinear.LOGISTIC}, "locale": locale}
            ),
        )
        short, whole = result["fits"]["curves"]
        assert short["undetermined"] == ["Bottom", "EC50", "Hill"]
        # A determined fit is stored as earlier versions stored it.
        assert "undetermined" not in whole
        plan = build_research_plan(result)
        assert text in plan["disclosures"]
        labels = [entry["label"] for entry in plan["panels"][0]["legend"]]
        assert labels[0] == f"Short · EC50 {'not determined' if locale == 'en' else '未确定'}"
        assert labels[1].startswith("Whole · EC50 = ")
        rows = [row[1] for table in plan["panels"][0]["parameterTables"] for row in table["rows"]]
        mark = " (not determined)" if locale == "en" else "（未确定）"
        assert rows == [
            f"Bottom{mark}", "Top", f"EC50{mark}", f"Hill{mark}", "Bottom", "Top", "EC50", "Hill"
        ]  # fmt: skip
        source = {"kind": "xy", "title": "", "unit": "", "scientific": result}
        assert text[:-1] in chart_caption(source, locale)
        # The chart of an earlier version has no such field, and says nothing new.
        del short["undetermined"]
        assert xy.notices(result, locale == "zh") == []
        assert text not in build_research_plan(result)["disclosures"]


def test_a_comparison_says_how_many_units_have_no_ec50_of_their_own() -> None:
    prepared = unit_curves()
    middles = {"A0": 0.09, "A1": 0.10, "A2": 0.11, "B0": 0.36, "B1": 0.4, "B2": 100.0}
    set_unit_responses(
        prepared,
        {unit: math.log(ec50) for unit, ec50 in middles.items()},
        np.random.default_rng(3),
    )
    result = run(prepared, nonlinear.LOGISTIC, compareEc50=True)
    units = {row["experimentalUnit"]: row for row in result["analysis"]["result"]["unitEc50s"]}
    assert [unit for unit, row in units.items() if row.get("undetermined")] == ["B2"]
    assert "the data of 1 experimental unit do not determine it." in " ".join(
        xy.notices(result, False)
    )
    assert "有 1 个实验单位的数据定不出自己的 EC50" in " ".join(xy.notices(result, True))


def test_jacobian_standard_errors_and_wald_interval_match_an_analytic_jacobian() -> None:
    # Symmetric errors leave the minimum at the known mean at every x.
    x = np.repeat([0.0, 1.0, 3.0, 8.0, 20.0], 2)
    vmax, km = 12.0, 2.0
    y = vmax * x / (km + x) + np.tile([-0.2, 0.2], len(x) // 2)
    solved = nonlinear.fit_model("michaelis_menten", x.tolist(), y.tolist(), 0.9)
    jacobian = np.column_stack([x / (km + x), -vmax * x / (km + x) ** 2])
    expected_rss = len(x) * 0.2**2
    expected_se = np.sqrt(np.diag(np.linalg.inv(jacobian.T @ jacobian)) * expected_rss / 8)
    assert solved.rss == pytest.approx(expected_rss)
    assert solved.df == 8
    for row, estimate, se in zip(solved.parameters, (vmax, km), expected_se, strict=True):
        assert row["estimate"] == pytest.approx(estimate, rel=1e-8)
        assert row["se"] == pytest.approx(se, rel=1e-7)
        assert [row["lower"], row["upper"]] == pytest.approx(
            [
                estimate - t.ppf(0.95, 8) * se,
                estimate + t.ppf(0.95, 8) * se,
            ]
        )


@pytest.mark.parametrize(
    ("model", "rows", "code"),
    [
        ("one_phase_decay", "1,3\n2,2\n3,1", "fit-too-few"),
        ("one_phase_growth", "0,1\n1,1\n2,1\n3,1", "fit-parameter-boundary"),
        ("one_phase_decay", "-1,5\n0,3\n1,2\n4,1", "fit-x-negative"),
        ("four_parameter_logistic", "0,5\n1,4\n2,3\n3,2\n4,1", "axis-log-nonpositive"),
    ],
)
def test_fit_refusals(model: nonlinear.Model, rows: str, code: str) -> None:
    with pytest.raises(PreparationError) as error:
        run(prepared_csv(f"x,v\n{rows}\n", x="x"), model)
    assert error.value.code == code


@pytest.mark.parametrize(
    ("solved", "code"),
    [
        (SimpleNamespace(success=False), "fit-nonconvergent"),
        (
            SimpleNamespace(success=True, fun=np.zeros(6), active_mask=np.array([0, 0, -1])),
            "fit-parameter-boundary",
        ),
    ],
)
def test_optimizer_refusals(
    monkeypatch: pytest.MonkeyPatch, solved: SimpleNamespace, code: str
) -> None:
    monkeypatch.setattr("scipy.optimize.least_squares", lambda *a, **kw: solved)
    with pytest.raises(PreparationError) as error:
        reference("R15")
    assert error.value.code == code


def test_ec50_comparison_requires_two_curves_and_a_4pl_model() -> None:
    with pytest.raises(PreparationError) as error:
        reference("R15", compare=True)
    assert error.value.code == "fit-comparison-kind"
    with pytest.raises(PreparationError) as error:
        run(
            prepared_csv("x,v\n1,5\n2,4\n3,3\n4,2\n5,1\n", x="x"),
            "four_parameter_logistic",
            compareEc50=True,
        )
    assert error.value.code == "fit-comparison-kind"


@pytest.mark.parametrize("case", ["R13", "R15"])
def test_frozen_nonlinear_plan_hash(case: str) -> None:
    fixture = json.loads(PLAN_FIXTURE.read_text(encoding="utf-8"))[case]
    result = reference(case)
    # Freeze optimizer output as a saved result would. Numerical tolerances are checked separately.
    result["fits"] = fixture["fits"]
    result["resultSha256"] = result_fingerprint(result)
    plan = build_research_plan(result)
    check_stored_plan(plan_bytes(plan))
    assert plan["planHash"] == fixture["planHash"]
    assert plan["source"]["resultSha256"] == result["resultSha256"]
    panel = plan["panels"][0]
    curves = [mark for mark in panel["marks"] if mark["id"].startswith("xy-fit:")]
    assert len(curves) == (2 if case == "R13" else 1)
    assert all(len(curve["x"]) == nonlinear.CURVE_POINTS for curve in curves)
    assert panel["parameterTables"][0]["columns"][-2:] == ["Estimate ± SE", "95% CI"]
    assert ("EC50" if case == "R13" else "t½") in panel["legend"][0]["label"]


def test_legend_and_table_take_their_text_and_curve_from_frozen_fit() -> None:
    result = reference("R15")
    original = build_research_plan(result)
    frozen = result["fits"]["curves"][0]
    parameters(frozen)["k"].update(estimate=2.5, se=0.5, lower=1.5, upper=3.5)
    frozen["y"][0] = 2.0
    result["resultSha256"] = result_fingerprint(result)
    replanned = build_research_plan(result)
    assert replanned["planHash"] != original["planHash"]
    panel = replanned["panels"][0]
    assert "k = 2.5" in panel["legend"][0]["label"]
    assert panel["marks"][0]["y"][0] == 2.0
    assert ["All", "k", "2.5 ± 0.5", "[1.5, 3.5]"] in panel["parameterTables"][0]["rows"]
    artifacts = draw_plan(replanned)
    assert b"Estimate \xc2\xb1 SE" in artifacts["svg"]
    assert b"[1.5, 3.5]" in artifacts["svg"]
    assert artifacts["png"].startswith(b"\x89PNG")
    assert artifacts["pdf"].startswith(b"%PDF")
    composed = Figure()
    draw_plan(replanned, target_figure=composed, target_axis=composed.subplots())
    assert len(composed.axes) == 2
    assert "[1.5, 3.5]" in {text.get_text() for text in composed.axes[1].texts}


def test_saved_chart_serves_the_frozen_fits_plan_and_comparison(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        revision = applied(
            client,
            identifier,
            (FIXTURES / "R13_dose_response.csv").read_bytes(),
            {
                "mapping": {
                    "sample": "replicate",
                    "group": "compound",
                    "x": "concentration_uM",
                    "value": "viability_pct",
                }
            },
        )
        base = f"/api/v1/projects/{identifier}/research/charts"
        saved = client.post(
            base,
            json={
                "revisionId": revision,
                "spec": {
                    "kind": "xy",
                    "fit": {"model": "four_parameter_logistic", "compareEc50": True},
                },
            },
        )
        assert saved.status_code == 200, saved.text
        chart = saved.json()
        url = f"{base}/{chart['id']}"
        assert client.get(url).json()["analysis"] == chart["analysis"]
        frozen = client.get(f"{url}/artifact/json").json()["result"]
        served = client.get(f"{url}/plan")
        assert served.status_code == 200, served.text
        check_stored_plan(served.content)
        assert served.json() == build_research_plan(frozen)
        assert len(served.json()["panels"][0]["parameterTables"][0]["rows"]) == 8


@pytest.fixture(scope="module")
def r_fit_cases() -> dict[str, Any]:
    if not ANSWER_KEY.exists():
        pytest.skip("R fit answer key has not been generated")
    cases = json.loads(ANSWER_KEY.read_text(encoding="utf-8"))["cases"]
    return {case["case"]: case for case in cases}


@pytest.mark.parametrize(
    "name",
    ["Compound A", "Compound B", "R13 shared vs separate EC50", "R14", "R15", "R15 reflected"],
)
def test_r_fit_answer_keys(name: str, r_fit_cases: dict[str, Any]) -> None:
    case = r_fit_cases[name]
    if name == "R13 shared vs separate EC50":
        # 2.6 tested pooled curves; what it stored is still drawn and is what R computes.
        path = FIXTURES.parent / "v26/stored-results.json"
        stored = json.loads(path.read_text(encoding="utf-8"))["results"]["pooled EC50"]
        numbers = stored["result"]["analysis"]["result"]
        assert numbers["df"] == case["df"]
        assert numbers["p"] == pytest.approx(case["p"], rel=2e-3, abs=1e-12)
        assert numbers["statistic"]["value"] == pytest.approx(case["statistic"], rel=2e-3)
        for kind, prefix in (("sharedEC50", "shared"), ("separateEC50", "separate")):
            assert numbers["models"][kind]["aic"] == pytest.approx(case[f"{prefix}AIC"], rel=2e-4)
            assert numbers["models"][kind]["rss"] == pytest.approx(case[f"{prefix}RSS"], rel=2e-4)
        return

    if case["model"] == nonlinear.LOGISTIC:
        curve = next(fit for fit in reference("R13")["fits"]["curves"] if fit["group"] == name)
        assert case.get("covariance") == "residual-jacobian", (
            "R13 needs a residual-Jacobian answer key. "
            "From api/, run Rscript scripts/answer_keys/fits.R to regenerate fits.json."
        )
    else:
        curve = reference(name)["fits"]["curves"][0]
    assert curve["df"] == case["df"]
    for metric in ("rss", "aic"):
        assert curve[metric] == pytest.approx(case[metric], rel=2e-4), metric
    by_parameter = parameters(curve)
    for expected in case["parameters"]:
        parameter = expected["name"]
        for field in ("estimate", "se", "lower", "upper"):
            assert by_parameter[parameter][field] == pytest.approx(
                expected[field], rel=2e-3, abs=1e-4
            ), f"{parameter} {field}"


def test_the_per_unit_ratio_matches_r(r_fit_cases: dict[str, Any]) -> None:
    case = r_fit_cases["R13 per-unit EC50 ratio"]
    body = (FIXTURES / "R13_dose_response.csv").read_text(encoding="utf-8")
    prepared = prepared_csv(
        body,
        value="viability_pct",
        group="compound",
        x="concentration_uM",
        sample="replicate",
        experimentalUnit="replicate",
    )
    analysis = run(prepared, nonlinear.LOGISTIC, compareEc50=True)["analysis"]
    assert analysis["method"] == "ec50_per_unit_welch"
    numbers = analysis["result"]
    assert numbers["statistic"]["value"] == pytest.approx(case["statistic"], rel=2e-3)
    assert numbers["df"] == pytest.approx(case["df"], rel=2e-3)
    assert numbers["p"] == pytest.approx(case["p"], rel=5e-3)
    for ours, theirs in (("value", "ratio"), ("lower", "lower"), ("upper", "upper")):
        assert numbers["estimate"][ours] == pytest.approx(case[theirs], rel=2e-3)
    fitted = {row["experimentalUnit"]: row["ec50"] for row in numbers["unitEc50s"]}
    assert fitted == pytest.approx({row["unit"]: row["ec50"] for row in case["units"]}, rel=2e-3)
