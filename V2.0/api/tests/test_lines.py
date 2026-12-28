"""Straight lines, polynomials, logarithmic and power curves against R's lm() and nls()."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from test_research_charts import prepared_csv

from labviz_api.engine.fit import lines
from labviz_api.engine.fit.lines import LINE_MODELS, equation, fit_line
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_outputs import chart_caption

KEY = Path(__file__).parent / "fixtures" / "answer_keys" / "lines.json"
FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v29-line-fit-plan.json"
CASES: list[dict[str, Any]] = json.loads(KEY.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize(
    ("case", "band"),
    [
        pytest.param(case, band, id=f"{case['case']}, {case['model']}, {band}")
        for case in CASES
        for band in case["bands"]
    ],
)
def test_a_curve_and_its_band_equal_r(case: dict[str, Any], band: lines.Band) -> None:
    # nls() itself stops at 1e-8.
    close = 1e-6 if case["model"] == "power" else 1e-9
    fit = fit_line(case["model"], case["x"], case["y"], case["confidence"], band, case.get("error"))
    assert [row["name"] for row in fit.parameters] == [row["name"] for row in case["parameters"]]
    for ours, theirs in zip(fit.parameters, case["parameters"], strict=True):
        for name in ("estimate", "se", "lower", "upper"):
            assert ours[name] == pytest.approx(theirs[name], rel=close, abs=close * theirs["se"])
    assert (fit.df, fit.n) == (case["df"], len(case["x"]))
    assert fit.rss == pytest.approx(case["rss"], rel=close)
    assert fit.r2 == pytest.approx(case["r2"], rel=close)
    # The lowest x, the middle between the two and the highest.
    middle = int(np.argmin(np.abs(np.asarray(fit.x) - (fit.x[0] + fit.x[-1]) / 2)))
    for name, drawn in (("y", fit.y), ("lower", fit.lower), ("upper", fit.upper)):
        there = [drawn[0], drawn[middle], drawn[-1]]
        assert there == pytest.approx(case["bands"][band][name], rel=close)


@pytest.mark.parametrize("model", LINE_MODELS)
@pytest.mark.parametrize("scale", [1e-150, 1e-9, 1e9, 1e150])
def test_the_unit_of_y_changes_nothing_but_the_unit(model: lines.LineModel, scale: float) -> None:
    x, y = [1.0, 2, 3, 5, 8, 9], [2.0, 3.5, 3, 6, 7.5, 11]
    fit = fit_line(model, x, y, 0.95, "mean")
    scaled = fit_line(model, x, [value * scale for value in y], 0.95, "mean")
    assert scaled.r2 == pytest.approx(fit.r2, rel=1e-6)
    assert scaled.upper == pytest.approx([value * scale for value in fit.upper], rel=1e-6)
    assert scaled.parameters[-1]["estimate"] == pytest.approx(
        fit.parameters[-1]["estimate"] * (1 if model == "power" else scale), rel=1e-6
    )


def test_an_exact_line_has_no_error_and_equal_values_have_no_r2() -> None:
    fit = fit_line("linear", [0.0, 1, 2, 3], [1.0, 3, 5, 7], 0.95, "prediction")
    assert [row["estimate"] for row in fit.parameters] == pytest.approx([2, 1])
    assert max(row["se"] for row in fit.parameters) < 1e-12
    level = fit_line("linear", [0.0, 1, 2, 3], [4.0] * 4, 0.95, None)
    assert level.r2 is None
    assert [row["estimate"] for row in level.parameters] == pytest.approx([0, 4], abs=1e-12)
    assert level.lower == level.upper == []


@pytest.mark.parametrize(
    ("model", "x", "code"),
    [
        ("linear", [1.0, 2], "fit-too-few"),
        ("linear", [3.0, 3, 3, 3], "fit-too-few"),
        ("cubic", [1.0, 2, 3, 3, 2, 1], "fit-too-few"),
        ("logarithmic", [0.0, 1, 2, 3], "fit-x-positive"),
        ("power", [-1.0, 1, 2, 3], "fit-x-positive"),
    ],
)
def test_what_cannot_be_fitted_is_refused(
    model: lines.LineModel, x: list[float], code: str
) -> None:
    with pytest.raises(PreparationError) as refused:
        fit_line(model, x, [float(i * i % 7) for i in range(len(x))], 0.95, None)
    assert refused.value.code == code


def test_a_power_curve_may_lie_below_zero() -> None:
    x = [1.0, 2, 3, 4, 5]
    fit = fit_line("power", x, [-2 * value**1.5 for value in x], 0.95, None)
    assert [row["estimate"] for row in fit.parameters] == pytest.approx([-2, 1.5], rel=1e-9)


@pytest.mark.parametrize(
    ("model", "values", "text"),
    [
        ("linear", {"Slope": -3.93241, "Intercept": -17.5791}, "y = −17.58 − 3.932x"),
        ("quadratic", {"B0": 1.0, "B1": 0.5, "B2": -1.2e-7}, "y = 1 + 0.5x − 1.2·10^-7x²"),
        ("logarithmic", {"a": 2.0, "b": 3.0}, "y = 2 + 3·ln x"),
        ("power", {"a": 2.0, "b": -0.5}, "y = 2·x^−0.5"),
    ],
)
def test_an_equation_is_written_with_its_signs(
    model: lines.LineModel, values: dict[str, float], text: str
) -> None:
    x = np.linspace(1, 9, 20)
    y = lines._drawn(model, [values[name] for name in lines.NAMES[model]], x)
    assert equation(model, values, x.tolist(), y.tolist()) == text


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case['case']}, {case['model']}")
def test_an_equation_as_written_draws_its_curve(case: dict[str, Any]) -> None:
    fit = fit_line(case["model"], case["x"], case["y"], 0.95, None)
    told = {row["name"]: row["estimate"] for row in fit.parameters}
    text = equation(case["model"], told, fit.x, fit.y)
    code = re.sub(r"·10\^(-?\d+)", r"e\1", text.removeprefix("y = ").replace("−", "-"))
    for written, meant in (
        ("·ln x", "*np.log(x)"),
        ("·x^", "*x**"),
        ("x²", "*x**2"),
        ("x³", "*x**3"),
    ):
        code = code.replace(written, meant)
    code = re.sub(r"(\d)x", r"\1*x", code)
    drawn = eval(code, {"x": np.asarray(fit.x), "np": np})
    assert np.max(np.abs(drawn - fit.y)) <= (max(fit.y) - min(fit.y)) / 100


def drawn(body: str, locale: str = "en", **options: Any) -> dict[str, Any]:
    prepared = prepared_csv(body, value="y", x="x", **({"group": "g"} if body[0] == "g" else {}))
    spec = {"kind": "xy", "locale": locale, **options}
    return compute_chart(prepared, ScientificChartSpec.model_validate(spec))


CARS = "x,y\n" + "".join(f"{x},{y}\n" for x, y in zip(CASES[0]["x"], CASES[0]["y"], strict=True))
GROUPS = "g,x,y\n" + "".join(
    f"{name},{x},{y + shift}\n"
    for name, shift in (("A", 0), ("B", 30))
    for x, y in zip(CASES[0]["x"], CASES[0]["y"], strict=True)
)


def rounded(value: Any) -> Any:
    if isinstance(value, dict):
        hashes = {"planHash", "resultSha256"}
        return {key: rounded(item) for key, item in value.items() if key not in hashes}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(f"{value:.9g}") if isinstance(value, float) else value


def test_the_plan_is_the_one_that_the_preview_is_tested_with() -> None:
    fit = {"model": "linear", "band": "mean", "equation": True}
    plan = build_research_plan(drawn(GROUPS, fit=fit))
    # Processors differ in the last digits of a line, and so do the hashes over them.
    assert rounded(plan) == rounded(json.loads(FIXTURE.read_text("utf-8")))
    # Bands lie behind the curves, and these behind the points.
    assert [mark["id"] for mark in plan["panels"][0]["marks"]] == [
        f"{kind}:{group}" for kind in ("xy-band", "xy-fit", "points") for group in (0, 1)
    ]


def test_a_chart_says_what_is_shaded_and_which_equation_was_fitted() -> None:
    fit = {"model": "quadratic", "band": "prediction", "equation": True, "confidence": 0.9}
    for locale, shaded, title in (
        ("en", "Shaded: 90% band for one new value at each X.", "Fit parameters: "),
        ("zh", "阴影为单个新值的预测带（90%），逐个 X 计算。", "拟合参数："),
    ):
        plan = build_research_plan(drawn(CARS, locale, fit=fit))
        assert shaded in plan["disclosures"]
        assert plan["panels"][0]["parameterTables"][0]["title"] == f"{title}y = B0 + B1·x + B2·x²"
        assert plan["panels"][0]["legend"][0]["label"] == (
            "y = 2.47 + 0.9133x + 0.09996x², R² = 0.6673"
        )


def test_the_exported_caption_says_what_the_line_and_its_shade_are() -> None:
    def caption(locale: str, **fit: Any) -> str:
        science = drawn(CARS, locale, fit=fit)
        chart = {"scientific": science, "kind": "xy", "title": "", "unit": None}
        return chart_caption(chart, locale)

    assert caption("en", model="linear", band="mean").endswith(
        ". Linear fit by least squares. Shaded: 95% confidence band of the mean at each X."
    )
    assert caption("zh", model="power").endswith("。幂函数拟合（最小二乘）。")
    assert "least squares" not in caption("en", model="michaelis_menten")


def test_without_a_request_no_band_and_no_equation_are_kept() -> None:
    result = drawn(CARS, fit={"model": "power"})
    assert result["spec"]["fit"] == {"model": "power", "confidence": 0.95, "compareEc50": False}
    assert not {"band", "equation"} & result["fits"].keys()
    assert not {"lower", "upper"} & result["fits"]["curves"][0].keys()
    assert build_research_plan(result)["panels"][0]["legend"][0]["label"] == "Power fit"


def test_a_correlation_draws_no_second_line_over_the_fitted_one() -> None:
    test = {"method": "pearson", "unit": "observation"}

    def polylines(**options: Any) -> list[str]:
        panel = build_research_plan(drawn(CARS, test=test, **options))["panels"][0]
        return [mark["id"] for mark in panel["marks"] if mark["kind"] == "polyline"]

    assert polylines(fit={"model": "linear"}) == ["xy-fit:0"]
    assert len(polylines()) == 1
    assert len(polylines(fit={"model": "quadratic"})) == 2


@pytest.mark.parametrize("asked", [{"band": "mean"}, {"equation": True}])
def test_the_other_curves_have_no_band_and_no_equation(asked: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="have a band, an equation"):
        ScientificChartSpec.model_validate(
            {"kind": "xy", "fit": {"model": "michaelis_menten", **asked}}
        )


def test_the_means_of_a_new_chart_stand_without_a_line_beside_a_fitted_curve() -> None:
    prepared = prepared_csv(CARS, value="y", x="x")

    def means(new: bool = True, **options: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        spec = ScientificChartSpec.model_validate(
            {"kind": "xy", "summary": "mean", "summaryUnit": "observation", **options}
        )
        result = compute_chart(prepared, new_chart_spec(prepared, spec) if new else spec)
        marks = build_research_plan(result)["panels"][0]["marks"]
        return result["spec"], next(mark for mark in marks if mark["id"] == "xy-mean:0")

    curve: dict[str, Any] = {"fit": {"model": "linear"}}
    spec, drawn_means = means(**curve)
    assert spec["joinMeans"] is False
    # Every mean begins a run of its own.
    assert drawn_means["breaks"] == list(range(1, len(drawn_means["x"])))
    # Asked for, or stored before there was a choice, the line stays, and nothing is written.
    for joined in (means(), means(**curve, joinMeans=True), means(new=False, **curve)):
        assert "joinMeans" not in joined[0]
        assert "breaks" not in joined[1]
    with pytest.raises(ValidationError, match="joinMeans does not apply"):
        ScientificChartSpec.model_validate({"kind": "violin", "joinMeans": False})


@pytest.mark.parametrize("model", ["logarithmic", "power"])
def test_a_curve_over_decades_bends_between_the_low_doses_too(model: lines.LineModel) -> None:
    fit = fit_line(model, [0.01, 0.1, 1, 10, 100], [98.1, 91, 62.4, 21.7, 6.3], 0.95, None)
    steps = np.abs(np.diff(fit.y))
    assert np.all(np.diff(fit.x) > 0)
    assert steps.max() < (max(fit.y) - min(fit.y)) / 50
