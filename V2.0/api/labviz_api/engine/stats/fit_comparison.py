"""Compare dose-response midpoints by experimental unit or by pooled curves."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from scipy.stats import f

from ...refusals import PreparationError
from ..fit.nonlinear import LOGISTIC, Fit, fit_model, gaussian_aic, shared_ec50_rss
from ..text import Text
from .methods.base import Inputs, outcome
from .methods.location import welch_t
from .units import fit_values

UNIT_METHOD = "ec50_per_unit_welch"
POOLED_METHOD = "ec50_extra_sum_of_squares"
METHOD_LABELS = {
    UNIT_METHOD: Text(
        "Welch t-test on per-unit log10 EC50", "按实验单位的 log10 EC50 进行 Welch t 检验"
    ),
    POOLED_METHOD: Text("EC50 extra sum-of-squares F test", "EC50 额外平方和 F 检验"),
}
FALLBACK_TEXT = {
    "units-not-declared": Text(
        "some or all observations lack experimental unit IDs",
        "部分或全部观测未声明实验单位",
    ),
    "too-few-units": Text(
        "each group needs at least two experimental units", "每组至少需要两个实验单位"
    ),
    "incomplete-unit-curve": Text(
        "unit {experimentalUnit} has fewer than five distinct doses",
        "实验单位 {experimentalUnit} 的不同剂量少于五个",
    ),
    "unit-fit-failed": Text(
        "the 4PL fit failed for unit {experimentalUnit}",
        "实验单位 {experimentalUnit} 的 4PL 拟合失败",
    ),
}


def pooling_notice(analysis: dict[str, Any], locale: str) -> str:
    parts = []
    if fallback := analysis.get("ec50Fallback"):
        reason = getattr(FALLBACK_TEXT[fallback["reason"]], locale).format(**fallback)
        if fallback.get("group") is not None:
            reason += f" ({fallback['group']})"
        parts.append(
            f"使用合并曲线检验，原因是{reason}。"
            if locale == "zh"
            else f"The test used pooled curves because {reason}."
        )
    if repeats := analysis.get("repeats"):
        n, units = repeats["observations"], repeats["units"]
        parts.append(
            f"检验计入来自 {units} 个实验单位的 {n} 个观测。"
            if locale == "zh"
            else f"The test counted {n} observations from {units} experimental units."
        )
    return (" " if locale == "en" else "").join(parts)


def ratio_text(analysis: dict[str, Any], locale: str) -> str:
    estimate = analysis["result"]["estimate"]
    name = "EC50 几何均值比" if locale == "zh" else "Geometric mean EC50 ratio"
    ci = "置信区间" if locale == "zh" else "CI"
    return (
        f"{name} = {estimate['value']:.4g} "
        f"({estimate['level']:.1%} {ci} [{estimate['lower']:.4g}, {estimate['upper']:.4g}])"
    )


def compare_ec50_by_unit(
    groups: dict[str | None, list[dict[str, Any]]], confidence: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    grouped: dict[str | None, dict[str, list[dict[str, Any]]]] = {}
    for group, items in groups.items():
        units: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            unit = item["experimentalUnit"]
            if unit is None:
                return None, {"reason": "units-not-declared"}
            units[unit].append(item)
        grouped[group] = units
    if any(len(units) < 2 for units in grouped.values()):
        return None, {"reason": "too-few-units"}

    curves = []
    for group, units in grouped.items():
        for unit, members in sorted(units.items()):
            x, y = fit_values(members)
            identity = {"group": group, "experimentalUnit": unit}
            if len(set(x)) < 5:
                return None, {"reason": "incomplete-unit-curve", **identity}
            curves.append((identity, x, y))

    unit_ec50s = []
    logs: dict[str | None, list[float]] = defaultdict(list)
    for identity, x, y in curves:
        try:
            ec50 = fit_model(LOGISTIC, x, y, confidence).parameter("EC50")
            log_ec50 = math.log10(ec50)
        except (ValueError, ArithmeticError):
            return None, {"reason": "unit-fit-failed", **identity}
        unit_ec50s.append({**identity, "ec50": ec50})
        logs[identity["group"]].append(log_ec50)
    first, second = logs.values()
    result = welch_t(Inputs(first, second, confidence=confidence))
    estimate = result["estimate"]
    for field in ("value", "lower", "upper"):
        # The two-sided interval and estimate are on the log10 scale.
        estimate[field] = 10.0 ** estimate[field]
        if not 0 < estimate[field] < math.inf:
            raise PreparationError(
                "chart-numeric-range", "The EC50 ratio or its interval is outside numeric range."
            )
    estimate["name"] = "ec50_ratio"
    return {**result, "unitEc50s": unit_ec50s}, None


def compare_ec50(
    curves: list[tuple[list[float], list[float], Fit]], confidence: float
) -> dict[str, Any]:
    restricted = shared_ec50_rss(curves)
    first, second = (fit for _, _, fit in curves)
    rss = first.rss + second.rss
    n, df = first.n + second.n, first.df + second.df
    # Both models use all of the same y observations and one common residual variance.
    if rss <= 0 or not math.isfinite(restricted) or restricted < rss * (1 - 1e-8):
        raise PreparationError(
            "fit-comparison-undefined", "The nested fit comparison is undefined."
        )
    restricted = max(restricted, rss)
    statistic = (restricted - rss) / (rss / df)
    first_ec50, second_ec50 = first.parameter("EC50"), second.parameter("EC50")
    numbers = outcome(
        statistic=("F", statistic),
        p=float(f.sf(statistic, 1, df)),
        estimate=("ec50_difference", first_ec50 - second_ec50),
        interval=(None, None),
        level=confidence,
    )
    return {
        **numbers,
        "df": [1, df],
        "models": {
            "sharedEC50": {
                "rss": restricted,
                "aic": gaussian_aic(restricted, n, 7),
                "parameters": 7,
            },
            "separateEC50": {"rss": rss, "aic": gaussian_aic(rss, n, 8), "parameters": 8},
        },
    }
