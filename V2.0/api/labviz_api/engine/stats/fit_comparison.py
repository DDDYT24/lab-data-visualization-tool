"""Compare dose-response midpoints by experimental unit, or say why they are not compared."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from ...refusals import PreparationError
from ..fit.nonlinear import LOGISTIC, fit_model
from ..text import Text
from .methods.base import Inputs
from .methods.location import welch_t
from .units import fit_values

UNIT_METHOD = "ec50_per_unit_welch"
# Until 2.6 curves that could not be compared by unit were tested on their pooled readings. Those
# results are still shown as they were saved; no new one is made.
POOLED_METHOD = "ec50_extra_sum_of_squares"
INTERVALS_METHOD = "ec50_intervals"
METHOD_LABELS = {
    UNIT_METHOD: Text(
        "Welch t-test on per-unit log10 EC50", "按实验单位的 log10 EC50 进行 Welch t 检验"
    ),
    POOLED_METHOD: Text("EC50 extra sum-of-squares F test", "EC50 额外平方和 F 检验"),
    INTERVALS_METHOD: Text("EC50 of each curve, not compared", "各曲线的 EC50，未作比较"),
}
#: Why the curves cannot be compared by experimental unit.
REASON_TEXT = {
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
NEEDED = (
    Text(
        "A comparison needs an experimental unit on every value and at least two units per group.",
        "比较需要每个值都声明实验单位，且每组至少两个单位。",
    ),
    Text(
        "Each unit needs five doses and a curve that fits.",
        "每个单位需要五个剂量，并能拟合出曲线。",
    ),
)
ONE_FIT = Text(
    "Each interval describes one fit, not the agreement between experiments.",
    "每个区间只描述一次拟合，不代表实验之间的一致程度。",
)


def reason_text(reason: dict[str, Any], locale: str) -> str:
    text = getattr(REASON_TEXT[reason["reason"]], locale).format(**reason)
    return f"{text} ({reason['group']})" if reason.get("group") is not None else text


def undetermined_mark(zh: bool) -> str:
    """Beside a fitted number that the data do not determine."""
    return "（未确定）" if zh else " (not determined)"


def not_compared(analysis: dict[str, Any], locale: str) -> list[str]:
    """Why there is no comparison, each curve's EC50, how to read it, and what is needed."""
    reason = reason_text(analysis["ec50NotCompared"], locale)
    zh = locale == "zh"
    unnamed = "未命名组" if zh else "Unlabelled group"
    curves = [
        f"{unnamed if row['group'] is None else row['group']}: EC50"
        f"{undetermined_mark(zh) if row.get('undetermined') else ''} = {row['ec50']:.4g} "
        f"({row['level'] * 100:g}% "
        + ("置信区间" if zh else "CI")
        + f" [{row['lower']:.4g}, {row['upper']:.4g}])"
        for row in analysis["result"]["curveEc50s"]
    ]
    return [
        f"未比较 EC50：{reason}。" if zh else f"The EC50s were not compared: {reason}.",
        ("；" if zh else "; ").join(curves) + ("。" if zh else "."),
        getattr(ONE_FIT, locale),
        *(getattr(line, locale) for line in NEEDED),
    ]


def pooling_notice(analysis: dict[str, Any], locale: str) -> str:
    parts = []
    if fallback := analysis.get("ec50Fallback"):
        reason = reason_text(fallback, locale)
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
            fit = fit_model(LOGISTIC, x, y, confidence)
            ec50 = fit.parameter("EC50")
            log_ec50 = math.log10(ec50)
        except (ValueError, ArithmeticError):
            return None, {"reason": "unit-fit-failed", **identity}
        doubt = {"undetermined": True} if "EC50" in fit.undetermined else {}
        unit_ec50s.append({**identity, "ec50": ec50, **doubt})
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
