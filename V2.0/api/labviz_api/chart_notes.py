"""The lines under a chart that say what it draws, as a paper's caption would."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .engine.layers import LAYERS
from .engine.layers.counts import (
    averages_repeats,
    count_text,
    drawn_summary,
    given_text,
    holds_means,
    place_counts,
    unit_counts,
)
from .engine.stats import SUMMARIES
from .engine.stats.methods import METHODS
from .engine.text import Text

EFFECT_NAMES = {
    "group": Text("Group", "组别"),
    "factorB": Text("Factor B", "因素 B"),
    "repeated": Text("Repeated factor", "重复测量因素"),
    "interaction": Text("Interaction", "交互作用"),
}


def bracket_label(p: float, style: str) -> str:
    if style == "stars":
        return "*" * sum(p <= level for level in (0.05, 0.01, 0.001, 0.0001)) or "ns"
    value = f"{max(p, 0.0001):.4f}"
    if style == "compact":
        value = value.removeprefix("0")
    if p < 0.0001:
        return ("p < " if style == "p" else "< ") + value
    return ("p = " if style == "p" else "") + value


def digits(value: float) -> str:
    """Four significant digits, without an exponent for the values tests give."""
    return format(float(f"{value:.4g}"), ".15g").replace("-", "−")


def found_text(found: dict[str, Any], zh: bool) -> str:
    """What a test or one effect of it found: "F(2, 21) = 90.8, p < 0.0001"."""
    parts = []
    if (estimate := found.get("estimate")) and estimate["name"] in {"r", "rho"}:
        parts.append(f"{estimate['name']} = {digits(estimate['value'])}")
    if statistic := found.get("statistic"):
        df = found.get("df")
        degrees = df if isinstance(df, list) else [] if df is None else [df]
        within = f"({', '.join(map(digits, degrees))})" if degrees else ""
        name = {"X-squared": "χ²"}.get(statistic["name"], statistic["name"])
        parts.append(f"{name}{within} = {digits(statistic['value'])}")
    if found.get("p") is not None:
        parts.append(bracket_label(found["p"], "p"))
    return ("，" if zh else ", ").join(parts)


def effect_name(term: str, result: dict[str, Any]) -> str:
    """An effect by the columns of the data it stands for, where those have a name."""
    locale, columns = result["spec"]["locale"], result.get("columns", {})
    within = result["analysis"]["design"].get("within")
    second = (
        result.get("xField")
        if within == "xValue"
        else columns.get("time" if within == "time" else "factorB")
    )
    names = {"group": columns.get("group"), "factorB": second, "repeated": second}
    if term == "interaction":
        one, other = (names[key] for key in ("group", "factorB"))
        if one and other:
            return f"{one} × {other}"
    return names.get(term) or str(getattr(EFFECT_NAMES.get(term, Text(term, term)), locale))


def test_lines(result: dict[str, Any]) -> list[str]:
    """The test of a chart as a whole, which its brackets do not say, a line for each effect.

    The one that the plot itself names, a correlation over its line, is left out.
    """
    analysis = result.get("analysis")
    if analysis is None or analysis["method"] not in METHODS or "xyRegression" in result:
        return []
    zh = result["spec"]["locale"] == "zh"
    found = analysis["result"]
    told = [
        f"{effect_name(effect['term'], result)} {found_text(effect, zh)}"
        for effect in found.get("effects") or []
    ] or [found_text(found, zh)]
    if not told[0]:
        return []
    name = getattr(METHODS[analysis["method"]].label, result["spec"]["locale"])
    return [f"{name}{'：' if zh else ': '}{told[0]}", *told[1:]]


def unmarked_text(result: dict[str, Any]) -> str | None:
    """Which comparisons of the test have no bracket, where that was not the user's choice."""
    told = result.get("marksLeftOut")
    if told is None:
        return None
    total, drawn, control = told["total"], told["drawn"], told["control"]
    if result["spec"]["locale"] == "zh":
        if not drawn:
            return f"{total} 组比较都没有在图上标出"
        which = f"与 {control} 的 {drawn} 组" if control else f"{drawn} 组"
        return f"{total} 组比较中，图上只标出{which}"
    if not drawn:
        return f"None of the {total} comparisons is marked"
    which = f"the {drawn} with {control}" if control else str(drawn)
    return f"Of {total} comparisons, only {which} {'is' if drawn == 1 else 'are'} marked"


def said(counts: Iterable[tuple[int | None, int]]) -> set[tuple[int | None, int | None]]:
    """What counts name: their n, or their readings where there is no n."""
    return {(n, None if n is not None else readings) for n, readings in counts}


def places_text(result: dict[str, Any]) -> str:
    """How many values stand at one X, where that is not what the whole group has."""
    zh = result["spec"]["locale"] == "zh"
    places, groups = place_counts(result), unit_counts(result)
    whole = {pair for found in groups.values() for pair in found}
    if max(readings for _, readings in places) == 1 or said(places) == said(whole):
        return ""
    text = count_text(places, result["spec"]["locale"]).replace("\n", "" if zh else " ")
    return f"每个 X 处 {text}" if zh else f"{text} at each X"


def plain_disclosures(result: dict[str, Any]) -> list[str]:
    """What a chart worded for a paper draws, in the line under it."""
    spec, layer = result["spec"], LAYERS[result["spec"]["kind"]]
    zh, full = spec["locale"] == "zh", spec.get("notes") == "full"
    lines = []
    source = given_text(result)
    given = str(getattr(source, spec["locale"])) if source else ""
    if full and spec["summary"] != "none" and not given and single_readings(result):
        # A mean of one value is that value, and has no error.
        lines.append("每处只有一个读数" if zh else "One reading at each place")
    elif spec["summary"] != "none":
        text = str(getattr(SUMMARIES[drawn_summary(result)].label, spec["locale"]))
        if averages_repeats(result):
            text += (
                "；同一单位的重复读数先取平均"
                if zh
                else "; repeated readings of a unit are averaged first"
            )
        if given:
            text += ("；" if zh else "; ") + given
        lines.append(text)
    elif given:
        lines.append(given[:1].upper() + given[1:])
    if layer.plain_note:
        lines.append(getattr(layer.plain_note, spec["locale"]))
    # No group stands on these axes to have its n under it.
    if layer.x_axis in {"pairTimes", "numeric", "value"} and spec.get("countLabels") != "none":
        counts = [count for group in unit_counts(result).values() for count in group]
        text = count_text(counts, spec["locale"]).replace("\n", "" if zh else " ")
        if holds_means(result):
            text = text and (f"每个均值 {text}" if zh else f"{text} for each mean")
        elif len(result["groups"]) > 1:
            text = f"每组 {text}" if zh else f"{text} per group"
        if full and layer.x_axis == "numeric" and not holds_means(result):
            text = ("，" if zh else ", ").join(filter(None, (places_text(result), text)))
        if text:
            lines.append(text)
    if full:
        lines += [*test_lines(result), *filter(None, [unmarked_text(result)])]
    if excluded := len(result["excluded"]):
        noun = "value" if excluded == 1 else "values"
        lines.append(f"已排除 {excluded} 个值" if zh else f"{excluded} {noun} excluded")
    return lines


def single_readings(result: dict[str, Any]) -> bool:
    """Whether every mean that is drawn is of one reading."""
    return all(readings == 1 for _, readings in place_counts(result))
