"""What a chart's stored result states, as short facts, and how two results differ.

A template keeps these facts beside it, to show what new data changed. They are display data:
nothing is ever drawn or computed from them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import Field

from .dates import place_on_x
from .engine.stats.units import are_means
from .research_contract import ResearchModel

#: A longer result keeps the first facts. The test and the fits come first and always fit, so only
#: the means along a long x axis are left out; the view says how many rows there were.
MAX_FACTS = 3000

Number = Annotated[float, Field(allow_inf_nan=False)]


class Fact(ResearchModel):
    """One number: `name` says which, `group`, `level` and `other` what it belongs to."""

    kind: Literal["n", "summary", "statistic", "estimate", "p", "fit"]
    name: str
    group: str | None = None
    other: str | None = None
    level: str | float | None = None
    value: Number
    lower: Number | None = None
    upper: Number | None = None


class ResultFacts(ResearchModel):
    method: str | None = None
    method_version: str | None = None
    #: What n counts: observations, samples or experimental units.
    unit: str | None = None
    facts: list[Fact] = Field(default_factory=list, max_length=MAX_FACTS)
    total: int = Field(default=0, ge=0)


#: The facts a test gives; those of another method or unit are no change of the same number.
OF_THE_TEST = {"statistic", "estimate", "p"}


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _analysis_facts(analysis: dict[str, Any]) -> list[Fact]:
    numbers = analysis["result"]
    facts = [
        Fact(
            kind="n",
            name="n",
            group=row["group"],
            level=row.get("level"),
            value=row["n"],
        )
        for row in analysis["groups"]
    ]
    if numbers["statistic"] is not None:
        facts.append(
            Fact(
                kind="statistic",
                name=numbers["statistic"]["name"],
                value=numbers["statistic"]["value"],
            )
        )
    if (estimate := numbers["estimate"]) is not None:
        facts.append(
            Fact(
                kind="estimate",
                name=estimate["name"],
                value=estimate["value"],
                lower=estimate["lower"],
                upper=estimate["upper"],
            )
        )
    if numbers["p"] is not None:
        facts.append(Fact(kind="p", name="p", value=numbers["p"]))
    for effect in numbers.get("effects") or []:
        facts.append(
            Fact(kind="statistic", name=effect["term"], value=effect["statistic"]["value"])
        )
        facts.append(Fact(kind="p", name=effect["term"], value=effect["p"]))
    for row in (numbers.get("comparisons") or {}).get("rows", []):
        first, second = (_text(side) for side in row["groups"])
        pair: dict[str, Any] = {"group": first, "other": second, "level": row.get("at")}
        # Dunn's test compares ranks and gives no difference.
        if row["estimate"] is not None:
            facts.append(
                Fact(
                    kind="estimate",
                    name="comparison",
                    value=row["estimate"],
                    lower=row.get("lower"),
                    upper=row.get("upper"),
                    **pair,
                )
            )
        facts.append(Fact(kind="p", name="comparison", value=row["p"], **pair))
    return facts


def result_facts(result: dict[str, Any]) -> ResultFacts:
    """The facts of a scientific chart's result."""
    analysis = result.get("analysis")
    facts = []
    given = [point["observation"] for point in result.get("points", [])]
    if analysis:
        facts += _analysis_facts(analysis)
    elif given and are_means(given):
        # Means that came with their errors: how many values each stands for, where it is known.
        # A summary along X says so itself, below.
        facts += [
            Fact(
                kind="n",
                name="n",
                group=item["group"],
                level=item.get("factorB")
                if item.get("xValue") is None
                else place_on_x(result, item["xValue"]),
                value=item["n"],
            )
            for item in given
            if item.get("n") is not None
            and not any(group.get("xySummaries") for group in result["groups"])
        ]
    else:
        facts += [
            Fact(kind="n", name="n", group=group["label"], value=group["observations"])
            for group in result["groups"]
        ]
    for curve in (result.get("fits") or {}).get("curves", []):
        facts += [
            Fact(
                kind="fit",
                name=parameter["name"],
                group=curve["group"],
                value=parameter["estimate"],
                lower=parameter["lower"],
                upper=parameter["upper"],
            )
            for parameter in curve["parameters"]
        ]
    for index, peak in enumerate((result.get("peakFit") or {}).get("components", []), 1):
        facts += [
            Fact(kind="fit", name=name, level=index, value=peak[name]["estimate"])
            for name in ("centre", "width", "area")
        ]
    for curve in (result.get("offsetCurves") or {}).get("curves", []):
        components = curve.get("peakFit", {}).get("fit", {}).get("components", [])
        facts += [
            Fact(
                kind="fit",
                name=name,
                group=curve["group"],
                level=index,
                value=peak[name]["estimate"],
            )
            for index, peak in enumerate(components, 1)
            for name in ("centre", "width", "area")
        ]
    summary = result["spec"]["summary"]
    for group in result["groups"]:
        for cell in group.get("cells", [group]):
            if cell.get("summary") is None:
                continue
            lower, upper = cell.get("interval") or (None, None)
            facts.append(
                Fact(
                    kind="summary",
                    name=summary,
                    group=group["label"],
                    level=cell["label"] if "cells" in group else None,
                    value=cell["summary"],
                    lower=lower,
                    upper=upper,
                )
            )
        for point in group.get("xySummaries") or []:
            place = place_on_x(result, point["x"])
            at: dict[str, Any] = {"kind": "summary", "group": group["label"], "level": place}
            # How many readings this mean has; its unit is the chart's, not the test's.
            if point["summaryN"] is not None:
                facts.append(Fact(name="n", value=point["summaryN"], **at))
            if point["summary"] is not None:
                lower, upper = point.get("interval") or (None, None)
                facts.append(
                    Fact(name=summary, value=point["summary"], lower=lower, upper=upper, **at)
                )
    return ResultFacts(
        method=analysis["method"] if analysis else None,
        method_version=analysis["methodVersion"] if analysis else None,
        unit=analysis["analysisUnit"] if analysis else "observation",
        facts=facts[:MAX_FACTS],
        total=len(facts),
    )


def count_facts(analysis: dict[str, Any], table: dict[str, Any]) -> ResultFacts:
    """The size of each group of a count table, and its test."""
    facts = [
        Fact(kind="n", name="n", group=group, value=sum(counts))
        for group, counts in zip(table["groups"], table["counts"], strict=True)
    ]
    if (statistic := analysis["statistic"]) is not None:
        facts.append(Fact(kind="statistic", name=statistic["name"], value=statistic["value"]))
    if (estimate := analysis["estimate"]) is not None and estimate["value"] is not None:
        facts.append(Fact(kind="estimate", **estimate))
    if analysis["p"] is not None:
        facts.append(Fact(kind="p", name="p", value=analysis["p"]))
    return _table_facts(analysis, facts)


def survival_facts(chart: dict[str, Any]) -> ResultFacts:
    """The subjects and median of each curve, and the test between the curves."""
    curves = chart["analysis"]["curves"]
    facts = [Fact(kind="n", name="n", group=c["group"], value=c["atRisk"][0]) for c in curves]
    tested = chart["logRank"]
    if tested:
        facts.append(Fact(kind="p", name="p", value=tested["p"]))
    facts += [
        Fact(kind="summary", name="median", group=curve["group"], **curve["median"])
        for curve in curves
        if curve["median"]["value"] is not None
    ]
    return _table_facts(tested or chart["analysis"], facts)


def _table_facts(analysis: dict[str, Any], facts: list[Fact]) -> ResultFacts:
    return ResultFacts(
        method=analysis["method"],
        method_version=analysis["methodVersion"],
        unit="observation",
        facts=facts,
        total=len(facts),
    )


def difference(
    before: ResultFacts | None,
    after: ResultFacts,
    group_name: Callable[[Any], Any] = lambda name: name,
    level_name: Callable[[Any], Any] = lambda name: name,
) -> dict[str, Any]:
    """The two results row by row. The names say what the new data calls an old group or level.

    A row's `change` is the new value minus the old, and absent where the two are not the same
    quantity: another method, another version of it, or another analysis unit. Without an old
    result the rows hold the new one alone.
    """
    if before is None:
        before = after.model_copy(update={"facts": [], "total": 0})
    same_method = before.method == after.method
    same_version = before.method_version == after.method_version
    same_unit = before.unit == after.unit
    same_test = same_method and same_version and same_unit

    def renamed(side: Any) -> Any:
        # A comparison's sides are groups, or the levels compared within one.
        return level_name(side) if group_name(side) == side else group_name(side)

    before, after = _peaks_by_place(before, after, renamed)

    def key(fact: Fact, *, old: bool) -> tuple[Any, ...]:
        group, other, level = fact.group, fact.other, fact.level
        if old:
            group, other = renamed(group), renamed(other)
            level = group_name(level) if level_name(level) == level else level_name(level)
        return fact.kind, fact.name, group, other, level

    new = {key(fact, old=False): fact for fact in after.facts}
    old = {}
    for fact in before.facts:
        row = kind, name, group, other, level = key(fact, old=True)
        turned = kind, name, other, group, level
        if other is not None and row not in new and turned in new:
            # Sides follow the order of their names, which a new name can change.
            row, fact = turned, _turned(fact)
        old[row] = fact
    cut = before.total > len(before.facts) or after.total > len(after.facts)
    rows = []
    for row in dict.fromkeys([*new, *old]):
        kind, name, group, other, level = row
        was, now = old.get(row), new.get(row)
        if cut and old and kind == "summary" and (was is None or now is None):
            continue  # The other side may be among the facts left out.
        comparable = same_test if kind in OF_THE_TEST else same_unit or kind != "n"
        rows.append(
            {
                "kind": kind,
                "name": name,
                "group": group,
                "other": other,
                "level": level,
                "before": None if was is None else _numbers(was),
                "after": None if now is None else _numbers(now),
                "change": _change(was, now) if was and now and comparable else None,
            }
        )
    return {
        "before": _header(before),
        "after": _header(after),
        "methodChanged": not same_method,
        "versionChanged": same_method and not same_version,
        "unitChanged": not same_unit,
        "rows": rows,
        "total": max(before.total, after.total) if cut else len(rows),
    }


def _peaks_by_place(
    before: ResultFacts, after: ResultFacts, renamed: Callable[[Any], Any]
) -> tuple[ResultFacts, ResultFacts]:
    """Both results with each fitted peak named by its place instead of its number.

    One more peak on the left gives all others a new number. The two that stand nearest are the
    same peak of the same curve when they are no further apart than the narrower of them is wide.
    """

    def peaks(side: ResultFacts) -> dict[Any, dict[str, float]]:
        found: dict[Any, dict[str, float]] = {}
        for fact in side.facts:
            if fact.kind == "fit" and fact.level is not None:
                found.setdefault((fact.group, fact.level), {})[fact.name] = fact.value
        # The facts of a large result end somewhere, and may do so within a peak.
        return {at: peak for at, peak in found.items() if {"centre", "width"} <= peak.keys()}

    def placed(side: ResultFacts, places: dict[Any, float]) -> ResultFacts:
        facts = [
            fact.model_copy(update={"level": places[fact.group, fact.level]})
            if fact.kind == "fit" and (fact.group, fact.level) in places
            else fact
            for fact in side.facts
        ]
        return side.model_copy(update={"facts": facts})

    was, now = peaks(before), peaks(after)
    old_places = {at: peak["centre"] for at, peak in was.items()}
    new_places = {at: peak["centre"] for at, peak in now.items()}
    of_curve: dict[Any, list[Any]] = {}
    for new in now:
        of_curve.setdefault(new[0], []).append(new)
    apart = [
        (abs(old_places[old] - new_places[new]), old, new)
        for old in was
        for new in of_curve.get(renamed(old[0]), [])
        if abs(old_places[old] - new_places[new]) <= min(was[old]["width"], now[new]["width"])
    ]
    paired: dict[Any, Any] = {}
    for _, old, new in sorted(apart, key=lambda each: each[0]):
        if old not in paired and new not in paired.values():
            paired[old] = new
    places = {old: new_places[paired[old]] if old in paired else old_places[old] for old in was}
    return placed(before, places), placed(after, new_places)


def _turned(fact: Fact) -> Fact:
    """The same comparison with its sides exchanged: a difference changes its sign."""
    turned = fact.model_copy(update={"group": fact.other, "other": fact.group})
    if fact.kind == "estimate":
        turned.value = -fact.value
        turned.lower = None if fact.upper is None else -fact.upper
        turned.upper = None if fact.lower is None else -fact.lower
    return turned


def _change(before: Fact, after: Fact) -> float:
    # The same numbers added in another order differ in their last digits.
    if math.isclose(before.value, after.value, rel_tol=1e-12):
        return 0.0
    return after.value - before.value


def _numbers(fact: Fact) -> dict[str, float | None]:
    return {"value": fact.value, "lower": fact.lower, "upper": fact.upper}


def _header(facts: ResultFacts) -> dict[str, Any]:
    return {
        "method": facts.method,
        "methodVersion": facts.method_version,
        "unit": facts.unit,
    }
