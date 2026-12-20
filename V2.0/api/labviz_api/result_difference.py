"""What a chart's stored result states, as short facts, and how two results differ.

A template keeps these facts beside it, to show what new data changed. They are display data:
nothing is ever drawn or computed from them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import Field

from .research_contract import ResearchModel

#: A result with more rows than this keeps the first ones; the view says how many there were.
MAX_FACTS = 400

Number = Annotated[float, Field(allow_inf_nan=False)]
Name = Annotated[str, Field(max_length=300)]


class Fact(ResearchModel):
    """One number: `name` says which, `group`, `level` and `other` what it belongs to."""

    kind: Literal["n", "summary", "statistic", "estimate", "p", "fit"]
    name: Name
    group: Name | None = None
    other: Name | None = None
    level: Name | float | None = None
    value: Number
    lower: Number | None = None
    upper: Number | None = None


class ResultFacts(ResearchModel):
    method: Name | None = None
    method_version: Name | None = None
    #: What n counts: observations, samples or experimental units.
    unit: Name | None = None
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
    if analysis:
        facts += _analysis_facts(analysis)
    else:
        facts += [
            Fact(kind="n", name="n", group=group["label"], value=group["observations"])
            for group in result["groups"]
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
            at: dict[str, Any] = {"kind": "summary", "group": group["label"], "level": point["x"]}
            # How many readings this mean has; its unit is the chart's, not the test's.
            facts.append(Fact(name="n", value=point["summaryN"], **at))
            if point["summary"] is not None:
                lower, upper = point["interval"] or (None, None)
                facts.append(
                    Fact(name=summary, value=point["summary"], lower=lower, upper=upper, **at)
                )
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
    return ResultFacts(
        method=analysis["method"] if analysis else None,
        method_version=analysis["methodVersion"] if analysis else None,
        unit=analysis["analysisUnit"] if analysis else "observation",
        facts=facts[:MAX_FACTS],
        total=len(facts),
    )


def difference(
    before: ResultFacts,
    after: ResultFacts,
    group_name: Callable[[Any], Any] = lambda name: name,
    level_name: Callable[[Any], Any] = lambda name: name,
) -> dict[str, Any]:
    """The two results row by row. The names say what the new data calls an old group or level.

    A row's `change` is the new value minus the old, and absent where the two are not the same
    quantity: another method, another version of it, or another analysis unit.
    """
    same_method = before.method == after.method
    same_version = before.method_version == after.method_version
    same_unit = before.unit == after.unit
    same_test = same_method and same_version and same_unit

    def renamed(side: Any) -> Any:
        # A comparison's sides are groups, or the levels compared within one.
        return level_name(side) if group_name(side) == side else group_name(side)

    def key(fact: Fact, *, old: bool) -> tuple[Any, ...]:
        group, other, level = fact.group, fact.other, fact.level
        if old:
            group, other = renamed(group), renamed(other)
            level = group_name(level) if level_name(level) == level else level_name(level)
        return fact.kind, fact.name, group, other, level

    old = {key(fact, old=True): fact for fact in before.facts}
    new = {key(fact, old=False): fact for fact in after.facts}
    rows = []
    for row in dict.fromkeys([*new, *old]):
        kind, name, group, other, level = row
        was, now = old.get(row), new.get(row)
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
    }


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
        "total": facts.total,
    }
