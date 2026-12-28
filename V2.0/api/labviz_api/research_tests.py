"""A chart's statistical test: the units it reads, and the analysis stored with the result (P13).

The test reads the values the chart's summary reads (`summary_values`): one per unit, the mean of
declared technical repeats. Two groups compare the first named minus the second; paired readings
compare the second time minus the first, as the paired chart draws them. Several groups enter
their test in the chart's `comparison_order` whatever order it draws them in, so another order
changes no estimate, sign or p; only the lists of the results follow it. Two factors are the
chart's groups by factor B. Repeated measures follow each unit of a group over the levels of the
repeated factor: factor B when the revision maps it, otherwise x. A unit is known within its group,
as the summary knows it. Association reads each unit's x against its value. Shapiro-Wilk and
Brown-Forsythe are stored beside the tests they concern (`assumptions`), never used to choose.
The stored analysis has the shape of research-v1's `Analysis`: method and version, parameters,
seed, unit, the design, the input and excluded observations, the counts, and the method's
numbers.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from itertools import combinations
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn, cast

from pydantic import Field

from .dates import date_text
from .engine.layers import LAYERS
from .engine.layers.xy import X_POOLING_FAMILIES
from .engine.stats.auc import InternalTimeGap, UnitArea, comparable_areas
from .engine.stats.methods import METHODS, Inputs, MethodKey
from .engine.stats.methods.adjust import level_pairs
from .engine.stats.methods.assumptions import checks
from .engine.stats.methods.base import WITHIN_GROUPS, Adjustment, Comparisons, Level
from .engine.stats.units import counted_repeats
from .refusals import PreparationError
from .research_contract import ResearchModel

if TYPE_CHECKING:
    from .engine.layers.base import Groups, Result


class TestSpec(ResearchModel):
    method: MethodKey
    unit: Literal["observation", "sample", "experimental_unit"] = "experimental_unit"
    #: Two groups: the first minus the second. One sample or paired: the group, when there are
    #: several.
    groups: list[str | None] = Field(default_factory=list, max_length=2)
    alternative: Literal["two-sided", "less", "greater"] = "two-sided"
    #: The value a single sample is compared with.
    mu: float = Field(default=0.0, allow_inf_nan=False)
    confidence: float = Field(default=0.95, ge=0.5, le=0.999)
    #: Several groups, two factors, repeated measures: the comparisons that follow the test, the
    #: control (Dunnett; the first group unless named) and the adjustment of the comparisons that
    #: are adjusted together (Dunn's, and those after two factors or repeated measures).
    comparisons: Comparisons = "none"
    control: str | None = None
    adjustment: Adjustment = "holm"


#: Every pair of 45 levels in one group; more are no longer a table that is read.
MAX_LEVEL_COMPARISONS = 1000
#: The order of text levels of factor B: natural, or the levels named in their order (the others
#: follow in natural order).
LevelOrder = Literal["natural"] | Annotated[list[str], Field(max_length=100)]
#: The order of the groups: as the table has them, or the groups named in their order (the others
#: follow as in the table).
GroupOrder = Literal["table"] | Annotated[list[str], Field(max_length=100)]
#: The tests whose groups are compared with each other, so their order gives differences a sign.
BETWEEN_GROUPS = {"two_groups", "groups", "two_factor", "repeated"}
#: Those that compare every group of the chart.
EVERY_GROUP = BETWEEN_GROUPS - {"two_groups"}


def check_kind(test: TestSpec, kind: str) -> None:
    method = METHODS[test.method]
    if method.family == "contingency":
        raise PreparationError("contingency-count-table", "This test needs a count table.")
    if method.family == "survival":
        raise PreparationError("survival-table", "This method needs a survival table.")
    # The kind that draws paired readings is the one whose x axis is the two times.
    if (method.family == "paired_readings") != (LAYERS[kind].x_axis == "pairTimes"):
        raise PreparationError(
            "stats-method-kind",
            "Paired tests need a paired chart, and group tests a chart of groups.",
        )
    if test.comparisons not in method.follow_ups:
        raise PreparationError(
            "stats-follow-up", "These comparisons do not follow this test; choose another."
        )
    # Only these read a direction; the others (and their comparisons, but Dunnett's) are two-sided.
    sided = {"one_sample", "two_groups", "paired_readings", "association"}
    if (
        test.alternative != "two-sided"
        and method.family not in sided
        and test.comparisons != "dunnett"
    ):
        raise PreparationError("stats-two-sided-only", "This test is two-sided; choose two-sided.")
    if method.family == "repeated" and test.unit == "observation":
        raise PreparationError(
            "stats-repeated-unit",
            "Repeated measures follow units over time; choose units, not observations, as n.",
        )


def awaited_analysis(result: Result) -> dict[str, Any]:
    """What the chart's test will compare, before it is computed: which groups, and no result.

    A test that would not say which groups it compares is refused, as it is when it is computed.
    """
    levels = result.get("factorLevels", [])
    test = TestSpec.model_validate(result["spec"]["test"])
    labels = _compared(result, test)
    comparisons = test.comparisons
    pairs: list[tuple[Level, Level, Level]]
    if comparisons in WITHIN_GROUPS:
        steps = level_pairs(len(levels), comparisons)
        pairs = [(levels[i], levels[j], label) for label in labels for i, j in steps]
    elif comparisons == "per_time":
        pairs = [(*pair, level) for level in levels for pair in combinations(labels, 2)]
    elif comparisons == "dunnett":
        pairs = [(label, test.control, None) for label in labels if label != test.control]
    else:
        pairs = [(*pair, None) for pair in combinations(labels, 2)]
    rows = [{"groups": [one, other], "at": at, "p": 1.0} for one, other, at in pairs]
    return {
        "method": test.method,
        "parameters": test.model_dump(),
        "groups": [{"group": label} for label in labels],
        "result": {
            "p": 1.0,
            "comparisons": None if comparisons == "none" else {"method": comparisons, "rows": rows},
        },
    }


def _chosen(test: TestSpec, labels: list[str | None], needed: int) -> list[str | None]:
    if test.groups:
        unknown = [label for label in test.groups if label not in labels]
        # A pair of which the user has named one so far is still to be chosen.
        if unknown and unknown[0] is not None:
            raise PreparationError(
                "stats-unknown-group",
                f"{unknown[0]} is not a group of this chart.",
                group=str(unknown[0]),
            )
        if unknown or len(test.groups) != needed or len(set(test.groups)) != needed:
            raise PreparationError(
                "stats-choose-groups", f"Choose {needed} different groups for this test."
            )
        return list(test.groups)
    if len(labels) == 1 < needed:
        raise PreparationError("stats-needs-groups", "This test needs two groups in the chart.")
    if len(labels) != needed:
        raise PreparationError("stats-choose-groups", f"Choose {needed} groups for this test.")
    return labels


def _compared(result: Result, test: TestSpec) -> list[str | None]:
    """The groups the test compares, in the order it compares them."""
    family = METHODS[test.method].family
    if family == "paired_readings":
        return _chosen(test, list(dict.fromkeys(pair["group"] for pair in result["pairs"])), 1)
    labels = result["spec"].get("comparisonOrder") or [g["label"] for g in result["groups"]]
    if family not in EVERY_GROUP:
        return _chosen(test, labels, 2 if family == "two_groups" else 1)
    # These compare every group of the chart; a filter makes a subset.
    if test.groups:
        raise PreparationError(
            "stats-choose-groups", "This test compares every group of the chart."
        )
    if len(labels) < (1 if family == "repeated" else 2):
        raise PreparationError(
            "stats-needs-groups", "This test needs at least two groups in the chart."
        )
    if test.control is not None and test.control not in labels:
        raise PreparationError(
            "stats-unknown-group",
            f"{test.control} is not a group of this chart.",
            group=test.control,
        )
    return labels


def _counts(items: list[dict[str, Any]]) -> dict[str, int | None]:
    units = {item["experimentalUnit"] for item in items}
    samples = {item["sampleId"] for item in items if item["sampleId"] is not None}
    return {
        "independentUnitCount": None if None in units else len(units),
        "sampleCount": len(samples),
        "observationCount": len(items),
    }


def analysis_inputs(
    result: Result, items: list[dict[str, Any]], group_counts: list[dict[str, Any]]
) -> dict[str, Any]:
    labels = {entry["group"] for entry in group_counts}
    return {
        "groups": group_counts,
        "inputObservationIds": sorted({item["id"] for item in items}),
        "excluded": [
            {"observationId": item["id"], "reason": item["exclusionReason"]}
            for item in result["excluded"]
            if item["group"] in labels
        ],
        **_counts(items),
    }


def _enough(method: str, label: str | None, n: int) -> None:
    minimum = METHODS[method].minimum
    if n < minimum:
        raise PreparationError(
            "stats-too-few",
            f"{label}: {n} values; this test needs at least {minimum}.",
            group=str(label),
            n=n,
            minimum=minimum,
        )


def _empty_cell(label: str | None, level: Level) -> NoReturn:
    raise PreparationError(
        "stats-empty-cell",
        f"{label} has no values at {level}; every combination needs values.",
        group=str(label),
        level=str(level),
    )


#: A number in a label, with its sign where the minus is one ("Day -3", not "Day-3" or "0-24 h").
#: Thousands may be set off by commas and a power of ten written as "1e-9".
NUMBER = re.compile(
    r"((?:(?<![^\s(])[-−])?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:[eE][-+−]?\d+)?)"
)


def _natural(level: Level) -> tuple[list[str | float], str]:
    """Text between numbers as text, the numbers as numbers: "Day 7" before "Day 14"."""
    parts = NUMBER.split(str(level))
    return [
        float(part.replace("−", "-").replace(",", "")) if i % 2 else part
        for i, part in enumerate(parts)
    ], str(level)


def _ordered(levels: set[Level], order: LevelOrder | None) -> list[Level]:
    """Levels in numeric order when every one is a number (times, doses), else as `order` says.

    None is V2.5's order, as text, which charts saved without an order keep.
    """
    if isinstance(order, list):
        place = {level: i for i, level in enumerate(order)}
        rest = _ordered(levels - place.keys(), "natural")
        return [*sorted(levels & place.keys(), key=lambda level: place[str(level)]), *rest]

    def number(level: Level) -> float | None:
        try:
            value = float(level)  # type: ignore[arg-type]
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    numbers = [number(level) for level in levels]
    if None not in numbers:
        pairs = sorted(zip(numbers, levels, strict=True), key=lambda pair: (pair[0], str(pair[1])))
        return [level for _, level in pairs]
    return sorted(levels, key=_natural if order == "natural" else str)


def with_comparison(test: TestSpec, order: list[str | None]) -> TestSpec:
    """The test naming what it left to the data: its two groups, or its control."""
    if METHODS[test.method].family == "two_groups" and not test.groups and len(order) == 2:
        return test.model_copy(update={"groups": order})
    if test.comparisons == "dunnett" and test.control is None:
        return test.model_copy(update={"control": next((g for g in order if g is not None), None)})
    return test


def _listed(
    numbers: dict[str, Any], by_group: list[list[dict[str, Any]]], drawn: list[str | None]
) -> None:
    """List groups and comparisons as the chart draws the groups; no number changes."""
    place = {label: i for i, label in enumerate(drawn)}
    for entries in by_group:
        entries.sort(key=lambda entry: place[entry["group"]])
    if not (comparisons := numbers.get("comparisons")):
        return
    rows = comparisons["rows"]
    if comparisons["method"] in WITHIN_GROUPS:
        rows.sort(key=lambda row: place[row["at"]])
        return
    levels = {level: i for i, level in enumerate(dict.fromkeys(row.get("at") for row in rows))}
    rows.sort(key=lambda row: (levels[row.get("at")], sorted(place[g] for g in row["groups"])))


def _levels(items: list[dict[str, Any]], field: str, order: LevelOrder | None) -> list[Level]:
    found = {item.get(field) for item in items}
    if None in found or len(found) < 2:
        raise PreparationError(
            "stats-needs-factor",
            "This test needs a factor B or x level on every value, with at least two levels.",
        )
    return _ordered(found, order)


def _cells(
    test: TestSpec,
    groups: Groups,
    chosen: list[str | None],
    summary_values: Any,
    order: LevelOrder | None,
) -> tuple[list[list[float]], list[tuple[str | None, Level]], list[Level]]:
    """Two factors: the unit values of each group at each factor-B level; none may be empty."""
    levels = _levels([item for label in chosen for item in groups[label]], "factorB", order)
    samples, cells = [], []
    for label in chosen:
        for level in levels:
            members = [item for item in groups[label] if item.get("factorB") == level]
            if not members:
                _empty_cell(label, level)
            samples.append(summary_values(members, test.unit))
            cells.append((label, level))
    return samples, cells, levels


def _pairs(
    test: TestSpec, items: list[dict[str, Any]], summary_values: Any
) -> tuple[list[float], list[float]]:
    """Association: each unit's x (one per unit) and its value."""
    if any(item.get("xValue") is None for item in items):
        raise PreparationError(
            "stats-needs-factor",
            "This test needs a factor B or x level on every value, with at least two levels.",
        )
    if test.unit == "observation":
        return [item["xValue"] for item in items], [float(item["value"]) for item in items]
    key = "sampleId" if test.unit == "sample" else "experimentalUnit"
    units: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if item[key] is None:
            raise PreparationError(
                "chart-unknown-summary-unit", "Declare all selected summary-unit identities."
            )
        units[item[key]].append(item)
    x, y = [], []
    for members in units.values():
        if len({item["xValue"] for item in members}) != 1:
            raise PreparationError(
                "chart-ambiguous-repeat",
                "Filter to one time/measurement or declare unique technical repeats.",
            )
        x.append(members[0]["xValue"])
        y.extend(summary_values(members, test.unit))
    return x, y


def _subjects(
    test: TestSpec,
    groups: Groups,
    chosen: list[str | None],
    summary_values: Any,
    order: LevelOrder | None,
    dates: bool,
) -> tuple[list[list[float]], list[str | None], list[Level], str]:
    """Repeated measures: each unit's value at every level, the units of each group in turn.

    A level at which a unit was not read is NaN; a group read by nobody at a level is refused.
    """
    items = [item for label in chosen for item in groups[label]]
    field = "factorB" if any(item.get("factorB") is not None for item in items) else "xValue"
    dates = dates and field == "xValue"
    levels = _levels(items, field, order)
    key = "sampleId" if test.unit == "sample" else "experimentalUnit"
    readings, members = [], []
    for label in chosen:
        units: dict[Any, dict[Level, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for item in groups[label]:
            if item[key] is None:
                raise PreparationError(
                    "chart-unknown-summary-unit", "Declare all selected summary-unit identities."
                )
            units[item[key]][item[field]].append(item)
        _enough(test.method, label, len(units))
        for unit in sorted(units, key=str):
            values = []
            for level in levels:
                if level not in units[unit]:
                    values.append(math.nan)
                    continue
                (value,) = summary_values(units[unit][level], test.unit)
                values.append(value)
            readings.append(values)
            members.append(label)
        for k, level in enumerate(levels):
            if all(math.isnan(values[k]) for values in readings[-len(units) :]):
                _empty_cell(label, date_text(cast(float, level)) if dates else level)
    if dates:
        # Told as dates from here on: in tables, comparisons and the methods.
        levels = [date_text(cast(float, level)) for level in levels]
    return readings, members, levels, field


def run_test(
    result: Result,
    groups: Groups,
    test: TestSpec,
    summary_values: Any,
    *,
    areas: list[UnitArea] | None = None,
) -> dict[str, Any]:
    """The analysis of a computed chart result; `summary_values` gives one value per unit."""
    method = METHODS[test.method]
    order = result["spec"].get("levelOrder")

    def inputs_of(x: list[float], y: list[float] | None, **groups: Any) -> Inputs:
        return Inputs(
            x,
            y,
            mu=test.mu,
            alternative=test.alternative,
            confidence=test.confidence,
            comparisons=test.comparisons,
            control=test.control,
            adjustment=test.adjustment,
            **groups,
        )

    repeats: dict[str, int] | None = None
    auc_gaps: list[InternalTimeGap] = []
    chosen = _compared(result, test)
    # Which observation fields are the factors, for a design of more than one.
    design: dict[str, Any] | None = None
    # The samples the assumption checks read, their names, and whether they are independent.
    checked_samples: list[list[float]] = []
    names: list[dict[str, Any]] = []
    independent = True
    if method.family == "paired_readings":
        (label,) = chosen
        pairs = [pair for pair in result["pairs"] if pair["group"] == label]
        _enough(test.method, label, len(pairs))
        inputs = inputs_of([pair["second"] for pair in pairs], [pair["first"] for pair in pairs])
        ids = {pair["firstId"] for pair in pairs} | {pair["secondId"] for pair in pairs}
        items = [
            point["observation"] for point in result["points"] if point["observation"]["id"] in ids
        ]
        group_counts: list[dict[str, Any]] = [{"group": label, "n": len(pairs)}]
        unit = "sample"
        # Pairs of samples that share an experimental unit are not independent: say how many units.
        first_ids = {pair["firstId"] for pair in pairs}
        repeats = counted_repeats([item for item in items if item["id"] in first_ids], len(pairs))
        checked_samples, names = [[pair["delta"] for pair in pairs]], [{"group": label}]
        independent = False
    else:
        items = [item for label in chosen for item in groups[label]]
        if (
            areas is None
            and LAYERS[result["spec"]["kind"]].x_axis == "numeric"
            and method.family in X_POOLING_FAMILIES
            and len({item["xValue"] for item in items}) > 1
        ):
            raise PreparationError(
                "stats-xy-pooling",
                "This test pools multiple X values. Use AUC, filter to one X value, "
                "or choose a test that accounts for X.",
            )
        if method.family == "two_factor":
            samples, cells, levels = _cells(test, groups, chosen, summary_values, order)
            inputs = inputs_of(
                [],
                None,
                samples=tuple(samples),
                labels=tuple(label for label, _ in cells),
                factor_b=tuple(level for _, level in cells),
            )
            group_counts = [
                {"group": label, "level": level, "n": len(values)}
                for (label, level), values in zip(cells, samples, strict=True)
            ]
            design = {"between": ["group", "factorB"], "within": None}
            if sum(len(values) for values in samples) <= len(samples):
                raise PreparationError(
                    "stats-no-replicates",
                    "Each combination has one value; the error needs more values than cells.",
                )
            checked_samples = samples
            names = [{"group": label, "level": level} for label, level in cells]
        elif method.family == "repeated":
            readings, members, levels, field = _subjects(
                test, groups, chosen, summary_values, order, result.get("xKind") == "date"
            )
            if test.comparisons == "per_time" and len(chosen) < 2:
                raise PreparationError(
                    "stats-follow-up", "These comparisons do not follow this test; choose another."
                )
            if test.comparisons in WITHIN_GROUPS:
                count = len(chosen) * len(level_pairs(len(levels), test.comparisons))
                if count > MAX_LEVEL_COMPARISONS:
                    raise PreparationError(
                        "stats-many-comparisons",
                        f"This would make {count} comparisons; at most {MAX_LEVEL_COMPARISONS}. "
                        "Compare each level with the first, or filter the levels.",
                        n=count,
                        limit=MAX_LEVEL_COMPARISONS,
                    )
            inputs = inputs_of(
                [], None, samples=tuple(readings), labels=tuple(members), times=tuple(levels)
            )
            # The repeated-measures ANOVA needs every reading; without some, the mixed model is the
            # same design, and fits complete readings too.
            if any(math.isnan(value) for values in readings for value in values):
                method = METHODS["mixed_model"]
            group_counts = [{"group": label, "n": members.count(label)} for label in chosen]
            design = {"between": ["group"], "within": field}
        elif method.family == "association":
            x, y = _pairs(test, items, summary_values)
            _enough(test.method, chosen[0], len(x))
            inputs = inputs_of(x, y)
            group_counts = [{"group": chosen[0], "n": len(x)}]
        else:
            samples = []
            by_group = None
            if areas is not None:
                by_group, auc_gaps = comparable_areas(areas, chosen)
            for label in chosen:
                values = (
                    by_group[label]
                    if by_group is not None
                    else summary_values(groups[label], test.unit)
                )
                _enough(test.method, label, len(values))
                samples.append(values)
            if method.family == "groups":
                inputs = inputs_of([], None, samples=tuple(samples), labels=tuple(chosen))
            else:
                inputs = inputs_of(samples[0], samples[1] if len(samples) == 2 else None)
            group_counts = [
                {"group": label, "n": len(values)}
                for label, values in zip(chosen, samples, strict=True)
            ]
            checked_samples, names = samples, [{"group": label} for label in chosen]
        unit = test.unit
        if method.family != "repeated" and areas is None:
            repeats = counted_repeats(items, sum(row["n"] for row in group_counts))
    try:
        numbers = method.compute(inputs)
    except PreparationError:
        raise  # a method's own refusal (a perfect correlation) keeps its code
    except (ArithmeticError, ValueError) as exc:
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        ) from exc
    checked = [] if numbers["statistic"] is None else [numbers["statistic"]["value"], numbers["p"]]
    if numbers["estimate"] is not None:
        checked.append(numbers["estimate"]["value"])
    for effect in numbers.get("effects") or []:
        checked += [effect["statistic"]["value"], effect["p"]]
    if not all(math.isfinite(value) for value in checked):
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        )
    assumptions = checks(checked_samples, names, independent) if checked_samples else None
    if result["spec"].get("comparisonOrder") and method.family in EVERY_GROUP:
        # The lists follow the order drawn, where the spec holds another to compare in.
        normality = assumptions["normality"] if assumptions else []
        drawn = [group["label"] for group in result["groups"]]
        _listed(numbers, [group_counts, normality], drawn)
    return {
        "method": method.key,
        "methodVersion": method.version_after(test.comparisons),
        "parameters": {
            **test.model_dump(),
            **({"auc": result["auc"]["parameters"]} if areas is not None else {}),
        },
        # Nothing is random. Up to 2.6 Dunnett's integration was, and stored its seed here.
        "seed": 0,
        "analysisUnit": unit,
        "design": design,
        **analysis_inputs(result, items, group_counts),
        "repeats": repeats,
        "result": numbers,
        "assumptions": assumptions,
        **({"inputTransform": "signed-trapezoidal-auc"} if areas is not None else {}),
        **({"aucTime": "days"} if areas is not None and result.get("xKind") == "date" else {}),
        **({"aucMissingInternalTimes": auc_gaps} if auc_gaps else {}),
    }
