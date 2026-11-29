"""A chart's statistical test: the units it reads, and the analysis stored with the result (P13).

The test reads the values the chart's summary reads (`summary_values`): one per unit, the mean of
declared technical repeats. Two groups compare the first named minus the second; paired readings
compare the second time minus the first, as the paired chart draws them. The stored analysis has
the shape of research-v1's `Analysis`: method and version, parameters, seed, unit, the input and
excluded observations, the counts, and the method's numbers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from .engine.layers import LAYERS
from .engine.stats.methods import METHODS, Inputs, MethodKey
from .engine.stats.methods.base import Adjustment, Comparisons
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
    #: Several groups: the comparisons that follow the test, the control (Dunnett; the first group
    #: unless named) and the adjustment of Dunn's comparisons.
    comparisons: Comparisons = "none"
    control: str | None = None
    adjustment: Adjustment = "holm"


#: Dunnett's integration is randomized: a fixed seed makes its result repeat.
DUNNETT_SEED = 20261129


def check_kind(test: TestSpec, kind: str) -> None:
    method = METHODS[test.method]
    # The kind that draws paired readings is the one whose x axis is the two times.
    if (method.family == "paired") != (LAYERS[kind].x_axis == "pairTimes"):
        raise PreparationError(
            "stats-method-kind",
            "Paired tests need a paired chart, and group tests a chart of groups.",
        )
    if test.comparisons not in method.follow_ups:
        raise PreparationError(
            "stats-follow-up", "These comparisons do not follow this test; choose another."
        )


def _chosen(test: TestSpec, labels: list[str | None], needed: int) -> list[str | None]:
    if test.groups:
        unknown = [label for label in test.groups if label not in labels]
        if unknown:
            raise PreparationError(
                "stats-unknown-group",
                f"{unknown[0]} is not a group of this chart.",
                group=str(unknown[0]),
            )
        if len(test.groups) != needed or len(set(test.groups)) != needed:
            raise PreparationError(
                "stats-choose-groups", f"Choose {needed} different groups for this test."
            )
        return list(test.groups)
    if len(labels) != needed:
        raise PreparationError("stats-choose-groups", f"Choose {needed} groups for this test.")
    return labels


def _counts(items: list[dict[str, Any]]) -> dict[str, int | None]:
    units = {item["experimentalUnit"] for item in items}
    samples = {item["sampleId"] for item in items if item["sampleId"] is not None}
    return {
        "independentUnitCount": None if None in units else len(units),
        "sampleCount": len(samples),
        "observationCount": len(items),
    }


def _enough(method: str, label: str | None, values: list[float]) -> None:
    minimum = METHODS[method].minimum
    if len(values) < minimum:
        raise PreparationError(
            "stats-too-few",
            f"{label}: {len(values)} values; this test needs at least {minimum}.",
            group=str(label),
            n=len(values),
            minimum=minimum,
        )


def run_test(
    result: Result,
    groups: Groups,
    test: TestSpec,
    summary_values: Any,
) -> dict[str, Any]:
    """The analysis of a computed chart result; `summary_values` gives one value per unit."""
    method = METHODS[test.method]

    seed = DUNNETT_SEED if test.comparisons == "dunnett" else 0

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
            seed=seed,
            **groups,
        )

    # Repeats analysed as n: the observations and the units they come from.
    repeats: dict[str, int] | None = None
    if method.family == "paired":
        labels = list(dict.fromkeys(pair["group"] for pair in result["pairs"]))
        (label,) = _chosen(test, labels, 1) if len(labels) != 1 or test.groups else labels
        pairs = [pair for pair in result["pairs"] if pair["group"] == label]
        _enough(test.method, label, [pair["delta"] for pair in pairs])
        inputs = inputs_of([pair["second"] for pair in pairs], [pair["first"] for pair in pairs])
        ids = {pair["firstId"] for pair in pairs} | {pair["secondId"] for pair in pairs}
        items = [
            point["observation"] for point in result["points"] if point["observation"]["id"] in ids
        ]
        group_counts = [{"group": label, "n": len(pairs)}]
        unit = "sample"
    else:
        labels = [group["label"] for group in result["groups"]]
        if method.family == "groups":
            # Several groups are every group of the chart; a filter makes a subset.
            if test.groups or len(labels) < 2:
                raise PreparationError(
                    "stats-choose-groups", "This test compares every group of the chart."
                )
            if test.control is not None and test.control not in labels:
                raise PreparationError(
                    "stats-unknown-group",
                    f"{test.control} is not a group of this chart.",
                    group=test.control,
                )
            chosen = labels
        else:
            chosen = _chosen(test, labels, 1 if method.family == "one_sample" else 2)
        samples = []
        for label in chosen:
            values = summary_values(groups[label], test.unit)
            _enough(test.method, label, values)
            samples.append(values)
        if method.family == "groups":
            inputs = inputs_of([], None, samples=tuple(samples), labels=tuple(chosen))
        else:
            inputs = inputs_of(samples[0], samples[1] if len(samples) == 2 else None)
        items = [item for label in chosen for item in groups[label]]
        group_counts = [
            {"group": label, "n": len(values)}
            for label, values in zip(chosen, samples, strict=True)
        ]
        unit = test.unit
        if unit == "observation":
            units = {item["experimentalUnit"] for item in items}
            if None not in units and len(units) < len(items):
                repeats = {"observations": len(items), "units": len(units)}
    try:
        numbers = method.compute(inputs)
    except (ArithmeticError, ValueError) as exc:
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        ) from exc
    checked = [numbers["statistic"]["value"], numbers["p"]]
    if numbers["estimate"] is not None:
        checked.append(numbers["estimate"]["value"])
    if not all(math.isfinite(value) for value in checked):
        raise PreparationError(
            "stats-zero-variance", "The values do not vary; this test cannot be computed."
        )
    included = {item["id"] for item in items}
    return {
        "method": method.key,
        "methodVersion": method.version,
        "parameters": test.model_dump(),
        "seed": seed,
        "analysisUnit": unit,
        "groups": group_counts,
        "inputObservationIds": sorted(included),
        "excluded": [
            {"observationId": item["id"], "reason": item["exclusionReason"]}
            for item in result["excluded"]
            if item["group"] in {count["group"] for count in group_counts}
        ],
        **_counts(items),
        "repeats": repeats,
        "result": numbers,
    }
