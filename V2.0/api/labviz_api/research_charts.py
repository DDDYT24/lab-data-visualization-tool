"""Versioned, renderer-neutral scientific chart results; no renderer recomputes statistics."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator
from pydantic_core import to_json

from .cancellation import checkpoint
from .engine.fit import peaks as fitting
from .engine.fit.lines import LINE_MODELS, Band, LineModel
from .engine.fit.nonlinear import LOGISTIC, Model
from .engine.fit.regression import regression_line
from .engine.layers import LAYERS, LayerKind
from .engine.levels import ordered_levels, table_levels
from .engine.stats import SummaryChoice
from .engine.stats.auc import Baseline, missing_internal_times, unit_areas
from .engine.stats.fit_comparison import UNIT_METHOD
from .engine.stats.methods import METHODS
from .engine.stats.normalise import normalise
from .engine.stats.summaries import SD_MINIMUM
from .engine.stats.units import are_means, summarize, summary_values
from .plan_notes import MarksShown, marks_left_out, widest_marks
from .refusals import PreparationError, RefusalCode
from .research_contract import ResearchModel
from .research_preparation import UNSPECIFIED_UNIT, paired_table, table_groups
from .research_strip import JITTER, JitterMethod, StripSpec, build_strip
from .research_styles import COLORS, NEW_PALETTE, PaletteName, category_style, palette_styles
from .research_tests import (
    BETWEEN_GROUPS,
    GroupOrder,
    LevelOrder,
    TestSpec,
    _pairs,
    analysis_inputs,
    check_kind,
    run_test,
    with_comparison,
)

MAX_GROUPS = 100
MAX_VALUE_TITLE = 160
SummaryUnit = Literal["observation", "sample", "experimental_unit"]
# The spec fields that only some kinds take.
KIND_OPTIONS = sorted({option for layer in LAYERS.values() for option in layer.options})


class CategoryStyle(ResearchModel):
    group: str | None
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    marker: Literal["o", "s", "^", "D", "v"] = "o"


class Normalisation(ResearchModel):
    #: The group every value is divided by (its batch's mean when batches are declared).
    control: str = Field(min_length=1, max_length=160)
    scale: Literal["fold", "percent"] = "fold"


class Condition(ResearchModel):
    label: str = Field(min_length=1, max_length=80)
    #: The groups that had it.
    groups: list[str | None] = Field(default_factory=list, max_length=MAX_GROUPS)


class ConditionTable(ResearchModel):
    """The plus and minus table under a category axis, for the groups it was filled in for."""

    groups: list[str | None] = Field(max_length=MAX_GROUPS)
    rows: list[Condition] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check_groups(self) -> ConditionTable:
        if any(not set(row.groups) <= set(self.groups) for row in self.rows):
            raise ValueError("A condition names only groups of its table.")
        return self


class SignificanceMarks(ResearchModel):
    """Which comparisons of the chart's test have a bracket on the figure, and what it says."""

    #: `control`: those with the control group, or with the first level where levels are compared.
    #: Where the brackets would leave no room for the data, `all` draws those with the control,
    #: and these none.
    show: MarksShown = "all"
    #: The control, for a test that names none; the first of the groups as they are compared
    #: unless this is one of them.
    control: str | None = Field(default=None, max_length=160)
    label: Literal["p", "stars"] = "p"


class NonlinearFitSpec(ResearchModel):
    model: Literal[LineModel, Model]
    confidence: float = Field(default=0.95, ge=0.5, le=0.999)
    compare_ec50: bool = False
    #: Around the curve: where the mean lies at each x, or where one new value does.
    band: Band | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The equation and R² beside the name of each curve.
    equation: bool = Field(default=False, exclude_if=lambda value: not value)
    #: What each point weighs: 1 / error², where the table gives the errors of its means.
    weights: Literal["error"] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def check_line(self) -> NonlinearFitSpec:
        if (self.band or self.equation or self.weights) and self.model not in LINE_MODELS:
            raise ValueError(
                "Only straight lines, polynomials, logarithmic and power curves "
                "have a band, an equation or weights."
            )
        if self.weights and self.band == "prediction":
            raise ValueError("What a new value would weigh is not known, so it has no band.")
        return self


class AucSpec(ResearchModel):
    baseline: Baseline = "zero"
    value: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_baseline(self) -> AucSpec:
        if (self.value is not None) != (self.baseline == "value"):
            raise ValueError("A fixed AUC baseline needs a value; zero and first use no value.")
        return self


class PeakFitSpec(ResearchModel):
    shape: fitting.Shape = "pseudo_voigt"
    baseline: fitting.Baseline = "curve"
    #: Where a peak is fitted, on the x axis; absent, the peaks are found in the data.
    positions: list[Annotated[float, Field(allow_inf_nan=False)]] | None = Field(
        default=None, max_length=1000, exclude_if=lambda value: value is None
    )
    #: The part of the x axis that is fitted, with its ends; without one, all up to there.
    low: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    high: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_range(self) -> PeakFitSpec:
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError("The range of a fit begins before it ends.")
        return self


class BinSpec(ResearchModel):
    #: Of every bin, in the unit of the values; absent, it is chosen from the data.
    width: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    height: Literal["count", "percent"] = "count"


class HeatSpec(ResearchModel):
    #: What the colour of a cell tells: the mean of its values, or how two groups correlate over
    #: the levels of factor B.
    show: Literal["mean", "pearson", "spearman"] = "mean"


class OffsetSpec(ResearchModel):
    #: How much higher each curve is drawn than the one below it; without it a round step at
    #: which no curve touches the next.
    step: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    #: Peaks fitted to each curve by itself, their centres written over them; absent, none are.
    peak_fit: PeakFitSpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def check_peaks(self) -> OffsetSpec:
        if self.peak_fit is not None and self.peak_fit.positions is not None:
            raise ValueError("Places of peaks are chosen in a chart of one curve.")
        return self


class ScientificChartSpec(ResearchModel):
    schema_version: Literal[1] = 1
    point_rendering: Literal["auto", "vector", "raster"] = "auto"
    kind: LayerKind = "grouped_strip"
    title: str = Field(default="", max_length=160)
    locale: Literal["en", "zh"] = "en"
    jitter_seed: str = Field(default=JITTER["defaultSeed"], min_length=1, max_length=128)
    jitter_width: float = Field(default=JITTER["defaultWidth"], ge=0, le=JITTER["maxWidth"])
    #: How a point gets its place beside the others of its group: by its position in the table, so
    #: an edited value moves one point; charts without it place it by its ID, which every edit of
    #: the table changes.
    jitter_method: JitterMethod | None = Field(default=None, exclude_if=lambda value: value is None)
    show_points: bool = True
    summary: SummaryChoice = "none"
    summary_unit: SummaryUnit = "experimental_unit"
    pair_times: list[str] = Field(default_factory=list, max_length=2)
    bandwidth: float | None = Field(default=None, gt=0)
    density_scale: Literal["equal_width", "common_density"] = "equal_width"
    category_styles: list[CategoryStyle] = Field(default_factory=list, max_length=100)
    #: A statistical test of the chart's units; charts without one keep their results and hashes.
    test: TestSpec | None = None
    #: Values drawn and tested over a control's mean; charts without it keep their hashes.
    normalise: Normalisation | None = None
    fit: NonlinearFitSpec | None = None
    #: A line leads from mean to mean along a numeric x, as in charts from before 2.9.
    join_means: bool = Field(default=True, exclude_if=lambda value: value)
    auc: AucSpec | None = None
    #: The peaks of a spectrum; only a chart of peaks has them.
    peak_fit: PeakFitSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The bins of a histogram; no other kind has them.
    bins: BinSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What a heat map shows; no other kind has it.
    heat: HeatSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    #: How curves stand above each other; no other kind has it.
    offset: OffsetSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The order of factor B's text levels; charts without it keep V2.5's, as text.
    level_order: LevelOrder | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The order of the groups on the axis and in the legend, and of the lists of results; charts
    #: without it keep the order of the labels, as text.
    group_order: GroupOrder | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The groups in the order they are compared: a difference is the earlier minus the later, a
    #: ratio the earlier over the later. Stored with a comparison of groups when the chart has a
    #: `group_order`, from the table unless named, so drawing them in another order changes no sign.
    comparison_order: list[str | None] | None = Field(
        default=None, max_length=MAX_GROUPS, exclude_if=lambda value: value is None
    )
    #: The colours of the labels without a chosen style, by the order they are drawn in; charts
    #: without it take one of `COLORS` by the name of the label.
    palette: PaletteName | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What was measured, the y axis title, with the unit behind it; charts without it show the
    #: unit, or the name of the column where there is none.
    value_title: str | None = Field(
        default=None, max_length=MAX_VALUE_TITLE, exclude_if=lambda value: value is None
    )
    #: Where a composed figure, which leaves the footer out, names the kind of error bar; figures
    #: of charts without it do not name it.
    error_label: Literal["below_axis"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: What each group was given, drawn under the axis in place of the group names; charts without
    #: it keep their hashes.
    conditions: ConditionTable | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The brackets of the test on the chart's own figure; charts without it have none.
    marks: SignificanceMarks | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What stands under the name of a group: n of its units, or nothing; charts without it state
    #: observations and units.
    count_labels: Literal["n", "none"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The texts of a figure for a paper: no title unless one was given, and a line under the
    #: chart that says what it draws; charts without it keep the name of their kind as title.
    wording: Literal["plain"] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What the line under a chart tells beside that: the test as a whole, the comparisons without
    #: a bracket, how many values stand at one X; charts without it keep their hashes.
    notes: Literal["full"] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Drawn lying, with the groups from the top down and the values to the right; charts without
    #: it stand upright. It changes no number.
    orientation: Literal["horizontal"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Where the names of the colours stand: right of the plot, or nowhere; charts without it have
    #: them above.
    legend: Literal["right", "none"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: How much thicker than usual the lines are drawn, and how much larger the points.
    line_scale: float | None = Field(
        default=None, ge=0.25, le=4, exclude_if=lambda value: value is None
    )
    marker_scale: float | None = Field(
        default=None, ge=0.25, le=4, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_options(self) -> ScientificChartSpec:
        if len({item.group for item in self.category_styles}) != len(self.category_styles):
            raise ValueError("Category style keys must be unique.")
        for name in ("level_order", "group_order", "comparison_order"):
            order = getattr(self, name)
            if isinstance(order, list) and len(set(order)) != len(order):
                raise ValueError("An order names each level or group once.")
        layer = LAYERS[self.kind]
        if "peak_fit" in layer.options and self.peak_fit is None:
            # Written into the spec, so that a saved chart names what it was fitted with.
            self.peak_fit = PeakFitSpec()
        if "bins" in layer.options and self.bins is None:
            self.bins = BinSpec()
        if "heat" in layer.options and self.heat is None:
            self.heat = HeatSpec()
        if "offset" in layer.options and self.offset is None:
            self.offset = OffsetSpec()
        if not layer.points:
            self.show_points = False
        layer.check(self)
        if self.test is not None:
            check_kind(self.test, self.kind)
        if self.orientation is not None:
            if "orientation" not in layer.options:
                reject("chart-orientation-kind", "This chart kind can only be drawn vertically.")
            if self.conditions is not None:
                reject(
                    "chart-orientation-conditions",
                    "A + / − table stands under a vertical chart only.",
                )
        for name in KIND_OPTIONS:
            if name == "show_points" and not layer.points:
                continue
            field = type(self).model_fields[name]
            unused = field.get_default(call_default_factory=True)
            if name not in layer.options and getattr(self, name) != unused:
                raise ValueError(f"{field.alias} does not apply to this chart kind.")
        return self


def reject(code: RefusalCode, message: str) -> None:
    raise PreparationError(code, message)


def distinct_colors(result: dict[str, Any]) -> bool:
    """Whether the chart's labels take different colours while there are any left."""
    return "factorLevels" in result or result["spec"].get("fit") is not None


def filled_styles(
    labels: list[Any], chosen: dict[Any, dict[str, Any]], distinct: bool
) -> list[dict[str, Any]]:
    """Every label's style: the chosen one, or its own."""
    styles = [chosen.get(label) or category_style(label) for label in labels]
    if distinct:
        used = {chosen[label]["color"].lower() for label in labels if label in chosen}
        for style in styles:
            if style["group"] in chosen:
                continue
            if style["color"] in used:
                style["color"] = next((c for c in COLORS if c not in used), style["color"])
            used.add(style["color"])
    return styles


def default_summary(
    observations: list[dict[str, Any]], kind: LayerKind, unit: SummaryUnit
) -> SummaryChoice:
    """The kind's own summary, or as much of it as the smallest group's values allow."""
    layer = LAYERS[kind]
    if are_means(observations):
        # Theirs is the error to draw.
        given: SummaryChoice = observations[0]["errorKind"]
        return given if "summary" in layer.options else "none"
    if layer.default_summary == "none":
        return "none"
    cells: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        level = item.get("factorB") if layer.x_axis == "groupFactorB" else None
        cells[item["group"], level].append(item)
    try:
        fewest = min((len(summary_values(items, unit)) for items in cells.values()), default=0)
    except PreparationError:
        # Repeats nobody declared have no mean; a chart that cannot do without one says so.
        return "mean" if layer.limits.get("minimumSummaries") else "none"
    return layer.default_summary if fewest >= SD_MINIMUM else "mean"


#: More points than this hide the shape that is drawn of them.
COVERING_POINTS = 5_000


def new_chart_spec(prepared: dict[str, Any], spec: ScientificChartSpec) -> ScientificChartSpec:
    """The spec of a chart made now: what it leaves open gets today's defaults, written into it.

    Stored specs and templates of earlier versions are never passed here; what they lack means
    what it meant when they were saved.
    """
    # A value that is only a limit is refused later, by name.
    observations = [
        item
        for item in grouped_by_time(prepared, spec)["observations"]
        if item["exclusionReason"] is None and item["value"] is not None
    ]
    unit = spec.summary_unit
    if "summary_unit" not in spec.model_fields_set:
        # The units the data declare for every value; readings are independent only by declaration.
        declared: list[tuple[SummaryUnit, str]] = [
            ("experimental_unit", "experimentalUnit"),
            ("sample", "sampleId"),
        ]
        unit = next(
            (name for name, key in declared if all(item[key] is not None for item in observations)),
            "observation",
        )
    defaults: dict[str, Any] = {
        "group_order": "table",
        "palette": NEW_PALETTE,
        "summary_unit": unit,
        "summary": default_summary(observations, spec.kind, unit),
        "error_label": "below_axis",
        "jitter_method": "group_position",
        "marks": SignificanceMarks(),
        "count_labels": "n",
        "wording": "plain",
        "notes": "full",
        # A fitted curve is the line; a second one would run beside it.
        "join_means": spec.fit is None,
    }
    layer = LAYERS[spec.kind]
    if "show_points" in layer.options and layer.x_axis != "numeric":
        defaults["show_points"] = len(observations) <= COVERING_POINTS
    # The value column of a typed table is made by LabViz, so its name says nothing.
    steps = prepared.get("plan", {}).get("steps", [])
    if any(step["kind"] == "table_to_long" for step in steps):
        # The name of the one series over a measured x says what the y axis holds.
        numeric = layer.x_axis == "numeric"
        series = {item["group"] for item in observations} if numeric else set()
        name = series.pop() if len(series) == 1 else None
        defaults["value_title"] = name if name and len(name) <= MAX_VALUE_TITLE else ""
    left = {name: value for name, value in defaults.items() if name not in spec.model_fields_set}
    return spec.model_copy(update=left)


def named_columns(prepared: dict[str, Any]) -> dict[str, str]:
    """The columns that name the groups and the levels; those of a typed table are made by LabViz,
    so their names say nothing."""
    plan = prepared.get("plan", {})
    if any(step["kind"] == "table_to_long" for step in plan.get("steps", [])):
        return {}
    mapping = plan.get("mapping", {})
    return {name: mapping[name] for name in ("group", "factorB", "time") if mapping.get(name)}


def with_direction(spec: ScientificChartSpec, table: list[str | None]) -> ScientificChartSpec:
    """Name what a comparison of the chart's groups (in table order) leaves to the data."""
    family = METHODS[spec.test.method].family if spec.test is not None else None
    if family not in BETWEEN_GROUPS and not (spec.fit and spec.fit.compare_ec50):
        return spec.model_copy(update={"comparison_order": None})
    chosen = spec.comparison_order or (spec.test.groups if spec.test is not None else [])
    declared = [label for label in table if label is not None]
    order = [label for label in dict.fromkeys([*chosen, *declared]) if label in table]
    test = spec.test and with_comparison(spec.test, order)
    return spec.model_copy(update={"comparison_order": order, "test": test})


def comparison_follows(spec: ScientificChartSpec) -> bool:
    """Whether the chart is drawn without its comparison, which can take far longer than the rest.

    Only a Pearson correlation is part of the drawing: its line and its label.
    """
    if spec.test is not None:
        return spec.test.method != "pearson"
    return spec.fit is not None and spec.fit.compare_ec50


def grouped_by_time(prepared: dict[str, Any], spec: ScientificChartSpec) -> dict[str, Any]:
    """A table of pairs as a chart that is not of pairs shows it: the two readings as its groups."""
    if not paired_table(prepared) or LAYERS[spec.kind].x_axis == "pairTimes":
        return prepared
    observations = [{**item, "group": item["time"]} for item in prepared["observations"]]
    return {**prepared, "observations": observations}


def compares_unnamed(spec: ScientificChartSpec) -> bool:
    """Whether the chart compares groups that nobody chose by name."""
    if spec.test is None:
        return spec.fit is not None and spec.fit.compare_ec50
    return METHODS[spec.test.method].family in BETWEEN_GROUPS and not spec.test.groups


def compares_undeclared(spec: ScientificChartSpec) -> bool:
    """Whether the values without a group are one of those the chart compares, as it was stored.

    Charts from before 2.7 have no order of groups; since then the undeclared group is named in it.
    They keep their numbers.
    """
    return spec.group_order is None or None in (spec.comparison_order or [])


def without_missing(prepared: dict[str, Any], spec: ScientificChartSpec) -> dict[str, Any]:
    """The data without the values that are missing, or a refusal that counts them.

    A value without its X is missing only from a chart that places it by X, and one without the
    other reading of its pair only from a paired chart; elsewhere they count. One without a group
    is drawn as undeclared, but no comparison takes it for a group unless somebody chose it.
    A value with a declared state, such as below detection, is never missing.
    """
    observations = prepared["observations"]
    layer = LAYERS[spec.kind].x_axis
    seen = [item for item in observations if item["exclusionReason"] is None]
    measured = [item for item in seen if item["state"] == "observed"]
    without: set[str] = set()
    if layer == "numeric" and any(item.get("xValue") is not None for item in observations):
        without = {item["id"] for item in measured if item["xValue"] is None}
    elif layer == "pairTimes":
        # A pair with more than two readings, or without its names, is refused by the chart.
        times: dict[str, set[str]] = defaultdict(set)
        for item in seen:
            if item["state"] != "missing":
                times[item["pairKey"]].add(item["time"])
        without = {
            item["id"]
            for item in measured
            if item["pairKey"]
            and item["time"] in spec.pair_times
            and not set(spec.pair_times) <= times[item["pairKey"]]
        }
    reason = prepared.get("plan", {}).get("missingReason")
    groupless: set[str] = set()
    if any(item["group"] is not None for item in seen) and (
        not compares_undeclared(spec) and (reason or compares_unnamed(spec))
    ):
        groupless = {item["id"] for item in measured if item["group"] is None}
    count_without = len(without)
    without |= groupless
    # The preparation has left out those without a value where the plan says so.
    if reason:
        if not without:
            return prepared
        kept = [
            {**item, "exclusionReason": reason} if item["id"] in without else item
            for item in observations
        ]
        return {**prepared, "observations": kept}
    missing = [item for item in seen if item["id"] in without or item["state"] == "missing"]
    if missing:
        first = missing[0]["lineage"][0]
        files = {source["id"]: source["name"] for source in prepared["sources"]}
        raise PreparationError(
            "missing-values",
            f"{len(missing)} values are missing, the first in row {first['row']}.",
            count=len(missing),
            x=count_without if layer == "numeric" else 0,
            half=count_without if layer == "pairTimes" else 0,
            group=len(groupless),
            file=files.get(first["sourceId"], ""),
            files=len(files),
            row=first["row"],
        )
    return prepared


def _compute_chart(
    prepared: dict[str, Any],
    spec: ScientificChartSpec,
    compare: bool,
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    if spec.fit and spec.fit.compare_ec50 and (spec.fit.model != LOGISTIC or spec.test):
        raise PreparationError(
            "fit-comparison-kind", "EC50 comparison needs two 4PL curves and no other test."
        )
    if (
        spec.auc
        and spec.test
        and (
            spec.test.unit != "experimental_unit"
            or METHODS[spec.test.method].family not in {"two_groups", "groups"}
        )
    ):
        raise PreparationError(
            "auc-test-kind", "Compare AUC with a group test on experimental units."
        )
    if (
        spec.test
        and paired_table(prepared)
        and METHODS[spec.test.method].family in {"two_groups", "groups"}
    ):
        raise PreparationError(
            "stats-paired-groups",
            "The two columns are readings of the same units, not independent groups.",
        )
    prepared = grouped_by_time(prepared, spec)
    order = None
    if spec.group_order is not None:
        found = dict.fromkeys(item["group"] for item in prepared["observations"])
        table = table_groups(prepared.get("plan", {}), list(found))
        first = spec.group_order if isinstance(spec.group_order, list) else []
        order = list(dict.fromkeys([*first, *table]))
    prepared = without_missing(prepared, spec)
    normalisation = None
    if spec.normalise is not None:
        times = paired_table(prepared) and LAYERS[spec.kind].x_axis == "pairTimes"
        observations, normalisation = normalise(
            # The control of pairs is one of their times.
            [{**item, "group": item["time"]} for item in prepared["observations"]]
            if times
            else prepared["observations"],
            spec.normalise.control,
            spec.normalise.scale,
        )
        if times:
            observations = [{**item, "group": None} for item in observations]
        prepared = {**prepared, "observations": observations}
    checkpoint()
    result = build_strip(
        prepared,
        StripSpec(
            jitter_seed=spec.jitter_seed,
            jitter_width=spec.jitter_width,
            jitter_method=spec.jitter_method,
        ),
        order,
        by_level=LAYERS[spec.kind].x_axis == "groupFactorB",
    )
    checkpoint()
    drawn = {group["label"] for group in result["groups"]}
    if order is not None:
        spec = with_direction(spec, [label for label in table if label in drawn])
    elif spec.comparison_order and set(spec.comparison_order) != drawn:
        # Without an order to draw them in, a test compares the groups named here and no others.
        names = ", ".join(sorted(label or "–" for label in drawn))
        raise PreparationError(
            "chart-comparison-order",
            f"The order of comparison has to name every group of the chart and no other: {names}.",
            groups=names,
        )
    # A spec without a test or a normalisation dumps as it did before they existed, so its hash
    # stays.
    unset = {name for name in ("test", "normalise", "fit", "auc") if getattr(spec, name) is None}
    result["spec"] = spec.model_dump(exclude=unset or None)
    if normalisation is not None:
        result["normalisation"] = normalisation
    if len(result["groups"]) > MAX_GROUPS:
        reject(
            "chart-many-groups", "Filter to at most 100 groups before creating a readable chart."
        )
    result["sources"] = prepared["sources"]
    result["algorithmVersion"] = "scientific-charts-v1"
    if result["unit"] == UNSPECIFIED_UNIT and (
        column := prepared.get("plan", {}).get("mapping", {}).get("value")
    ):
        # Names the y axis. Results with a unit, and those saved before, keep their hashes.
        result["valueField"] = column if spec.value_title is None else spec.value_title
    elif spec.value_title:
        result["valueField"] = f"{spec.value_title} ({result['unit']})"
    if spec.notes and (columns := named_columns(prepared)):
        result["columns"] = columns
    result["densities"] = []
    result["pairs"] = []
    observations = [point["observation"] for point in result["points"]]
    if len({item["measurementType"] for item in observations}) > 1:
        reject("chart-mixed-measurements", "Filter to one explicitly declared measurement type.")
    groups: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        groups[item["group"]].append(item)
    layer = LAYERS[spec.kind]
    if are_means(observations):
        if layer.single_values:
            reject("given-mean-kind", "This chart shows single values, and the data hold means.")
        if spec.test is not None or spec.auc is not None:
            reject("given-mean-test", "A test needs the single values, and the data hold means.")
    if layer.limits.get("minimumSummaries") and spec.summary == "none":
        reject("chart-bar-summary", "Choose a summary for the height of each bar.")
    # A "−" under a group nobody was asked about would state something nobody said.
    if spec.conditions and (unknown := groups.keys() - set(spec.conditions.groups)):
        if None in unknown:
            reject("chart-conditions-undeclared", "The + / − table needs a group for every row.")
        names = ", ".join(sorted(name for name in unknown if name))
        raise PreparationError(
            "chart-conditions-groups",
            f"The + / − table was not filled in for {names}. Fill it in for every group.",
            groups=names,
        )
    if layer.x_axis == "groupFactorB":
        levels = {item.get("factorB") for item in observations}
        if None in levels:
            reject("chart-missing-factor", "Map factor B for every included observation.")
        if len(levels) > MAX_GROUPS:
            raise PreparationError(
                "chart-many-levels",
                f"Filter to at most {MAX_GROUPS} factor B levels.",
                limit=MAX_GROUPS,
            )
        result["factorLevels"] = ordered_levels(table_levels(observations), spec.level_order)
    if layer.x_axis == "numeric":
        result["xField"] = prepared.get("plan", {}).get("mapping", {}).get("x") or "X"
        if prepared.get("xKind"):
            # Absent for numbers, whose results stay as they were.
            result["xKind"] = prepared["xKind"]
            peaks = spec.peak_fit or (spec.offset and spec.offset.peak_fit)
            if spec.fit is not None or peaks is not None:
                raise PreparationError(
                    "fit-dates", "A curve needs X as numbers, such as the days since the start."
                )
    for group in result["groups"]:
        if layer.x_axis in {"groupFactorB", "numeric", "value"}:
            group.update(summary=None, summaryN=None)
        else:
            group.update(summarize(groups[group["label"]], spec.summary, spec.summary_unit))
    drawing = spec
    if spec.fit is not None and spec.fit.compare_ec50 and not compare:
        drawing = spec.model_copy(
            update={"fit": spec.fit.model_copy(update={"compare_ec50": False})}
        )
    layer.compute(result, groups, drawing)
    checkpoint()
    areas = None
    if spec.auc is not None:
        areas = unit_areas(groups, spec.auc.baseline, spec.auc.value)
        result["auc"] = {
            "method": "signed-trapezoidal-v1",
            "xField": result["xField"],
            "parameters": spec.auc.model_dump(),
            "units": areas,
        }
    labels = result.get("factorLevels", [group["label"] for group in result["groups"]])
    styles = {item.group: item.model_dump() for item in spec.category_styles}
    # The colours of a palette are not those of the names, so what was chosen is always recorded.
    if styles or spec.palette:
        result["categoryStyleOverrides"] = list(styles.values())
    result["spec"]["categoryStyles"] = (
        palette_styles(spec.palette, labels, styles)
        if spec.palette
        else filled_styles(labels, styles, distinct_colors(result))
    )
    test = spec.test if compare or not comparison_follows(spec) else None
    if test is not None:
        result["analysis"] = analysis or run_test(result, groups, test, summary_values, areas=areas)
        if layer.x_axis == "numeric" and result["analysis"]["method"] == "pearson":
            inputs = set(result["analysis"]["inputObservationIds"])
            members = [item for item in observations if item["id"] in inputs]
            x, y = _pairs(test, members, summary_values)
            line_x, line_y = regression_line(x, y)
            result["xyRegression"] = {"x": line_x, "y": line_y}
    elif comparison := result.pop("fitComparison", None):
        assert spec.fit is not None
        per_unit = comparison["method"] == UNIT_METHOD
        group_counts: list[dict[str, Any]]
        if per_unit:
            counts: dict[str | None, int] = defaultdict(int)
            for unit in comparison["result"]["unitEc50s"]:
                counts[unit["group"]] += 1
            group_counts = [{"group": label, "n": n} for label, n in counts.items()]
        else:
            fitted = {curve["group"]: curve["n"] for curve in result["fits"]["curves"]}
            group_counts = [
                {"group": row["group"], "n": fitted[row["group"]]}
                for row in comparison["result"]["curveEc50s"]
            ]
        result["analysis"] = {
            **comparison,
            "parameters": {
                **spec.fit.model_dump(),
                "alternative": "two-sided",
                "mu": 0,
                "comparisons": "none",
                "control": None,
                "adjustment": "holm",
                "groups": [row["group"] for row in group_counts],
            },
            "seed": 0,
            "design": {"between": ["group"], "within": None},
            **analysis_inputs(result, observations, group_counts),
            "repeats": None,
            "assumptions": None,
        }
    if spec.marks is not None and "analysis" in result:
        result["marksFit"] = widest_marks(result)
        if spec.notes and (left_out := marks_left_out(result)):
            result["marksLeftOut"] = left_out
    if areas is not None:
        gaps = (
            result["analysis"].get("aucMissingInternalTimes")
            if test is not None
            else missing_internal_times(areas)
        )
        if gaps:
            result["auc"]["missingInternalTimes"] = gaps
    checkpoint()
    # A versioned compact encoding still binds the entire result, including all observations.
    # Old frozen chart hashes/artifacts are never rewritten.
    result["resultFingerprintVersion"] = "canonical-utf8-json-v2"
    result["resultSha256"] = result_fingerprint(result)
    return result


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Fingerprint input must contain only finite numbers.")
    return value


def result_fingerprint(result: dict[str, Any]) -> str:
    # The large point/exclusion arrays already have canonical dictionaries from build_strip.
    # Canonicalize other method/result structures without duplicating all observation dictionaries.
    payload = {
        key: result[key] if key in {"points", "excluded"} else _canonical(result[key])
        for key in sorted(result)
        if key != "resultSha256"
    }
    return hashlib.sha256(to_json(payload, ensure_ascii=False, round_trip=True)).hexdigest()


def chosen_styles(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The styles somebody chose, without those that were filled in for the other labels."""
    styles: list[dict[str, Any]] | None = result.get("categoryStyleOverrides")
    if styles is None:
        filled = result["spec"]["categoryStyles"]
        own = filled_styles([style["group"] for style in filled], {}, distinct_colors(result))
        # Results saved before chosen styles were told from the rest may hold chosen ones.
        styles = (
            []
            if filled == own
            else [style for style in filled if style != category_style(style["group"])]
        )
    return styles


def compute_chart(
    prepared: dict[str, Any],
    spec: ScientificChartSpec,
    *,
    compare: bool = True,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The chart's result. Without `compare`, one whose comparison follows (`comparison_follows`)
    has none yet: that result is only for showing the drawing early, and is never stored.
    `analysis` is that of the same test on the same values, where it is known already."""
    try:
        return _compute_chart(prepared, spec, compare, analysis)
    except PreparationError:
        raise
    except (ArithmeticError, ValueError) as exc:
        raise PreparationError(
            "chart-numeric-range", "Rescale values before computing this chart."
        ) from exc
