"""RenderPlan v1: the drawing contract between computed results and every renderer.

A plan fixes everything a renderer needs: axis domains and ticks, mark geometry, colours
and the text shown. Matplotlib and the browser then draw the same figure without
recomputing statistics or choosing their own axis limits.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, model_validator

from .dates import date_domain, date_ticks
from .engine.layers import LAYERS
from .engine.layers.base import PlanContext
from .engine.layers.counts import (
    averages_repeats,
    count_text,
    drawn_summary,
    given_text,
    holds_means,
    unit_counts,
    weight_text,
)
from .engine.stats import SUMMARIES, SummaryKey, summary_label
from .engine.stats.fit_comparison import (
    INTERVALS_METHOD,
    METHOD_LABELS,
    UNIT_METHOD,
    not_compared,
    pooling_notice,
    ratio_text,
)
from .plan_ticks import (
    AXIS_NICE_RULE,
    axis_ticks,
    bar_domain,
    controlled_axis,
    move_x,
    nice_axis,
    value_ticks,
    zero_dose,
)
from .refusals import PreparationError
from .render_contract import GEOMETRY, GRAYSCALE_PALETTE
from .research_contract import Digest, ResearchModel
from .research_styles import COLORS, series_color

CONTRACT = "render-plan-v1"
DENSE_POINT_THRESHOLD = GEOMETRY["points"]["denseThreshold"]
# Layers of one panel: how many, and how far each higher one is lifted in draw depth.
LAYERS_MAX = GEOMETRY["layers"]["max"]
LAYER_STEP = GEOMETRY["layers"]["step"]
# Room above the values for a result written across the plot, as a share of their range.
RESULT_ROOM = 0.2
ZERO_DOSE_NOTE = (
    "A dose of 0 enters the fit as the plateau the curve tends to; it is drawn left of the break.",
    "剂量 0 以曲线趋近的平台值参与拟合，画在断轴的左侧。",
)

Color = Annotated[str, Field(pattern=r"^#[0-9a-f]{6}$")]
Marker = Literal["o", "s", "^", "D", "v", "|"]
YAxisName = Literal["y", "y2"]
# The research kinds of the registry, then the classic charts.
if TYPE_CHECKING:
    SourceKind = str
else:
    SourceKind = Literal[
        (
            *LAYERS,
            "histogram",
            "box",
            "bar",
            "line",
            "scatter",
            "heatmap",
            "surface3d",
            "contingency",
            "survival",
        )
    ]


class Tick(ResearchModel):
    value: float
    label: str


def absent_when_unset(schema: dict[str, Any]) -> None:
    """A field plans leave out rather than set to null, so a schema reader adds no default."""
    schema.pop("default", None)


class ZeroDose(ResearchModel):
    """Where the marks of a dose of 0 stand on a log axis, and where the axis is broken."""

    at: float
    break_at: float


class Axis(ResearchModel):
    # A log10 or symlog axis places values with plan_ticks.axis_position; marks stay in data units.
    scale: Literal["linear", "category", "log10", "symlog"]
    domain: tuple[float, float]
    ticks: list[Tick]
    title: str
    nice_rule: Literal["nice-1-2-5-v1"] | None
    grid: bool
    #: Values are dates, the days since 1970-01-01; absent on every other axis.
    dates: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=absent_when_unset
    )
    #: It counts, so its ticks are whole numbers; absent on every other axis.
    whole: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=absent_when_unset
    )
    #: Absent on every axis but a log one that shows a dose of 0.
    zero: ZeroDose | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=absent_when_unset
    )


class PanelAxes(ResearchModel):
    """A y domain that runs from high to low draws the axis reversed, as heatmaps do."""

    x: Axis
    y: Axis
    y2: Axis | None
    z: Axis | None


class Decimation(ResearchModel):
    rule: str
    input: int
    drawn: int


class LayeredMark(ResearchModel):
    """Every mark. `layer` is set only on marks of a panel's second and later layers."""

    # A layered panel draws each higher layer above the lower ones (contract `layers.step`).
    layer: int | None = Field(
        default=None, ge=1, le=LAYERS_MAX - 1, json_schema_extra=absent_when_unset
    )


class PointsMark(LayeredMark):
    kind: Literal["points"]
    id: str
    group: str
    color: Color
    marker: Marker
    size: float
    opacity: float
    axis: YAxisName
    x: list[float]
    y: list[float]
    source_refs: list[str]
    decimation: Decimation | None


class PolylineMark(LayeredMark):
    kind: Literal["polyline"]
    id: str
    group: str
    color: Color
    width: float
    line_style: Literal["solid", "dashed", "dotted", "dashdot"]
    marker_size: float
    axis: YAxisName
    x: list[float]
    y: list[float]
    #: Where a new run starts: the line does not lead to these points from the one before.
    breaks: list[int] | None = Field(
        default=None, min_length=1, json_schema_extra=absent_when_unset
    )
    decimation: Decimation | None


class BandMark(LayeredMark):
    kind: Literal["band"]
    id: str
    group: str
    color: Color
    opacity: float
    axis: YAxisName
    x: list[float]
    lower: list[float]
    upper: list[float]


class ErrorbarMark(LayeredMark):
    kind: Literal["errorbar"]
    id: str
    group: str
    color: Color
    width: float
    cap_size: float
    opacity: float
    axis: YAxisName
    x: list[float]
    y: list[float]
    error: list[float]


class SegmentsMark(LayeredMark):
    kind: Literal["segments"]
    id: str
    group: str
    color: Color
    width: float
    opacity: float
    x0: list[float]
    y0: list[float]
    x1: list[float]
    y1: list[float]
    source_refs: list[tuple[str, str]]


class ViolinMark(LayeredMark):
    kind: Literal["violin"]
    id: str
    group: str
    color: Color
    opacity: float
    position: float
    grid: list[float]
    half_widths: list[float]
    bandwidth: float
    bandwidth_rule: str
    scale: Literal["equal_width", "common_density"]
    n: int
    source_refs: list[str]


class SummaryMark(LayeredMark):
    kind: Literal["summary"]
    id: str
    group: str
    color: Color
    width: float
    x0: float
    x1: float
    y: float
    statistic: SummaryKey
    summary_unit: Literal["observation", "sample", "experimental_unit"]
    #: None for a mean of a table that does not say of how many values.
    n: int | None


class RectsMark(LayeredMark):
    kind: Literal["rects"]
    id: str
    group: str
    color: Color
    opacity: float
    width: float
    shape: Literal["stairs", "bars"]
    axis: YAxisName
    x0: list[float]
    x1: list[float]
    y0: list[float]
    y1: list[float]
    decimation: Decimation | None


class BoxMark(LayeredMark):
    kind: Literal["box"]
    id: str
    group: str
    color: Color
    median_color: Color
    width: float
    position: float
    half_width: float
    low: float
    q1: float
    median: float
    q3: float
    high: float
    outliers: list[float]


class MeshMark(LayeredMark):
    """Values on a grid: heatmap cells, or the heights of a 3D surface."""

    kind: Literal["mesh"]
    id: str
    group: str
    shape: Literal["cells", "surface"]
    # Column and row positions; values holds one row per y, one value per x, null where none.
    x: list[float]
    y: list[float]
    values: list[list[float | None]]
    color_domain: tuple[float, float]
    palette: list[Color]
    color_title: str
    decimation: Decimation | None


Mark = Annotated[
    PointsMark
    | PolylineMark
    | BandMark
    | ErrorbarMark
    | SegmentsMark
    | ViolinMark
    | SummaryMark
    | RectsMark
    | BoxMark
    | MeshMark,
    Field(discriminator="kind"),
]


class LegendEntry(ResearchModel):
    label: str
    color: Color
    symbol: Literal["line", "marker", "dashed"]
    #: The name stands right of the plot at this height, where its line ends, and in its colour.
    y: float | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=absent_when_unset
    )


class ParameterTable(ResearchModel):
    title: str
    columns: tuple[str, str, str, str]
    rows: list[tuple[str, str, str, str]]


class RiskRow(ResearchModel):
    group: str
    color: Color
    counts: list[Annotated[int, Field(ge=0)]]


class RiskTable(ResearchModel):
    title: str
    rows: Annotated[list[RiskRow], Field(min_length=1)]


class ConditionRow(ResearchModel):
    label: str
    cells: Annotated[list[Literal["+", "−"]], Field(min_length=1)]


class TextNote(ResearchModel):
    kind: Literal["text"]
    x: float
    y: float
    text: str
    # It names what is drawn at its place and stays there; a result moves with the panel.
    at: Literal["data"] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )
    # Where it starts, instead of its middle.
    align: Literal["left"] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )


class RuleNote(ResearchModel):
    kind: Literal["hline", "vline"]
    value: float
    label: str


class RectNote(ResearchModel):
    kind: Literal["rect"]
    x: tuple[float, float]
    y: tuple[float, float]
    label: str
    label_at: tuple[float, float]


class BracketNote(ResearchModel):
    kind: Literal["bracket"]
    x: tuple[float, float]
    y: float
    # The y value the two feet reach down to.
    foot: float
    label: str
    label_at: tuple[float, float]


Note = Annotated[TextNote | RuleNote | RectNote | BracketNote, Field(discriminator="kind")]


class Panel(ResearchModel):
    id: str
    title: str
    axes: PanelAxes
    marks: list[Mark]
    legend: list[LegendEntry]
    legend_caption: str | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )
    # Plans are built and hashed as dicts, and a panel without annotations has no notes key,
    # so plans built before notes keep their hash. Dumping this model would add an empty list.
    notes: list[Note] = Field(default_factory=list)
    parameter_tables: list[ParameterTable] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )
    # Each column sits directly under the corresponding x tick.
    risk_table: RiskTable | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )

    # Drawn under the category axis in place of the names; each cell sits under its x tick.
    conditions: list[ConditionRow] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )

    # The panel is drawn lying: what the x axis states runs down the left side, what the y axis
    # states runs along the bottom. Marks and notes keep their x and y. Absent: upright.
    orientation: Literal["horizontal"] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )

    # The legend stands right of the plot, one name under the other. Absent: above it.
    legend_at: Literal["right"] | None = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_conditions(self) -> Panel:
        if self.conditions and self.orientation:
            raise ValueError("A lying panel has no conditions under its axis.")
        if any(len(row.cells) != len(self.axes.x.ticks) for row in self.conditions or []):
            raise ValueError("Conditions need one cell per x tick.")
        return self

    @model_validator(mode="after")
    def check_risk_table(self) -> Panel:
        if self.risk_table is not None and (
            self.parameter_tables
            or any(len(row.counts) != len(self.axes.x.ticks) for row in self.risk_table.rows)
        ):
            raise ValueError("The risk table needs one column per x tick and a dedicated panel.")
        return self


class PlanSource(ResearchModel):
    kind: SourceKind
    result_sha256: Digest
    algorithm_version: str


class PlanGeometry(ResearchModel):
    contract: Literal["chart-render-v2"]
    axis: str
    jitter: str | None
    density: str | None
    histogram: str | None
    quantile: str | None
    decimation: str | None
    # How texts, legend and names are kept apart. Absent: placed as before 2.7.
    layout: str | None = Field(default_factory=lambda: None, exclude_if=lambda value: value is None)


class PlanRendering(ResearchModel):
    point_rendering: Literal["auto", "vector", "raster"]
    rasterize_points: bool


class RenderPlan(ResearchModel):
    schema_version: Literal[1]
    contract: Literal["render-plan-v1"]
    plan_hash: Digest
    source: PlanSource
    geometry: PlanGeometry
    rendering: PlanRendering
    panels: list[Panel]
    disclosures: list[str]


def rasterize_points(mode: str, count: int) -> bool:
    return mode == "raster" or (mode == "auto" and count > DENSE_POINT_THRESHOLD)


def grayscale(color: str) -> str:
    """Rec. 709 luminance, matching matplotlib's to_rgb/to_hex rounding."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    gray = sum(c * w for c, w in zip(rgb, (0.2126, 0.7152, 0.0722), strict=True))
    return "#" + format(round(gray * 255), "02x") * 3


def plan_bytes(plan: dict[str, Any]) -> bytes:
    """Canonical JSON: the same plan always hashes and stores as the same bytes."""
    encoded = json.dumps(
        plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return encoded.encode("utf-8")


def merge_axis(plan: dict[str, Any], dimension: str, low: float, high: float) -> dict[str, Any]:
    """Give a panel a shared domain. Value axes get new ticks; category ticks are the data."""
    axis: dict[str, Any] = plan["panels"][0]["axes"][dimension]
    axis["domain"] = [low, high]
    if axis["scale"] == "linear":
        axis["ticks"] = date_ticks(low, high) if axis.get("dates") else value_ticks(axis, low, high)
    elif axis["scale"] == "log10":
        axis.update(controlled_axis(axis, {"scale": "log10", "domain": [low, high]}, []))
    return axis


def axis_below(panel: dict[str, Any]) -> dict[str, Any]:
    """The axis under the plot: of the groups or x, or of the values where the panel lies."""
    axis: dict[str, Any] = panel["axes"]["y" if panel.get("orientation") else "x"]
    return axis


def categories(axis: dict[str, Any]) -> list[tuple[float, str]]:
    """The names on a category axis, without the counts, which charts word in different ways."""
    return [(tick["value"], tick["label"].partition("\n")[0]) for tick in axis["ticks"]]


def resize(marks: list[dict[str, Any]], lines: float, points: float) -> None:
    """Draw the marks with other lines and points than the usual ones."""
    for mark in marks:
        for name, scale in (("width", lines), ("size", points), ("markerSize", points)):
            if scale != 1 and name in mark:
                mark[name] *= scale


def merge_layers(plans: list[dict[str, Any]]) -> dict[str, Any]:
    """One panel drawn from several plans of the same data, bottom layer first.

    Marks keep their geometry; those of layer n >= 1 carry `layer: n` and an `Ln:` id prefix.
    Geometry rules are unioned; `source` stays the bottom layer's (each layer's result is listed
    in the output manifest).
    A value axis spans every layer's domain with the plan's tick rule; a category axis must be
    the same in every layer. A single plan is returned unchanged, so its hash holds.
    """
    if len(plans) == 1:
        return plans[0]
    merged = copy.deepcopy(plans[0])
    panel = merged["panels"][0]
    spans = {name: list(panel["axes"][name]["domain"]) for name in ("x", "y")}
    for rank, plan in enumerate(plans[1:], start=1):
        other = plan["panels"][0]
        if other["axes"]["y2"] is not None or other["axes"]["z"] is not None:
            raise PreparationError(
                "figure-layer-axis", "Layers share one x and one y axis; this chart has more."
            )
        for name in ("x", "y"):
            axis, more = panel["axes"][name], other["axes"][name]
            if (axis["scale"], axis.get("zero")) != (more["scale"], more.get("zero")) or (
                axis["scale"] == "category" and categories(axis) != categories(more)
            ):
                raise PreparationError(
                    "figure-layer-axis",
                    "Layers in one panel need the same axis meanings, units and categories.",
                )
            spans[name] = [
                min(spans[name][0], more["domain"][0]),
                max(spans[name][1], more["domain"][1]),
            ]
        panel["marks"].extend(
            {**mark, "id": f"L{rank}:{mark['id']}", "layer": rank} for mark in other["marks"]
        )
        panel["legend"].extend(entry for entry in other["legend"] if entry not in panel["legend"])
        if other.get("notes"):
            notes = panel.setdefault("notes", [])
            notes.extend(note for note in other["notes"] if note not in notes)
        # One axis has one table: two that differ would describe the same groups differently.
        table = other.get("conditions")
        if table and panel.setdefault("conditions", table) != table:
            raise PreparationError(
                "figure-layer-conditions", "The layers have different + / − tables."
            )
        if other.get("parameterTables"):
            tables = panel.setdefault("parameterTables", [])
            tables.extend(table for table in other["parameterTables"] if table not in tables)
        # Each rule names how some marks were made: a violin layer brings its density rule.
        for rule, value in plan["geometry"].items():
            if merged["geometry"].get(rule) is None:
                merged["geometry"][rule] = value
        merged["disclosures"].extend(
            line for line in plan["disclosures"] if line not in merged["disclosures"]
        )
    for name, (low, high) in spans.items():
        if panel["axes"][name]["scale"] != "category" and [low, high] != list(
            panel["axes"][name]["domain"]
        ):
            merge_axis(merged, name, low, high)
    merged["planHash"] = plan_hash(merged)
    return merged


def plan_hash(plan: dict[str, Any]) -> str:
    payload = {key: value for key, value in plan.items() if key != "planHash"}
    return hashlib.sha256(plan_bytes(payload)).hexdigest()


def check_stored_plan(payload: bytes) -> None:
    """Refuse a saved plan that breaks the contract or no longer matches its own hash."""
    try:
        stated = RenderPlan.model_validate_json(payload).plan_hash
        intact = plan_hash(json.loads(payload)) == stated
    except ValueError:
        intact = False
    if not intact:
        raise PreparationError("plan-invalid", "The saved drawing data cannot be read.")


def plain_disclosures(result: dict[str, Any]) -> list[str]:
    """What a chart worded for a paper draws, in the line under it."""
    spec, layer = result["spec"], LAYERS[result["spec"]["kind"]]
    zh = spec["locale"] == "zh"
    lines = []
    source = given_text(result)
    given = str(getattr(source, spec["locale"])) if source else ""
    if spec["summary"] != "none":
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
        if text:
            lines.append(text)
    if excluded := len(result["excluded"]):
        noun = "value" if excluded == 1 else "values"
        lines.append(f"已排除 {excluded} 个值" if zh else f"{excluded} {noun} excluded")
    return lines


def build_research_plan(
    result: dict[str, Any],
    *,
    group_colors: dict[Any, str] | None = None,
    resolved_styles: dict[str | None, dict[str, Any]] | None = None,
    use_grayscale: bool = False,
    point_rendering: str | None = None,
    category_counts: bool = True,
    legacy_category_labels: bool = False,
) -> dict[str, Any]:
    """Plan one computed scientific chart; arguments mirror research_chart_render.render_chart.

    `category_counts` False leaves the counts under each category name out.
    """
    spec = result["spec"]
    layer = LAYERS[spec["kind"]]
    groups = result["groups"]
    factor_levels = result.get("factorLevels")
    colors = (
        dict(group_colors)
        if group_colors is not None
        else {group["label"]: COLORS[index % len(COLORS)] for index, group in enumerate(groups)}
    )
    styles = {item["group"]: item for item in spec.get("categoryStyles", [])}
    if resolved_styles is not None:
        styles.update({label: resolved_styles[label] for label in styles.keys() & resolved_styles})
    colors.update({key: item["color"] for key, item in styles.items()})
    if factor_levels is not None and group_colors is not None and resolved_styles is None:
        colors.update(
            {label: group_colors[label] for label in factor_levels if label in group_colors}
        )
    colors = {key: (grayscale(c) if use_grayscale else c).lower() for key, c in colors.items()}
    if use_grayscale and factor_levels is not None and resolved_styles is None:
        shades = (*GRAYSCALE_PALETTE, "#404040", "#d0d0d0")
        for i, label in enumerate(factor_levels):
            colors[label] = shades[i % len(shades)].lower()
    mode = point_rendering or spec.get("pointRendering", "auto")

    def series(index: int) -> str:
        color = series_color(spec.get("palette"), index)
        return (grayscale(color) if use_grayscale else color).lower()

    context = PlanContext(result, colors, use_grayscale, category_counts, series)
    # Draw order is list order: areas and lines, then points, then summaries on top.
    drawn = layer.plan(context)
    if legacy_category_labels and layer.x_axis in {"group", "groupFactorB"}:
        for tick in drawn.x_axis["ticks"]:
            name, newline, count = tick["label"].partition("\n")
            tick["label"] = name[:36] + newline + count
    edges = drawn.x_axis.pop("edges", False)
    if drawn.x_axis.get("dates"):
        x_domain = drawn.x_axis["domain"] if edges else date_domain(*drawn.x_axis["domain"])
        drawn.x_axis.update(domain=x_domain, ticks=date_ticks(*x_domain), niceRule=None)
    elif edges:
        drawn.x_axis.update(ticks=axis_ticks(*drawn.x_axis["domain"]), niceRule=None)
    elif drawn.x_axis["scale"] == "linear":
        x_domain, x_ticks = nice_axis(*drawn.x_axis["domain"])
        drawn.x_axis.update(domain=x_domain, ticks=x_ticks, niceRule=AXIS_NICE_RULE)
    elif drawn.x_axis["scale"] == "log10":
        lowest, highest = drawn.x_axis["domain"]
        if lowest == 0:
            place = zero_dose(min(p["x"] for p in result["points"] if p["x"] > 0))
            drawn.x_axis.update(zero=place, domain=(place["at"], highest))
        try:
            drawn.x_axis = controlled_axis(
                drawn.x_axis, {"scale": "log10"}, list(drawn.x_axis["domain"])
            )
        except ArithmeticError as exc:
            raise PreparationError(
                "chart-axis-range", "These values are too extreme to plot."
            ) from exc
    lying = spec.get("orientation") == "horizontal"
    if lying:
        # From high to low, so that the first group is at the top.
        drawn.x_axis["domain"] = drawn.x_axis["domain"][::-1]
    plain = spec.get("wording") == "plain"
    marks, y_values = drawn.below, drawn.y_values
    # A mean that is drawn as one is no reading beside it.
    if spec["showPoints"] and not (spec["summary"] != "none" and holds_means(result)):
        field = "factorB" if "factorLevels" in result else "group"
        labels = result.get("factorLevels", [group["label"] for group in groups])
        by_label: dict[Any, list[dict[str, Any]]] = {}
        for point in result["points"]:
            by_label.setdefault(point["observation"][field], []).append(point)
        for index, label in enumerate(labels):
            points = by_label[label]
            marks.append(
                {
                    "kind": "points",
                    "id": f"points:{index}",
                    "group": context.name(label),
                    "color": colors[label],
                    "marker": styles.get(label, {}).get("marker", "o"),
                    "size": 4.0,
                    "opacity": 0.7,
                    "axis": "y",
                    "x": [float(p["x"]) for p in points],
                    "y": [float(p["y"]) for p in points],
                    "sourceRefs": [p["observation"]["id"] for p in points],
                    "decimation": None,
                    **drawn.points,
                }
            )
            y_values += [float(p["y"]) for p in points]
    marks += drawn.above
    resize(marks, spec.get("lineScale", 1.0), spec.get("markerScale", 1.0))
    if spec.get("legend") == "none":
        drawn.legend = []
    ends = any("y" in entry for entry in drawn.legend)
    beside = bool(drawn.legend) and (spec.get("legend") == "right" or ends)
    zero: dict[str, float] | None = drawn.x_axis.get("zero")
    if zero:
        move_x(marks, 0.0, zero["at"])
    whole = drawn.y_axis if drawn.y_axis and "domain" in drawn.y_axis else None
    if whole:
        domain, y_ticks = whole["domain"], whole["ticks"]
    elif drawn.y_axis:
        domain = bar_domain(0.0, max(y_values))
        y_ticks = value_ticks(drawn.y_axis, *domain)
    elif any(mark.get("shape") == "bars" for mark in drawn.below):
        domain = bar_domain(min(y_values), max(y_values))
        y_ticks = axis_ticks(*domain)
    else:
        low, high = min(y_values), max(y_values)
        # A result written across the top of a new chart has that room to itself.
        room = RESULT_ROOM * (high - low) if plain and drawn.result_text is not None else 0.0
        domain, y_ticks = nice_axis(low, high + room)
    if plain:
        disclosures = plain_disclosures(result)
    else:
        units = {p["observation"]["experimentalUnit"] for p in result["points"]}
        unit_text = "?" if None in units else str(len(units))
        disclosures = [
            f"Observations={len(result['points'])}; independent units={unit_text}; "
            f"excluded={len(result['excluded'])}"
        ]
        if layer.plan_note:
            disclosures.append(layer.plan_note)
        if spec["summary"] != "none":
            disclosures.append(
                f"{summary_label(spec['summary'], spec['locale'])} of {spec['summaryUnit']}; "
                "declared repeat means when grouping."
            )
    disclosures += drawn.disclosures
    zh = spec["locale"] == "zh"
    if fits := result.get("fits"):
        averaged = fits["method"] != "nonlinear-least-squares-v1"
        curved = fits["method"].startswith("nonlinear")
        weights = weight_text(fits, zh)
        if holds_means(result):
            inputs = (
                "曲线由表中的均值拟合。"
                if zh
                else "The curve is fitted to the means of the table. "
            )
        elif zh:
            inputs = (
                ("非线性最小二乘拟合" if curved else "最小二乘拟合")
                + "先对同一样本和 X 值下声明的技术重复取平均。"
                if averaged
                else "非线性最小二乘拟合使用观测值，"
            )
        else:
            inputs = (
                ("Nonlinear least squares" if curved else "Least squares")
                + " averages declared technical repeats at the same sample and X value. "
                if averaged
                else "Nonlinear least squares uses observations. "
            )
        if zh:
            assumptions = (
                f"拟合{weights}；区间假定残差独立，方差与误差²成正比。"
                if weights
                else "Wald 区间假定残差独立且方差相同。"
            )
        else:
            assumptions = (
                f"The fit is {weights}; its intervals assume independent residuals whose "
                "variance goes with error²."
                if weights
                else "Wald intervals assume independent residuals with common variance."
            )
        disclosures.append(inputs + assumptions)
        analysis = result.get("analysis")
        locale = spec["locale"]
        if analysis and analysis["method"] in METHOD_LABELS:
            label = getattr(METHOD_LABELS[analysis["method"]], locale)
            if analysis["method"] == UNIT_METHOD:
                n = ", ".join(str(group["n"]) for group in analysis["groups"])
                unit = "实验单位" if zh else "experimental units"
                disclosures.append(f"{label} (n = {n} {unit}). {ratio_text(analysis, locale)}")
            elif analysis["method"] == INTERVALS_METHOD:
                disclosures += not_compared(analysis, locale)
            elif notice := pooling_notice(analysis, locale):
                disclosures.append(f"{label}. {notice}")
    if drawn.x_axis["scale"] == "log10":
        disclosures.append(
            ZERO_DOSE_NOTE[zh]
            if zero
            else "对数剂量轴要求所有纳入剂量大于零。"
            if zh
            else "The log dose axis requires every included dose to be positive."
        )
    if auc := result.get("auc"):
        disclosures.append(
            "AUC 为各实验单位在首末观测时间内相对所选基线的有符号梯形面积。"
            if zh
            else "Signed trapezoidal AUC is relative to the selected baseline and spans each "
            "unit’s first to last observed time."
        )
        if result.get("xKind") == "date":
            disclosures.append(
                "AUC 的时间以天为单位。" if zh else "The time of the AUC is in days."
            )
        if gaps := auc.get("missingInternalTimes"):
            count = len(gaps)
            disclosures.append(
                f"{count} 个实验单位缺少内部时间点。AUC 按实际观测时间点计算。"
                if zh
                else f"Experimental units with missing internal time points: {count}. "
                "AUC was calculated at the observed times."
            )
    geometry = {
        rule: GEOMETRY[rule]["rule"] if rule in layer.geometry else None
        for rule in ("jitter", "density", "histogram", "quantile", "decimation")
    }
    if geometry["histogram"]:
        geometry["histogram"] = GEOMETRY["histogram"]["niceRule"]
    if geometry["jitter"] and spec.get("jitterMethod"):
        geometry["jitter"] = GEOMETRY["jitter"]["positionRule"]
    # A lying chart is always a new drawing, also from a spec saved before the rule; so is one with
    # its legend at the side.
    if plain or lying or beside or spec.get("legend") == "right":
        geometry["layout"] = GEOMETRY["layout"]["rule"]
    plan: dict[str, Any] = {
        "schemaVersion": 1,
        "contract": CONTRACT,
        "source": {
            "kind": spec["kind"],
            "resultSha256": result["resultSha256"],
            "algorithmVersion": result["algorithmVersion"],
        },
        "geometry": {
            "contract": GEOMETRY["contractVersion"],
            "axis": AXIS_NICE_RULE,
            **geometry,
        },
        "rendering": {
            "pointRendering": mode,
            "rasterizePoints": rasterize_points(mode, len(result["points"])),
        },
        "panels": [
            {
                "id": "A",
                "title": spec["title"] or ("" if plain else getattr(layer.title, spec["locale"])),
                "axes": {
                    "x": drawn.x_axis,
                    "y": whole
                    or {
                        "scale": "linear",
                        "domain": domain,
                        "ticks": y_ticks,
                        "title": drawn.y_axis["title"]
                        if drawn.y_axis
                        else result.get("valueField", result["unit"]),
                        "niceRule": AXIS_NICE_RULE,
                        "grid": True,
                        **({"whole": True} if drawn.y_axis and drawn.y_axis["whole"] else {}),
                    },
                    "y2": None,
                    "z": None,
                },
                "marks": marks,
                "legend": drawn.legend,
            }
        ],
        "disclosures": disclosures,
    }
    if lying:
        plan["panels"][0]["orientation"] = "horizontal"
    if beside:
        plan["panels"][0]["legendAt"] = "right"
    if conditions := spec.get("conditions"):
        plan["panels"][0]["conditions"] = [
            {
                "label": row["label"],
                "cells": ["+" if group["label"] in row["groups"] else "−" for group in groups],
            }
            for row in conditions["rows"]
        ]
    if drawn.parameter_tables:
        plan["panels"][0]["parameterTables"] = drawn.parameter_tables
    if drawn.notes:
        plan["panels"][0]["notes"] = drawn.notes
    if drawn.result_text is not None:
        x_low, x_high = drawn.x_axis["domain"]
        y_low, y_high = domain
        plan["panels"][0]["notes"] = [
            {
                "kind": "text",
                "x": (x_low + x_high) / 2,
                "y": y_high - 0.07 * (y_high - y_low),
                "text": drawn.result_text,
            }
        ]
    # Tuples and lists encode alike; JSON round trips give the same hash.
    plan = json.loads(json.dumps(plan, allow_nan=False))
    plan["planHash"] = plan_hash(plan)
    return plan
