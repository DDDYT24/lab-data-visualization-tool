"""Workflow templates: a figure's recipes without its data.

Version 1 holds a one-, two- or four-panel board. Version 2 holds any research figure: its
`FigureSpec`, the charts it draws and the tables they were made from, each table once however
many panels share it. Version 1 stays readable and is applied as version 2 (`upgrade_template`).
"""

from __future__ import annotations

import base64
import io
import json
from typing import Annotated, Any, Literal

from pydantic import Discriminator, Field, Tag, ValidationError, model_validator

from .figure_spec import (
    MAX_LAYERS,
    MAX_PANELS,
    BoundBracket,
    FigureBoardSpec,
    FigureSpec,
    figure_version,
    layer_ids,
    project_board,
    upgrade_board,
)
from .models import ChartSpec
from .refusals import later_version
from .research_charts import ScientificChartSpec
from .research_contract import ResearchModel
from .research_preparation import PreparationPlan
from .result_difference import ResultFacts

LegacyColors = Annotated[list[dict[str, str | int | None]], Field(max_length=240)]
#: A picture of the figure kept beside its template, as base64.
MAX_IMAGE = 400_000


def check_legacy_colors(colors: list[dict[str, str | int | None]]) -> None:
    for item in colors:
        if set(item) != {"series", "group", "color"} or not isinstance(item["series"], int):
            raise ValueError("Invalid legacy style mapping.")
        color = str(item["color"])
        if (
            len(color) != 7
            or color[0] != "#"
            or any(c not in "0123456789abcdefABCDEF" for c in color[1:])
        ):
            raise ValueError("Use a hex color.")


def check_recipe(plan: PreparationPlan) -> None:
    if plan.exclusions:
        raise ValueError("Templates cannot carry row-specific exclusion decisions.")
    if plan.workbook is not None:
        raise ValueError("Templates name no workbook.")


class TemplatePanel(ResearchModel):
    kind: Literal["scientific", "legacy"]
    source_columns: list[str] = Field(max_length=128)
    plan: PreparationPlan | None = None
    chart: ScientificChartSpec | None = None
    legacy_chart: ChartSpec | None = None
    sample_field: str | None = None
    expected_unit: str
    bound_brackets: list[BoundBracket] = Field(
        default_factory=list, max_length=20, exclude_if=lambda notes: not notes
    )
    legacy_colors: list[dict[str, str | int | None]] = Field(default_factory=list, max_length=240)

    @model_validator(mode="after")
    def recipe_only(self) -> TemplatePanel:
        if self.kind == "scientific":
            if self.plan is None or self.chart is None or self.legacy_chart is not None:
                raise ValueError("A scientific panel needs preparation and chart recipes.")
            check_recipe(self.plan)
        elif self.legacy_chart is None or self.plan is not None or self.chart is not None:
            raise ValueError("A legacy panel needs only its chart recipe.")
        check_legacy_colors(self.legacy_colors)
        return self


class WorkflowTemplate(ResearchModel):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=100)
    figure: FigureBoardSpec
    panels: list[TemplatePanel] = Field(min_length=1, max_length=4)
    exclusion_policy: Literal["review-new-data"] = "review-new-data"
    export_formats: list[Literal["svg", "png", "pdf"]] = Field(
        default=["svg", "png", "pdf"], min_length=1, max_length=3
    )
    png_dpi: Literal[300] = 300

    @model_validator(mode="after")
    def check_bindings(self) -> WorkflowTemplate:
        if self.export_formats != ["svg", "png", "pdf"]:
            raise ValueError("This version supports the SVG/PNG/PDF export set only.")
        if len(self.panels) not in {1, 2, 4} or self.figure.panel_chart_ids != [
            f"panel-{i}" for i in range(len(self.panels))
        ]:
            raise ValueError("Template panels use positional recipe keys, never experiment IDs.")
        for i, recipe in enumerate(self.panels):
            if any(note.chart_id != f"panel-{i}" for note in recipe.bound_brackets):
                raise ValueError("Each bracket must reference its own panel recipe.")
        return self


class TemplateSource(ResearchModel):
    """One table the figure was made from: its columns and how it was prepared."""

    columns: list[str] = Field(max_length=128)
    #: Absent for classic panels, which read the table as it is.
    plan: PreparationPlan | None = None

    @model_validator(mode="after")
    def recipe_only(self) -> TemplateSource:
        if self.plan is not None:
            check_recipe(self.plan)
        return self


class TemplateChart(ResearchModel):
    """One chart of the figure, drawn from `sources[source]`."""

    source: int = Field(ge=0)
    expected_unit: str
    chart: ScientificChartSpec | None = None
    legacy_chart: ChartSpec | None = None
    sample_field: str | None = None
    #: The groups the test compared, where the chart leaves them to the data. They are named to the
    #: test only when new data have them among others or under new names, so its direction and
    #: choice stay.
    compared_groups: list[str | None] = Field(
        default_factory=list, max_length=2, exclude_if=lambda groups: not groups
    )
    legacy_colors: LegacyColors = Field(default_factory=list)

    @model_validator(mode="after")
    def one_recipe(self) -> TemplateChart:
        if (self.chart is None) == (self.legacy_chart is None):
            raise ValueError("A template chart has one recipe.")
        check_legacy_colors(self.legacy_colors)
        return self


def chart_key(index: int) -> str:
    return f"chart-{index}"


class WorkflowTemplateV2(ResearchModel):
    schema_version: Literal[2] = 2
    name: str = Field(min_length=1, max_length=100)
    #: Its layers and brackets name charts by place: `chart-0` is `charts[0]`.
    figure: FigureSpec
    charts: list[TemplateChart] = Field(min_length=1, max_length=MAX_PANELS * MAX_LAYERS)
    sources: list[TemplateSource] = Field(min_length=1, max_length=MAX_PANELS * MAX_LAYERS)
    from_board: bool = Field(
        default_factory=lambda: False,
        exclude_if=lambda flag: not flag,
        description="The figure was a version 1 board and is saved as one. Absent: false.",
    )

    @model_validator(mode="after")
    def check_bindings(self) -> WorkflowTemplateV2:
        stacks = layer_ids(self.figure)
        if {key for stack in stacks for key in stack} != set(
            map(chart_key, range(len(self.charts)))
        ):
            raise ValueError("Template layers use positional chart keys, never experiment IDs.")
        for panel, stack in zip(self.figure.panels, stacks, strict=True):
            if panel.dataset_ref is not None:
                raise ValueError("A template names no dataset.")
            if any(
                isinstance(note, BoundBracket) and note.chart_id not in stack
                for note in panel.annotations
            ):
                raise ValueError("Each bracket must reference a chart of its own panel.")
        if {chart.source for chart in self.charts} != set(range(len(self.sources))):
            raise ValueError("Every chart names one source and every source has a chart.")
        for chart in self.charts:
            if (chart.chart is None) != (self.sources[chart.source].plan is None):
                raise ValueError("A chart and its source have the same kind.")
        return self

    def bind_figure(self, ids: list[str]) -> FigureBoardSpec | FigureSpec:
        """The figure drawing the saved charts `ids`."""
        figure = with_charts(self.figure, {chart_key(i): key for i, key in enumerate(ids)})
        return (project_board(figure) or figure) if self.from_board else figure


class TemplateSnapshot(ResearchModel):
    """What the figure showed when the template was saved. Display only, and kept in the project:
    a template file carries none, and one that does is refused."""

    charts: list[ResultFacts | None] = Field(max_length=MAX_PANELS * MAX_LAYERS)
    image: str = Field(max_length=MAX_IMAGE)


class StoredTemplate(WorkflowTemplateV2):
    """A template as its own project keeps it."""

    snapshot: TemplateSnapshot | None = Field(
        default=None, exclude_if=lambda snapshot: snapshot is None
    )
    #: Read from a version 1 template, which names a style for every group it knew; a group of the
    #: new data gets one named too, as it always did.
    styles_every_group: bool = Field(default=False, exclude_if=lambda flag: not flag)


AnyTemplate = Annotated[
    Annotated[WorkflowTemplate, Tag("v1")] | Annotated[WorkflowTemplateV2, Tag("v2")],
    Discriminator(figure_version),
]


def with_charts(figure: FigureSpec, names: dict[str, str]) -> FigureSpec:
    """The figure drawing other charts: each layer and bracket follows `names`."""
    figure = figure.model_copy(deep=True)
    for panel in figure.panels:
        panel.dataset_ref = None
        for layer in panel.layers:
            if layer.chart_id is not None:
                layer.chart_id = names[layer.chart_id]
        for note in panel.annotations:
            if isinstance(note, BoundBracket):
                note.chart_id = names[note.chart_id]
    return figure


def upgrade_template(template: WorkflowTemplate) -> StoredTemplate:
    """The version 2 template that applies as a version 1 one does: each panel has its own table."""
    figure = upgrade_board(template.figure)
    for panel, recipe in zip(figure.panels, template.panels, strict=True):
        panel.annotations = list(recipe.bound_brackets)
    count = len(template.panels)
    return StoredTemplate(
        name=template.name,
        figure=with_charts(figure, {f"panel-{i}": chart_key(i) for i in range(count)}),
        charts=[
            TemplateChart(
                source=i,
                expected_unit=recipe.expected_unit,
                chart=recipe.chart,
                legacy_chart=recipe.legacy_chart,
                sample_field=recipe.sample_field,
                legacy_colors=recipe.legacy_colors,
            )
            for i, recipe in enumerate(template.panels)
        ],
        sources=[
            TemplateSource(columns=recipe.source_columns, plan=recipe.plan)
            for recipe in template.panels
        ],
        from_board=True,
        styles_every_group=True,
    )


def template_file(text: str) -> dict[str, Any]:
    """A stored template as a file: its recipe alone."""
    stored: dict[str, Any] = json.loads(text)
    stored.pop("snapshot", None)
    return stored


def parse_template(text: str) -> StoredTemplate:
    """A stored template of either version."""
    try:
        if figure_version(json.loads(text)) == "v1":
            return upgrade_template(WorkflowTemplate.model_validate_json(text))
        return StoredTemplate.model_validate_json(text)
    except ValidationError as error:
        raise later_version() from error


def small_image(png: bytes) -> str:
    """The figure as a small PNG for the difference view, in base64."""
    from PIL import Image

    with Image.open(io.BytesIO(png), formats=("PNG",)) as image:
        picture: Any = image.convert("RGBA")
    white = Image.new("RGBA", picture.size, "white")
    white.alpha_composite(picture)
    picture = white.convert("RGB")
    for width in (960, 640, 400):
        small = picture.copy()
        small.thumbnail((width, 2 * width))
        stream = io.BytesIO()
        # The default method averages the few colours of a figure's marks with its many greys.
        small.quantize(256, method=Image.Quantize.MAXCOVERAGE).save(
            stream, format="PNG", optimize=True
        )
        text = base64.b64encode(stream.getvalue()).decode("ascii")
        if len(text) <= MAX_IMAGE:
            return text
    return ""
