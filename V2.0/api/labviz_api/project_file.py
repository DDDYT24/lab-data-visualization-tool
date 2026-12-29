"""A whole project as one file, and that file as a new project.

The file holds what a person typed and decided: the tables, the steps that prepare them with their
undo and redo, and the settings of charts, figures and templates. Opening it computes and draws
all of it again, as for a new project, so nothing drawn or computed elsewhere enters the store.
The stored results travel only to be compared with.

A file may come from anyone. It is read as a reproduction bundle is: in memory within measured
limits, with exactly the entries its manifest calls for, and every recipe by a strict model.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import AfterValidator, BaseModel, Field, TypeAdapter, ValidationError, model_validator
from pydantic_core import from_json, to_json

from . import __version__, saved_work
from .artifacts import pack
from .figure_spec import AnyFigure, chart_ids, layer_ids, renamed_charts
from .models import MAX_PROJECT_DESCRIPTION_UTF8_BYTES
from .plan_notes import marked_plan
from .project_file_store import OpenedProject, ProjectRows, project_rows
from .refusals import PreparationError, later_version
from .render_plan import plan_bytes
from .reproduce import as_stored, compared, without_later_fields
from .reproduction_bundle import (
    MAX_CONTENT,
    MAX_FILE,
    BundleChart,
    BundleError,
    BundleRevision,
    BundleTable,
    Count,
    long_list,
    package_versions,
    packed,
    result_name,
    table_name,
    too_many_values,
    unpacked,
)
from .research_chart_render import draw_plan
from .research_charts import compute_chart
from .research_contract import ResearchModel
from .research_dataset import encode_raw
from .research_figure_board import panel_metadata
from .research_figure_jobs import draw_files
from .research_figure_sources import scientific_source
from .research_preparation import PreparationPlan, prepare
from .research_store import ResearchStore, snapshot, stored_view
from .research_template_store import insert_template
from .table_charts import requested, table_chart
from .workflow_template import AnyTemplate

LOGGER = logging.getLogger(__name__)
SUFFIX = ".labviz"
CONTENTS, README = "project.json", "README.txt"
#: The contents, a note, and at most a table for each revision and a result for each chart.
MOST_ENTRIES = 4000
ANY_TEMPLATE: TypeAdapter[AnyTemplate] = TypeAdapter(AnyTemplate)


#: More charts than these are more entries than a file has.
MOST_REVISIONS, MOST_FIGURES = 4000, 1000
#: Values in the contents, which hold no table. It is read in the service itself.
MOST_TOLD = 2_000_000


def _time(value: str) -> str:
    if len(value) > 40 or (time := datetime.fromisoformat(value)).tzinfo is None:
        raise ValueError("A time needs its zone.")
    try:
        # In the one form that LabViz writes: browsers read few of the others.
        return time.astimezone(UTC).isoformat()
    except OverflowError as error:
        raise ValueError("This time is out of range.") from error


def _description(value: str) -> str:
    if "\x00" in value or len(value.encode()) > MAX_PROJECT_DESCRIPTION_UTF8_BYTES:
        raise ValueError("A project cannot have this description.")
    return value


def _template(value: dict[str, Any]) -> dict[str, Any]:
    ANY_TEMPLATE.validate_json(json.dumps(value), extra="forbid")
    return value


Id = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Time = Annotated[str, AfterValidator(_time)]
#: As it is stored, of either version.
Template = Annotated[dict[str, Any], AfterValidator(_template)]


class FileRevision(BundleRevision):
    id: Id
    #: The revision before it, by its place in the list.
    parent: Count | None = None
    created_at: Time


class FileOrigin(ResearchModel):
    """The project that a chart of a figure was brought from."""

    project_id: Id
    chart_id: Id
    revision_id: Annotated[str, Field(max_length=128)]
    title: Annotated[str, Field(max_length=1000)]


class FileChart(BundleChart):
    id: Id
    created_at: Time
    origin: FileOrigin | None = Field(default=None, exclude_if=lambda value: value is None)


class FileFigure(ResearchModel):
    figure: AnyFigure
    created_at: Time
    #: The revision that the drawing of each panel names. A copied project has new revisions, but
    #: its drawings name those they were made of.
    drawn: list[Id | None] = Field(max_length=6)


class FileTemplate(ResearchModel):
    template: Template
    created_at: Time


class LeftOut(ResearchModel):
    """What the project has and the file does not."""

    #: The quick plot of an imported file, with its cleaning.
    quick_plot: bool = False
    #: Quick plots captured for figures, saved without the steps before them.
    panels: Count = 0
    #: The figures that show one of these.
    figures: Count = 0
    #: Frozen packages and reproduction bundles.
    outputs: Count = 0
    #: The templates that are saved without the results they were made with.
    templates: Count = 0
    #: The workbook the current data are linked to: its place on this computer is not told.
    workbook: str | None = None


class ProjectContents(ResearchModel):
    format: Literal["labviz-project"]
    schema_version: Literal[1]
    #: The LabViz and package versions that wrote the file.
    labviz_version: str
    packages: dict[str, str]
    title: Annotated[str, Field(max_length=1000)]
    description: Annotated[str, AfterValidator(_description)]
    tables: Count
    revisions: list[FileRevision] = long_list(max_length=MOST_REVISIONS)
    #: The current revision, and those that can be redone, by their places.
    head: Count | None
    future: list[Count] = long_list(max_length=MOST_REVISIONS)
    charts: list[FileChart] = long_list(max_length=MOST_ENTRIES)
    figures: list[FileFigure] = long_list(max_length=MOST_FIGURES)
    templates: list[FileTemplate] = long_list(max_length=MOST_FIGURES)

    @model_validator(mode="after")
    def check_references(self) -> ProjectContents:
        revisions, charts = len(self.revisions), {chart.id for chart in self.charts}
        current = [*([] if self.head is None else [self.head]), *self.future]
        if (
            len(charts) != len(self.charts)
            or len({revision.id for revision in self.revisions}) != revisions
            or any(r.parent is not None and r.parent >= at for at, r in enumerate(self.revisions))
            # Before anything is made as long as this number of the file says.
            or self.tables > revisions
            or {revision.table for revision in self.revisions} != set(range(self.tables))
            or any(place >= revisions for place in current)
            or len(set(current)) != len(current)
            or (self.head is None and self.future)
            or any(chart.kind == "classic" for chart in self.charts)
            or any((chart.revision or 0) >= revisions for chart in self.charts if chart.spec)
        ):
            raise ValueError("The tables and charts of the project do not fit together.")
        for item in self.figures:
            stacks = layer_ids(item.figure)
            if len(item.drawn) != len(stacks) or not charts.issuperset(
                key for stack in stacks for key in stack
            ):
                raise ValueError("A figure shows a chart that is not in the file.")
        return self

    def names(self) -> list[str]:
        """Every entry of the file. Names come from here, never from the file."""
        return [
            CONTENTS,
            README,
            *(table_name(index) for index in range(self.tables)),
            *(result_name(index) for index in range(len(self.charts))),
        ]


@dataclass
class ProjectFile:
    """A file that was read: its contents, and its other entries still as bytes."""

    contents: ProjectContents
    entries: dict[str, bytes]

    def result(self, index: int) -> Any:
        """A stored result. It is compared with, and never taken over."""
        try:
            return from_json(self.entries[result_name(index)], allow_inf_nan=False)
        except ValueError as error:
            raise unreadable() from error


def unreadable() -> PreparationError:
    return PreparationError(
        "project-file-unreadable", "This is not a LabViz project file, or it is damaged."
    )


def _strict[Model: BaseModel](model: type[Model], payload: bytes) -> Model:
    try:
        # Some models leave out what they do not know when a request is read.
        return model.model_validate_json(payload, extra="forbid")
    except ValidationError as error:
        raise unreadable() from error


# Writing


@dataclass
class Selected:
    """What of a project goes into its file."""

    charts: list[tuple[Any, dict[str, Any]]]
    figures: list[Any]
    left_out: LeftOut


def selected(store: ResearchStore, rows: ProjectRows, results: bool = True) -> Selected:
    """`results` False leaves the results of the charts unread, which are most of a project."""
    charts = []
    captured: set[str] = set()
    for row in rows.charts:
        if row["revision_id"] is not None:
            if results:
                charts.append((row, saved_work.chart_result(store.text(row["packed_sha256"]))))
            continue
        text = store.text(row["packed_sha256"])
        if table_chart(panel := saved_work.captured_panel(text)):
            charts.append((row, panel))
        else:
            captured.add(row["id"])
    stacks = [layer_ids(saved_work.figure(row["spec_json"])) for row in rows.figures]
    plans = [saved_work.table_plan(r["plan_json"]) for r in rows.revisions if r["id"] == rows.head]
    workbook = plans[0].workbook if plans else None
    figures = [
        row
        for row, stack in zip(rows.figures, stacks, strict=True)
        if captured.isdisjoint(key for layers in stack for key in layers)
    ]
    return Selected(
        charts,
        figures,
        LeftOut(
            quick_plot=rows.source.get("kind", "file") == "file",
            panels=len(captured),
            figures=len(rows.figures) - len(figures),
            outputs=rows.outputs,
            templates=sum(
                saved_work.template(row["spec_json"]).snapshot is not None for row in rows.templates
            ),
            workbook=workbook.file if workbook else None,
        ),
    )


def left_out(store: ResearchStore, project_id: str) -> LeftOut:
    return selected(store, project_rows(store, project_id), results=False).left_out


def write_project(store: ResearchStore, project_id: str) -> tuple[str, bytes]:
    """The title of a project, and its file."""
    rows = project_rows(store, project_id)
    chosen = selected(store, rows)
    entries: dict[str, bytes] = {}
    tables: dict[str, int] = {}
    places = {row["id"]: place for place, row in enumerate(rows.revisions)}
    revisions = []
    for row in rows.revisions:
        version = row["dataset_version_id"]
        if version not in tables:
            tables[version] = len(tables)
            raw = store.read_raw(project_id, row["id"])
            entries[table_name(tables[version])] = to_json(BundleTable.of(raw))
        revisions.append(
            FileRevision(
                id=row["id"],
                table=tables[version],
                plan=saved_work.table_plan(row["plan_json"]),
                parent=places.get(row["parent_id"]),
                created_at=row["created_at"],
            )
        )
    charts = []
    for place, (row, stored) in enumerate(chosen.charts):
        recipe: dict[str, Any]
        if made := table_chart(stored):
            entries[result_name(place)] = to_json(stored[made.key])
            recipe = {"kind": made.recipe, made.recipe: saved_work.table_request(stored)}
            title = stored["title"]
        else:
            entries[result_name(place)] = to_json(stored)
            recipe = {"kind": "research", "spec": saved_work.chart_spec(stored)}
            recipe["revision"] = places[row["revision_id"]]
            title = stored["spec"]["title"]
        origin = rows.origins.get(row["id"])
        charts.append(
            FileChart(
                id=row["id"],
                title=title,
                created_at=row["created_at"],
                origin=FileOrigin(**origin._asdict()) if origin else None,
                **recipe,
            )
        )
    contents = ProjectContents(
        format="labviz-project",
        schema_version=1,
        labviz_version=__version__,
        packages=package_versions(),
        title=rows.title,
        description=rows.description,
        tables=len(tables),
        revisions=revisions,
        head=None if rows.head is None else places[rows.head],
        future=[places[key] for key in rows.future],
        charts=charts,
        figures=[
            FileFigure(
                figure=saved_work.figure(row["spec_json"]),
                created_at=row["created_at"],
                drawn=_drawn(row),
            )
            for row in chosen.figures
        ],
        templates=[
            FileTemplate(
                # Without the picture it was saved with: the file holds none.
                template=saved_work.template_file(row["spec_json"]),
                created_at=row["created_at"],
            )
            for row in rows.templates
        ],
    )
    entries[CONTENTS] = contents.model_dump_json(indent=2).encode()
    entries[README] = _readme().encode()
    payload = packed(entries)
    if (
        len(payload) > MAX_FILE
        or len(entries) > MOST_ENTRIES
        or len(contents.revisions) > MOST_REVISIONS
        or max(len(contents.figures), len(contents.templates)) > MOST_FIGURES
        or sum(map(len, entries.values())) > MAX_CONTENT
        or too_many_values(entries[CONTENTS], MOST_TOLD)
        or any(map(too_many_values, entries.values()))
    ):
        raise PreparationError("project-file-size", "The project is too large for one file.")
    return rows.title, payload


def _drawn(row: Any) -> list[str | None]:
    panels = len(layer_ids(saved_work.figure(row["spec_json"])))
    named = list(json.loads(row["row_sets"]).values()) if row["row_sets"] else []
    if len(named) != panels:
        # Not drawn yet, or by a version that did not name them.
        return [None] * panels
    return [
        key.removeprefix("research:") if re.fullmatch(r"research:[0-9a-f]{32}", key) else None
        for key in named
    ]


def _readme() -> str:
    return f"""LabViz project / LabViz 项目

Open this file in LabViz {__version__} or later: "Open file" on the start page.
请在 LabViz {__version__} 或更新的版本中打开：开始页的“打开文件”。

project.json  the steps, charts, figures and templates / 处理步骤、图表、组合图与模板
tables/       all parsed rows, excluded ones too / 全部数据行，包括已排除的行
results/      the stored results, to compare with / 已保存的结果，用于比对
"""


# Opening


def read_project(payload: bytes) -> ProjectFile:
    if len(payload) > MAX_FILE:
        raise PreparationError("project-file-size", "The project is too large for one file.")
    try:
        entries = unpacked(payload, MOST_ENTRIES)
        if too_many_values(entries.get(CONTENTS, b""), MOST_TOLD):
            raise unreadable()
        told = from_json(entries.get(CONTENTS, b"null"), allow_inf_nan=False)
    except (BundleError, ValueError) as error:
        raise unreadable() from error
    if not isinstance(told, dict) or told.get("format") != "labviz-project":
        raise unreadable()
    try:
        contents = _strict(ProjectContents, entries[CONTENTS])
    except PreparationError:
        if _later(told):
            raise later_version() from None
        raise
    if set(entries) != set(contents.names()):
        raise unreadable()
    return ProjectFile(contents, entries)


def _later(told: dict[str, Any]) -> bool:
    """Whether a file that cannot be read says that a later version wrote it."""

    def number(version: Any) -> list[int]:
        return [int(part) for part in re.findall(r"\d{1,6}", str(version)[:40])[:3]]

    schema = told.get("schemaVersion")
    return (type(schema) is int and schema > 1) or (
        number(told.get("labvizVersion")) > number(__version__)
    )


@dataclass
class Differences:
    """The titles of charts whose numbers were others in the file, and of what is not there."""

    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


@dataclass
class Prepared:
    """A revision as it is stored, made where drawings are made."""

    plan: dict[str, Any]
    packed: bytes
    #: The table without its rows, and as the store keeps it where it was not told before.
    raw: dict[str, Any]
    dataset: Any
    #: What a chart is computed from, and what is shown of the current revision, where asked for.
    text: str | None
    view: str | None


@lru_cache(maxsize=1)
def _raw(table: bytes) -> dict[str, Any]:
    return _strict(BundleTable, table).raw()


def prepare_revision(
    table: bytes, plan: PreparationPlan, dataset: bool, text: bool, view: bool
) -> Prepared:
    """Read, prepare and pack one revision; the parts that are not asked for are left out."""
    try:
        raw = _raw(table)
        encoded = encode_raw(raw) if dataset else None
    except (ValueError, OverflowError) as error:
        raise unreadable() from error
    prepared = prepare(raw, plan)
    whole = snapshot(prepared)
    return Prepared(
        plan=prepared["plan"],
        packed=pack(whole),
        raw={name: raw[name] for name in ("namespace", "sources")},
        dataset=encoded,
        text=whole if text else None,
        view=stored_view(from_json(whole)) if view else None,
    )


def open_project(
    store: ResearchStore,
    project_id: str,
    file: ProjectFile,
    progress: Callable[[float], None],
    execution: AbstractContextManager[Any],
    draw: Callable[..., Any],
) -> Differences:
    """Fill a new project. Holds `execution` for the calculation of each chart; `draw` runs a
    function where drawings are made, and there the tables are prepared too, so that a long history
    keeps nobody from working."""
    contents, found = file.contents, Differences()
    into = OpenedProject(store, project_id)
    into.describe(contents.description)
    steps = len(contents.revisions) + len(contents.charts) + len(contents.figures)
    done = 0

    def step() -> None:
        nonlocal done
        done += 1
        progress(100 * done / (steps + 1))

    revisions = [uuid4().hex for _ in contents.revisions]
    names: dict[str, str] = {}
    sources: dict[str, dict[str, Any]] = {}
    of_revision: dict[int, list[int]] = {}
    for place, chart in enumerate(contents.charts):
        if chart.revision is not None:
            of_revision.setdefault(chart.revision, []).append(place)
    table, dataset = -1, None
    for at, revision in enumerate(contents.revisions):
        made = draw(
            prepare_revision,
            file.entries[table_name(revision.table)],
            revision.plan,
            dataset=revision.table != table,
            text=at in of_revision,
            view=at == contents.head,
        )
        if revision.table != table:
            table, dataset = revision.table, made.dataset
        parent = None if revision.parent is None else revisions[revision.parent]
        into.revision(
            revisions[at], parent, made.raw, dataset, made.plan, made.packed, revision.created_at
        )
        if made.view is not None:
            into.head(revisions[at], [revisions[key] for key in contents.future], made.view)
        step()
        # As it is read from the store, where charts are computed from it.
        prepared = from_json(made.text, cache_strings="all") if made.text else {}
        for place in of_revision.get(at, []):
            chart = contents.charts[place]
            assert chart.spec is not None
            try:
                with execution:
                    result = compute_chart(prepared, chart.spec)
                    plan = marked_plan(result)
                artifacts = draw(draw_plan, plan)
            except PreparationError as error:
                _refused(error)
                found.missing.append(_named(chart))
            else:
                names[chart.id] = uuid4().hex
                into.chart(
                    names[chart.id],
                    revisions[at],
                    result,
                    artifacts,
                    plan_bytes(plan),
                    chart.created_at,
                    _origin(chart),
                )
                computed = as_stored(result)
                sources[chart.id] = scientific_source(as_stored(result), revision.id)
                _compare(file, place, computed, found)
            step()
    for place, chart in enumerate(contents.charts):
        if asked := chart.counts or chart.survival:
            table_kind = requested(asked)
            try:
                with execution:
                    panel = table_kind.capture(asked)
            except PreparationError:
                found.missing.append(_named(chart))
            else:
                names[chart.id] = uuid4().hex
                into.panel(names[chart.id], panel, chart.created_at, _origin(chart))
                sources[chart.id] = panel
                _compare(file, place, as_stored(panel[table_kind.key]), found)
            step()
    for item in contents.figures:
        if not _figure(into, item, names, sources, draw):
            found.missing.append(item.figure.title or "-")
        step()
    for saved in contents.templates:
        text = json.dumps(saved.template, ensure_ascii=False)
        insert_template(store, project_id, uuid4().hex, text, saved.created_at)
    return found


def _refused(error: PreparationError) -> None:
    """Goes on where this version cannot draw something, and not where drawing was cut off."""
    if error.code == "export-stopped":
        raise error


def _named(chart: FileChart) -> str:
    return chart.title or chart.recipe


def _origin(chart: FileChart) -> dict[str, Any]:
    if chart.origin is None:
        return {}
    origin = chart.origin
    return {"origin": [origin.project_id, origin.chart_id, origin.revision_id, origin.title]}


def _compare(file: ProjectFile, place: int, computed: dict[str, Any], found: Differences) -> None:
    """Whether the numbers are those of the file; `computed` is a copy that may be changed."""
    chart, saved = file.contents.charts[place], file.result(place)
    try:
        without_later_fields(saved, computed)
        comparison = compared("", chart, saved, computed)
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as error:
        # The result of the file is no result; or the fault is ours, which only the log can tell.
        LOGGER.warning("A result of a project file cannot be compared", exc_info=error)
        raise unreadable() from error
    # Numbers that an older version told in another way are others too.
    if comparison.differences or comparison.retired:
        found.changed.append(_named(chart))


def _figure(
    into: OpenedProject,
    item: FileFigure,
    names: dict[str, str],
    sources: dict[str, dict[str, Any]],
    draw: Callable[..., Any],
) -> bool:
    spec = item.figure
    stacks, shown = layer_ids(spec), chart_ids(spec)
    if not names.keys() >= {key for stack in stacks for key in stack}:
        return False

    def panel(key: str, drawn: str | None) -> dict[str, Any]:
        source = sources[key]
        return source | {"revisionId": drawn} if drawn and "scientific" in source else source

    layers = [
        [panel(key, drawn) for key in stack]
        for stack, drawn in zip(stacks, item.drawn, strict=True)
    ]
    first = [panel(key, drawn) for key, drawn in zip(shown, item.drawn, strict=True)]
    try:
        artifacts, scene, _ = draw(draw_files, first, spec, layers)
    except PreparationError as error:
        _refused(error)
        return False
    renamed = renamed_charts(json.loads(spec.model_dump_json()), names)
    scene["panelMetadata"] = [
        metadata | {"chartId": names[metadata["chartId"]]}
        for metadata in panel_metadata(first, spec)
    ]
    into.figure(
        uuid4().hex,
        saved_work.figure(json.dumps(renamed)).model_dump_json(),
        artifacts,
        to_json(scene, ensure_ascii=False, round_trip=True).decode("utf-8"),
        item.created_at,
    )
    return True
