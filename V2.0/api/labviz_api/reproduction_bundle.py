"""One research figure as a file that LabViz's engine can compute again somewhere else.

The bundle holds what LabViz keeps: the parsed rows of each table, the preparation plans, the
chart and figure specs, and the stored results and drawings to compare with. Ids are those the
figure was drawn with, so a reproduction needs no renaming. `labviz_api.reproduce` runs it.

A bundle may come from anyone. It is read in memory within measured limits, its entries must be
exactly the ones its manifest calls for, and every recipe is parsed by a strict model. The rows
are JSON rather than Parquet, so that the size read is the size the data takes.
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
import zlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_core import from_json, to_json

from . import __version__, saved_work
from .figure_spec import AnyFigure, as_figure, layer_ids
from .refusals import PreparationError
from .research_charts import ScientificChartSpec
from .research_contract import Digest, ResearchModel
from .research_count_chart import CountChartRequest
from .research_dataset import LABELS, origins
from .research_figure_board import read_board
from .research_figure_sources import source
from .research_figure_store import artifact_row, read_panel_plan
from .research_preparation import PreparationPlan
from .research_store import ResearchStore
from .research_survival_chart import SurvivalChartRequest
from .saved_work import chart_spec, table_plan, table_request
from .table_charts import table_chart
from .table_rules import LIMITS

MANIFEST, README = "bundle.json", "README.txt"
MAX_FILE = 256 * 1024 * 1024
MAX_CONTENT = 1024 * 1024 * 1024
#: Values in one entry. A table of the most rows and columns has 13 million.
MAX_VALUES = 16_000_000
#: A manifest, a note, and at most a table, a result and a drawing for each chart.
MAX_ENTRIES = 200
#: What decides a computed or drawn number besides LabViz itself.
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "fonttools", "pillow")

#: As far as a whole number is exact in every program that reads the file.
Count = Annotated[int, Field(ge=0, le=2**53)]


class BundleError(ValueError):
    """The file is not a bundle this version can read."""


class BundleSource(ResearchModel):
    id: str
    name: str
    sha256: Digest
    bytes: Count


#: A list of a file that can be long: its first wrong item is enough, and telling of each would take
#: far more memory than the list.
def long_list(min_length: int | None = None, max_length: int | None = None) -> Any:
    return Field(fail_fast=True, min_length=min_length, max_length=max_length)


class BundleTable(ResearchModel):
    """Parsed rows as `research_dataset` keeps them: each row's id, its file and its line there."""

    namespace: str
    sources: list[BundleSource] = Field(min_length=1, max_length=LIMITS["filesPerImport"])
    columns: list[str] = long_list(min_length=1 + len(LABELS))
    ids: list[str] = long_list(min_length=1, max_length=LIMITS["aggregateRows"])
    source_ids: list[str] = long_list()
    source_rows: list[Count] = long_list()
    cells: list[Annotated[list[str], long_list()]] = long_list()

    @model_validator(mode="after")
    def check_shape(self) -> BundleTable:
        rows, known = len(self.ids), {item.id for item in self.sources}
        if (
            tuple(self.columns[-len(LABELS) :]) != LABELS
            or len(set(self.columns)) != len(self.columns)
            or len(self.columns) > LIMITS["columnsPerFile"] + len(LABELS)
            or {len(self.source_ids), len(self.source_rows), len(self.cells)} != {rows}
            or len(set(self.ids)) != rows
            or any(len(row) != len(self.columns) for row in self.cells)
            or not known.issuperset(self.source_ids)
        ):
            raise ValueError("The rows do not fit the table's columns and files.")
        return self

    @classmethod
    def of(cls, raw: dict[str, Any]) -> BundleTable:
        field = raw["columns"][0]
        places = [row["origins"][field][0] for row in raw["rows"]]
        return cls(
            namespace=raw["namespace"],
            sources=[BundleSource.model_validate(item) for item in raw["sources"]],
            columns=raw["columns"],
            ids=[row["id"] for row in raw["rows"]],
            source_ids=[place["sourceId"] for place in places],
            source_rows=[place["row"] for place in places],
            cells=[[row["cells"][name] for name in raw["columns"]] for row in raw["rows"]],
        )

    def raw(self) -> dict[str, Any]:
        fields = self.columns[: -len(LABELS)]
        return {
            "schemaVersion": 1,
            "namespace": self.namespace,
            "sources": [item.model_dump() for item in self.sources],
            "columns": self.columns,
            "rows": [
                {
                    "id": identifier,
                    "cells": dict(zip(self.columns, cells, strict=True)),
                    "origins": origins(fields, source_id, line),
                }
                for identifier, source_id, line, cells in zip(
                    self.ids, self.source_ids, self.source_rows, self.cells, strict=True
                )
            ],
        }


class BundleRevision(ResearchModel):
    """A prepared table: which rows, and what was done to them."""

    id: str
    table: Count
    plan: PreparationPlan


class BundleChart(ResearchModel):
    """`research` charts are computed from a revision, `counts` and `survival` charts from the
    cells of their grid.

    A `classic` panel was saved as it was drawn, without the steps before it, and is only named.
    """

    id: str
    kind: Literal["research", "counts", "survival", "classic"]
    title: str
    revision: Count | None = None
    spec: ScientificChartSpec | None = None
    counts: CountChartRequest | None = None
    #: Absent when empty: a bundle without survival charts stays readable by older versions.
    survival: SurvivalChartRequest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def recipe(self) -> str:
        """The chart type, or which other kind of panel it is."""
        return self.spec.kind if self.spec else self.kind

    @model_validator(mode="after")
    def check_recipe(self) -> BundleChart:
        recipes = ("revision", "spec", "counts", "survival")
        if [key for key in recipes if getattr(self, key) is not None] != {
            "research": ["revision", "spec"],
            "counts": ["counts"],
            "survival": ["survival"],
            "classic": [],
        }[self.kind]:
            raise ValueError("A chart's recipe does not fit its kind.")
        return self


class BundleManifest(ResearchModel):
    format: Literal["labviz-reproduction"]
    schema_version: Literal[1]
    #: The LabViz and package versions that wrote the bundle.
    labviz_version: str
    packages: dict[str, str]
    figure_created_at: str
    figure: AnyFigure
    charts: list[BundleChart]
    revisions: list[BundleRevision]
    tables: Count
    #: The panels whose stored drawing is in the bundle.
    drawings: list[str]

    @model_validator(mode="after")
    def check_references(self) -> BundleManifest:
        drawn = {key for stack in layer_ids(self.figure) for key in stack}
        keys = [chart.id for chart in self.charts]
        labels = {panel.label for panel in as_figure(self.figure).panels}
        if (
            len(set(keys)) != len(keys)
            or set(keys) != drawn
            or {c.revision for c in self.charts if c.revision is not None}
            != set(range(len(self.revisions)))
            or all(chart.kind == "classic" for chart in self.charts)
            or self.tables > len(self.revisions)
            or {revision.table for revision in self.revisions} != set(range(self.tables))
            or not labels.issuperset(self.drawings)
            or len(set(self.drawings)) != len(self.drawings)
        ):
            raise ValueError("The bundle's charts, tables and figure do not fit together.")
        return self

    def names(self) -> list[str]:
        """Every entry the bundle has. Names come from here, never from the file."""
        return [
            MANIFEST,
            README,
            *(table_name(i) for i in range(self.tables)),
            *(result_name(i) for i, c in enumerate(self.charts) if c.kind != "classic"),
            *(drawing_name(i) for i in range(len(self.drawings))),
        ]


def table_name(index: int) -> str:
    return f"tables/{index + 1}.json"


def result_name(index: int) -> str:
    return f"results/{index + 1}.json"


def drawing_name(index: int) -> str:
    return f"drawings/{index + 1}.json"


class Bundle:
    """A bundle that was read: its manifest, and its other entries still as bytes."""

    def __init__(self, manifest: BundleManifest, entries: dict[str, bytes]) -> None:
        self.manifest, self.entries = manifest, entries

    def table(self, index: int) -> dict[str, Any]:
        name = table_name(index)
        return parsed(BundleTable, name, self.entries[name]).raw()

    def stored(self, name: str) -> Any:
        """A stored result or drawing. It is compared with, and never computed from."""
        try:
            return from_json(self.entries[name], allow_inf_nan=False)
        except ValueError as error:
            raise BundleError(f"{name} is not valid JSON.") from error


def parsed[Model: BaseModel](model: type[Model], name: str, payload: bytes) -> Model:
    try:
        return model.model_validate_json(payload)
    except ValidationError as error:
        first = error.errors(include_url=False, include_input=False)[0]
        where = ".".join(map(str, first["loc"]))
        raise BundleError(f"{name} cannot be read: {where} {first['msg']}") from error


def package_versions() -> dict[str, str]:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "unknown"
    return found


def build_bundle(
    store: ResearchStore, project_id: str, board_id: str
) -> tuple[BundleManifest, bytes]:
    board = read_board(store, project_id, board_id)
    scene = json.loads(artifact_row(store, project_id, board_id, "scene_json")["scene_json"])
    figure = saved_work.figure(json.dumps(board["spec"]))
    stacks = layer_ids(figure)
    charts: list[BundleChart] = []
    revisions: dict[str, BundleRevision] = {}
    tables: dict[str, int] = {}
    entries: dict[str, bytes] = {}
    # A copied project has new revision ids, but its drawings state the ones they were made with.
    # The first scenes, one flat list of rows, do not: their charts keep the project's ids.
    row_sets = scene["panelRowSets"].values() if "panelRowSets" in scene else [""] * len(stacks)
    drawn = {
        key: rows.removeprefix("research:")
        for stack, rows in zip(stacks, row_sets, strict=True)
        for key in stack
    }
    for key in dict.fromkeys(key for stack in stacks for key in stack):
        panel = source(store, project_id, key)
        if computed := panel.get("scientific"):
            identifier = panel["revisionId"]
            if identifier not in revisions:
                row = store.read_revision(project_id, identifier)
                table = row["dataset_version_id"]
                if table not in tables:
                    tables[table] = len(tables)
                    raw = store.read_raw(project_id, identifier)
                    entries[table_name(tables[table])] = to_json(BundleTable.of(raw))
                revisions[identifier] = BundleRevision(
                    id=drawn[key] or identifier,
                    table=tables[table],
                    plan=table_plan(row["plan_json"]),
                )
            chart = BundleChart(
                id=key,
                kind="research",
                title=panel["title"],
                revision=list(revisions).index(identifier),
                spec=chart_spec(computed),
            )
        elif made := table_chart(panel):
            computed = panel[made.key]
            asked: dict[str, Any] = {made.recipe: table_request(panel)}
            chart = BundleChart(
                id=key,
                kind=made.recipe,
                title=panel["title"],
                **asked,
            )
        else:
            chart = BundleChart(id=key, kind="classic", title=panel["title"])
        if chart.kind != "classic":
            entries[result_name(len(charts))] = to_json(computed)
        charts.append(chart)
    if all(chart.kind == "classic" for chart in charts):
        raise PreparationError(
            "bundle-classic", "Classic panels were saved without the steps that made them."
        )
    drawings: list[str] = []
    # Panels share colours and axes, so a figure is drawn again whole or not at all.
    if all(chart.kind != "classic" for chart in charts):
        for placed in as_figure(figure).panels:
            try:
                plan = read_panel_plan(store, project_id, board_id, placed.label)
            except PreparationError as error:
                # Figures saved by older versions have no stored drawing data.
                if error.code != "figure-plan-missing":
                    raise
                continue
            entries[drawing_name(len(drawings))] = plan
            drawings.append(placed.label)
    manifest = BundleManifest(
        format="labviz-reproduction",
        schema_version=1,
        labviz_version=__version__,
        packages=package_versions(),
        figure_created_at=board["createdAt"],
        figure=figure,
        charts=charts,
        revisions=list(revisions.values()),
        tables=len(tables),
        drawings=drawings,
    )
    entries[MANIFEST] = manifest.model_dump_json(indent=2).encode()
    entries[README] = readme().encode()
    payload = packed(entries)
    if (
        len(payload) > MAX_FILE
        or sum(map(len, entries.values())) > MAX_CONTENT
        or any(map(too_many_values, entries.values()))
    ):
        raise PreparationError("bundle-size", "The figure's data are too large for a bundle.")
    return manifest, payload


def too_many_values(content: bytes, most: int | None = None) -> bool:
    """Small values such as `[]` take far more memory once parsed than in the file."""
    return sum(map(content.count, (b",", b"[", b"{"))) > (most or MAX_VALUES)


def packed(entries: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, content in sorted(entries.items()):
            info = zipfile.ZipInfo(name)  # No time, so the same figure gives the same file.
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return stream.getvalue()


def readme() -> str:
    return f"""LabViz reproduction bundle / 复现包

This file contains the complete parsed data tables behind one figure, including columns the figure
does not use and rows that were excluded.
本文件包含该图所用数据表的全部内容，包括图中未用到的列和已排除的行。

To compute the figure again / 重新计算这张图 (Python 3.12 or 3.13):

  git clone --branch v{__version__} https://github.com/DDDYT24/lab-data-visualization-tool.git
  cd lab-data-visualization-tool/V2.0/api
  python -m venv .venv
  .venv\\Scripts\\activate           (Windows)
  source .venv/bin/activate        (macOS, Linux)
  python -m pip install --require-hashes -r requirements.lock.txt
  python -m labviz_api.reproduce <this file>

bundle.json   the figure, its charts and the preparation of each table / 图、图表与数据准备步骤
tables/       the parsed rows / 解析后的数据行
results/      the stored results, to compare with / 已保存的结果，用于比对
drawings/     the stored drawing data, to compare with / 已保存的绘图数据，用于比对
"""


def read_bundle(path: Path) -> Bundle:
    if path.stat().st_size > MAX_FILE:
        raise BundleError("The file is larger than a bundle can be.")
    entries = unpacked(path.read_bytes())
    if MANIFEST not in entries:
        raise BundleError("The file is not a LabViz reproduction bundle.")
    manifest = parsed(BundleManifest, MANIFEST, entries[MANIFEST])
    if set(entries) != set(manifest.names()):
        raise BundleError("The bundle's entries are not the ones its manifest calls for.")
    return Bundle(manifest, entries)


def unpacked(payload: bytes, most: int = MAX_ENTRIES) -> dict[str, bytes]:
    """The entries of a file as `packed` writes it, whoever wrote it."""
    check_directory(payload, most)
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            return read_entries(archive)
    except BundleError:
        raise
    # A damaged file list also gives offsets, names and fields that cannot be read.
    except (
        zipfile.BadZipFile,
        zlib.error,
        struct.error,
        EOFError,
        RuntimeError,
        OSError,
        ValueError,
    ) as error:
        raise BundleError("The file is not a readable ZIP.") from error


def check_directory(payload: bytes, most: int) -> None:
    """Refuse a file list too long to read: `zipfile` reads all of it on opening."""
    end = payload[-22:]
    if len(end) < 22 or end[:4] != b"PK\x05\x06" or payload[-42:-38] == b"PK\x06\x07":
        raise BundleError("The file is not a ZIP as LabViz writes it.")
    entries, size = struct.unpack("<HI", end[10:16])
    if entries > most or size > most * 256:
        raise BundleError("The file has too many entries.")


def read_entries(archive: zipfile.ZipFile) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    left = MAX_CONTENT
    for info in archive.infolist():
        if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
            raise BundleError("The file uses a compression bundles do not use.")
        if info.filename in entries:
            raise BundleError("The file has two entries of one name.")
        with archive.open(info) as stream:
            # The size an entry claims is not trusted; what comes out is counted.
            content = stream.read(left + 1)
        left -= len(content)
        if left < 0 or too_many_values(content):
            raise BundleError("The bundle's content is too large.")
        entries[info.filename] = content
    return entries
