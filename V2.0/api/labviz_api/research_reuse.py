"""Data-free workflow recipes and transactional replacement-data application."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import pandas as pd
else:
    pd = scientific_module("pandas")

import copy
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn
from uuid import uuid4

from .artifacts import MEDIA_TYPES, remember
from .engine.layers import LAYERS
from .engine.stats.methods import METHODS
from .engine.stats.methods.base import WITHIN_GROUPS
from .figure_spec import (
    BoundBracket,
    FigureBoardSpec,
    FigureSpec,
    as_figure,
    chart_ids,
    layer_ids,
    parse_figure,
)
from .models import ChartSpec
from .plan_notes import marked_plan
from .processing import ProcessingError
from .refusals import PreparationError
from .render_plan import plan_bytes
from .research_chart_render import COLORS, draw_plan
from .research_charts import ScientificChartSpec, compute_chart, saved_chart_spec
from .research_dataset import encode_raw
from .research_figure_board import artifact_row, insert_artifacts
from .research_figure_render import render_board
from .research_figure_sources import digest, legacy_snapshot, scientific_source, source
from .research_preparation import PreparationPlan, TableStep, prepare
from .research_store import ResearchStore
from .result_difference import difference, result_facts
from .workflow_template import (
    StoredTemplate,
    TemplateChart,
    TemplateSnapshot,
    TemplateSource,
    WorkflowTemplate,
    WorkflowTemplateV2,
    chart_key,
    parse_template,
    small_image,
    with_charts,
)


def now() -> str:
    return datetime.now(UTC).isoformat()


def install_reuse(store: ResearchStore) -> None:
    with store.connect() as c:
        c.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS research_templates (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          spec_json TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS research_workflow_drafts (
          project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
          token TEXT NOT NULL UNIQUE, expected_revision TEXT, payload_json TEXT NOT NULL,
          created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS research_output_drafts (
          project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
          token TEXT NOT NULL UNIQUE,
          board_id TEXT NOT NULL REFERENCES research_figure_boards(id) ON DELETE CASCADE,
          created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS research_outputs (
          id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          board_id TEXT NOT NULL REFERENCES research_figure_boards(id) ON DELETE CASCADE,
          manifest_json TEXT NOT NULL, notes_json TEXT NOT NULL, zip_blob BLOB NOT NULL,
          sha256 TEXT NOT NULL, created_at TEXT NOT NULL);
        COMMIT;
        """)


def save_template(
    store: ResearchStore, project_id: str, spec: WorkflowTemplate | WorkflowTemplateV2
) -> dict[str, Any]:
    recipes = spec.panels if isinstance(spec, WorkflowTemplate) else spec.sources
    if any(
        step.kind == "chart_table"
        for recipe in recipes
        if recipe.plan is not None
        for step in recipe.plan.steps
    ):
        raise_count_table()
    identifier, text, created = uuid4().hex, spec.model_dump_json(), now()
    with store.connect() as c:
        c.execute(
            "INSERT INTO research_templates (id,project_id,spec_json,created_at) VALUES (?,?,?,?)",
            (identifier, project_id, text, created),
        )
    return template_view(identifier, text, created)


def template_view(identifier: str, text: str, created: str) -> dict[str, Any]:
    """A template as the list shows it: its tables and the panels each one fills."""
    spec = parse_template(text)
    return {
        "id": identifier,
        "createdAt": created,
        "name": spec.name,
        "sources": [
            {"columns": table.columns, "panels": panels_of(spec, table=index)}
            for index, table in enumerate(spec.sources)
        ],
        "hasResults": spec.snapshot is not None,
        # A version 1 template is filled from one file, as it always was.
        "oneFile": spec.styles_every_group,
    }


def title_of(recipe: TemplateChart) -> str:
    chart = recipe.chart or recipe.legacy_chart
    assert chart is not None
    return chart.title


def panels_of(
    spec: WorkflowTemplateV2, *, table: int | None = None, chart: int | None = None
) -> list[str]:
    """The labels of the panels that draw a chart, or any chart of a table."""
    keys = {
        chart_key(i) for i, recipe in enumerate(spec.charts) if recipe.source == table or i == chart
    }
    return [
        panel.label
        for panel, stack in zip(spec.figure.panels, layer_ids(spec.figure), strict=True)
        if keys & set(stack)
    ]


def raise_count_table() -> NoReturn:
    """Counts and survival times belong to one table; a template could never be applied."""
    raise PreparationError(
        "template-count-table", "Templates cannot be made from a counts or survival table."
    )


def scientific_recipe(panel: dict[str, Any], table: int) -> TemplateChart:
    science = panel["scientific"]
    chart = saved_chart_spec(science)
    analysis, compared = science.get("analysis"), []
    family = METHODS[chart.test.method].family if chart.test else None
    if chart.test and chart.comparison_order and family == "two_groups":
        # The only two groups were not chosen among others: two other names replace them.
        if len(chart.comparison_order) == 2:
            compared, chart.test.groups = chart.test.groups, []
    elif (
        analysis
        and chart.test
        and not chart.test.groups
        and family in {"one_sample", "two_groups", "paired_readings", "association"}
    ):
        compared = [group["group"] for group in analysis["groups"]]
    return TemplateChart(
        source=table,
        expected_unit=panel["unit"],
        chart=chart,
        compared_groups=compared,
    )


def legacy_recipe(panel: dict[str, Any], table: int, palette: str) -> TemplateChart:
    from .render_contract import chart_series_color

    colors = ["#20252d", "#5b616b", "#858b94", "#b0b4ba"] if palette == "grayscale" else COLORS
    chart = ChartSpec.model_validate(panel["legacySpec"])
    saved_colors: list[dict[str, str | int | None]] = []
    for i, analysis in enumerate(panel["analysis"]["series"]):
        series_index = next(j for j, s in enumerate(chart.series) if s.field == analysis["field"])
        saved_colors.append(
            {
                "series": series_index,
                "group": None if analysis["group"] is None else str(analysis["group"]),
                "color": panel.get("seriesColors", {}).get(
                    analysis["label"],
                    chart_series_color(
                        configured_color=colors[series_index % len(colors)],
                        grayscale=palette == "grayscale",
                        grouped=bool(chart.group_field),
                        index=i,
                    ),
                ),
            }
        )
    return TemplateChart(
        source=table,
        expected_unit=panel["unit"],
        legacy_chart=chart,
        sample_field=panel.get("sampleField"),
        legacy_colors=saved_colors,
    )


def template_from_board(
    store: ResearchStore, project_id: str, board_id: str, name: str
) -> StoredTemplate:
    with store.connect() as c:
        board = c.execute(
            "SELECT spec_json FROM research_figure_boards WHERE project_id=? AND id=?",
            (project_id, board_id),
        ).fetchone()
        if board is None:
            raise PreparationError("figure-not-found", "Choose a saved figure.")
        stored = parse_figure(board["spec_json"])
        figure = as_figure(stored)
        keys = list(dict.fromkeys(key for stack in layer_ids(figure) for key in stack))
        panels = [source(c, project_id, key) for key in keys]
        if any("countChart" in panel or "survivalChart" in panel for panel in panels):
            raise_count_table()
        for placed, stack in zip(figure.panels, layer_ids(figure), strict=True):
            if any(
                isinstance(note, BoundBracket) and note.chart_id not in stack
                for note in placed.annotations
            ):
                raise PreparationError(
                    "bracket-chart", "The bracket must reference the panel chart."
                )
        # Panels of one revision share its table.
        tables: dict[str, int] = {}
        sources: list[TemplateSource] = []
        charts: list[TemplateChart] = []
        for panel in panels:
            revision_id = panel["revisionId"]
            if revision_id not in tables:
                tables[revision_id] = len(sources)
                sources.append(
                    table_recipe(store, c, project_id, revision_id)
                    if "scientific" in panel
                    else TemplateSource(columns=panel["frame"]["columns"])
                )
            table = tables[revision_id]
            charts.append(
                scientific_recipe(panel, table)
                if "scientific" in panel
                else legacy_recipe(panel, table, figure.palette.categorical)
            )
        facts = [
            result_facts(panel["scientific"]) if "scientific" in panel else None for panel in panels
        ]
    return StoredTemplate(
        name=name,
        figure=with_charts(figure, {key: chart_key(i) for i, key in enumerate(keys)}),
        charts=charts,
        sources=sources,
        from_board=isinstance(stored, FigureBoardSpec),
        snapshot=TemplateSnapshot(
            charts=facts,
            image=small_image(artifact_row(store, project_id, board_id, "png")["png"]),
        ),
    )


def table_recipe(store: ResearchStore, c: Any, project_id: str, revision_id: str) -> TemplateSource:
    plan = PreparationPlan.model_validate_json(
        store.revision(c, project_id, revision_id)["plan_json"]
    )
    plan.exclusions = []
    # Other data have not come from this workbook or Prism file.
    plan.workbook = None
    for step in plan.steps:
        if isinstance(step, TableStep):
            step.origin = step.struck_reason = None
    columns = store.raw(c, project_id, revision_id)["columns"]
    return TemplateSource(
        columns=[column for column in columns if not column.startswith("__labviz_")], plan=plan
    )


def template_text(store: ResearchStore, project_id: str, template_id: str) -> str:
    with store.connect() as c:
        row = c.execute(
            "SELECT spec_json FROM research_templates WHERE project_id=? AND id=?",
            (project_id, template_id),
        ).fetchone()
    if row is None:
        raise PreparationError(
            "template-not-found", "This template is not available in the project."
        )
    return str(row["spec_json"])


def group_mapping(plan: PreparationPlan, mapping: dict[str, str]) -> dict[str, str]:
    # A table's groups are named by their first columns, so they follow those columns' new names.
    groups: dict[str, str] = {}
    for step in plan.model_dump()["steps"]:
        for block in step.get("blocks", []):
            groups[block["label"]] = mapping.get(block["columns"][0], block["label"])
    return groups


def level_mapping(plan: PreparationPlan, mapping: dict[str, str]) -> dict[str, str]:
    # Levels of factor B that a reshape made from column names follow those columns' new names.
    return {
        field: mapping[field]
        for step in plan.model_dump()["steps"]
        if step["kind"] == "wide_to_long" and step["nameField"] == plan.mapping.factor_b
        for field in step["fields"]
        if field in mapping
    }


def map_plan(plan: PreparationPlan, mapping: dict[str, str]) -> PreparationPlan:
    value = plan.model_dump()
    labels_by_field: dict[str, dict[str, str]] = {}
    for role, field in value["mapping"].items():
        # Units are values, not columns.
        if role not in {"defaultUnit", "xUnit"} and field:
            value["mapping"][role] = mapping.get(field, field)
    for step in value["steps"]:
        # Reshapes turn column names into cell values. Track these labels while
        # their generated field is present, using the original recipe's field names.
        if step["kind"] == "wide_to_long":
            for field in step["fields"]:
                labels_by_field.pop(field, None)
            labels_by_field[step["nameField"]] = {
                field: mapping[field] for field in step["fields"] if field in mapping
            }
        elif step["kind"] == "long_to_wide":
            labels_by_field = {
                field: labels
                for field, labels in labels_by_field.items()
                if field in step["indexFields"]
            }
        elif step["kind"] == "table_to_long":
            groups = {}
            for block in step["blocks"]:
                for field in block["columns"]:
                    labels_by_field.pop(field, None)
                label = block["label"]
                groups[label] = mapping.get(block["columns"][0], label)
                block["label"] = groups[label]
                block["columns"] = [mapping.get(field, field) for field in block["columns"]]
            labels_by_field["group"] = groups
        elif step["kind"] == "filter" and step["field"] in labels_by_field:
            labels = labels_by_field[step["field"]]
            step["values"] = [labels.get(value, value) for value in step["values"]]
        for key in ("field", "valueField", "unitField", "limitField", "nameField", "rowField"):
            if step.get(key):
                step[key] = mapping.get(step[key], step[key])
        for key in ("fields", "indexFields"):
            if key in step:
                step[key] = [mapping.get(field, field) for field in step[key]]
    return PreparationPlan.model_validate(value)


def legacy_replacement(
    recipe: TemplateChart, raw: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    assert recipe.legacy_chart is not None
    chart = copy.deepcopy(recipe.legacy_chart.model_dump(mode="json", by_alias=True))
    for axis in ("xAxis", "yAxis"):
        chart[axis]["field"] = mapping.get(chart[axis]["field"], chart[axis]["field"])
    for series in chart["series"]:
        series["field"] = mapping.get(series["field"], series["field"])
    if chart["groupField"]:
        chart["groupField"] = mapping.get(chart["groupField"], chart["groupField"])
    for option in ("uncertainty", "secondaryYAxis"):
        key = "errorField" if option == "uncertainty" else "field"
        if chart[option].get(key):
            chart[option][key] = mapping.get(chart[option][key], chart[option][key])
    frame = pd.DataFrame([r["cells"] for r in raw["rows"]])
    numeric = [s["field"] for s in chart["series"]]
    if chart["uncertainty"].get("errorField"):
        numeric.append(chart["uncertainty"]["errorField"])
    for field in numeric:
        if field not in frame:
            raise PreparationError("template-field", f"Map the missing field: {field}", field=field)
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    x = chart["xAxis"]["field"]
    if x in frame and pd.to_numeric(frame[x], errors="coerce").notna().all():
        frame[x] = pd.to_numeric(frame[x])

    class Replacement:
        def get_workspace(self, _: str) -> dict[str, Any]:
            return {"chart": chart, "decisions": [], "quality": {}, "preview": {}}

        def load_chart_dataframe(self, _: str) -> Any:
            return frame

        def load_quality_dataframe(self, _: str) -> Any:
            return frame

    sample = mapping.get(recipe.sample_field, recipe.sample_field) if recipe.sample_field else None
    result = legacy_snapshot(Replacement(), "replacement", 1, sample, raw["namespace"])
    result["seriesColors"] = {}
    for a in result["analysis"]["series"]:
        i = next(i for i, s in enumerate(chart["series"]) if s["field"] == a["field"])
        group = None if a["group"] is None else str(a["group"])
        saved = next(
            (s for s in recipe.legacy_colors if s["series"] == i and s["group"] == group), None
        )
        result["seriesColors"][a["label"]] = (
            saved["color"]
            if saved
            else COLORS[int(hashlib.sha256(str(group).encode()).hexdigest()[:8], 16) % len(COLORS)]
        )
    result["resultSha256"] = digest({k: v for k, v in result.items() if k != "resultSha256"})
    return result


def refusal_view(error: Exception) -> dict[str, Any] | None:
    """The code and values the browser words; other errors carry only their message."""
    if not isinstance(error, PreparationError | ProcessingError):
        return None
    return {"code": error.code, "params": error.params}


@dataclass(frozen=True)
class NewTable:
    """The new data for one of a template's tables, and what its columns are called now."""

    raw: dict[str, Any]
    mapping: dict[str, str]


#: What a bracket's test refuses when the new data no longer has the comparison it marks.
COMPARISON_GONE = {
    "stats-unknown-group",
    "stats-choose-groups",
    "stats-needs-groups",
    "stats-needs-factor",
    "stats-empty-cell",
    "stats-too-few",
    "stats-mixed-readings",
}


class Renames:
    """New names of the groups and factor B levels that the old data took from its columns."""

    def __init__(self, plan: PreparationPlan, mapping: dict[str, str]) -> None:
        self.groups = group_mapping(plan, mapping)
        self.levels = level_mapping(plan, mapping)

    def group(self, label: Any) -> Any:
        return self.groups.get(label, label)

    def level(self, label: Any) -> Any:
        return self.levels.get(str(label), label)


def renamed_chart(
    recipe: TemplateChart, renames: Renames, prepared: dict[str, Any], *, style_every_group: bool
) -> ScientificChartSpec:
    """The chart's recipe with the new data's names."""
    assert recipe.chart is not None
    chart = recipe.chart.model_dump()
    clustered = LAYERS[recipe.chart.kind].x_axis == "groupFactorB"
    field = "factorB" if clustered else "group"
    if not clustered:
        for style in chart["categoryStyles"]:
            style["group"] = renames.group(style["group"])
    found = {o["group"] for o in prepared["observations"] if o["exclusionReason"] is None}
    if normalise := chart.get("normalise"):
        normalise["control"] = renames.group(normalise["control"])
    if test := chart.get("test"):
        test["groups"] = [renames.group(group) for group in test["groups"]]
        test["control"] = renames.group(test["control"])
        compared = [renames.group(group) for group in recipe.compared_groups]
        # Data whose groups have other names are compared as a new chart of them would be. Groups
        # the test names itself are kept, under their new names.
        if (
            compared
            and set(compared) <= found
            and (compared != recipe.compared_groups or set(compared) != found)
        ):
            test["groups"] = compared
    if marks := chart.get("marks"):
        marks["control"] = renames.group(marks["control"])
    if table := chart.get("conditions"):
        for part in (table, *table["rows"]):
            part["groups"] = [renames.group(group) for group in part["groups"]]
        # Nobody has said what other groups were given, so the axis names them instead.
        if not found <= set(table["groups"]):
            del chart["conditions"]
    if isinstance(order := chart.get("levelOrder"), list):
        chart["levelOrder"] = [renames.level(level) for level in order]
    for key in ("groupOrder", "comparisonOrder"):
        if isinstance(order := chart.get(key), list):
            chart[key] = [renames.group(group) for group in order]
    if style_every_group:
        known = {style["group"] for style in chart["categoryStyles"]}
        groups = {o[field] for o in prepared["observations"]}
        for group in sorted(groups - known, key=lambda x: (x is not None, x or "")):
            code = int(hashlib.sha256(str(group).encode()).hexdigest()[:8], 16)
            chart["categoryStyles"].append(
                {"group": group, "color": COLORS[code % len(COLORS)], "marker": "o"}
            )
    return ScientificChartSpec.model_validate(chart)


def follow_names(note: BoundBracket, renames: Renames) -> None:
    """Point a bracket at the same comparison under the new data's names."""
    if note.comparison_method in WITHIN_GROUPS or (
        note.method in METHODS and METHODS[note.method].family == "paired_readings"
    ):
        note.at = renames.group(note.at)
        if note.comparison_method in WITHIN_GROUPS:
            note.pair = [renames.level(level) for level in note.pair]
    else:
        note.pair = [renames.group(group) for group in note.pair]
        if note.comparison_method == "per_time":
            note.at = renames.level(note.at)


def brackets_of(figure: FigureSpec, key: str) -> list[BoundBracket]:
    return [
        note
        for panel in figure.panels
        for note in panel.annotations
        if isinstance(note, BoundBracket) and note.chart_id == key
    ]


def chart_on(
    recipe: TemplateChart,
    renames: Renames,
    prepared: dict[str, Any],
    brackets: list[BoundBracket],
    *,
    style_every_group: bool = False,
) -> dict[str, Any]:
    """The result of the chart on other data; the figure's brackets on it follow their names."""
    chart = renamed_chart(recipe, renames, prepared, style_every_group=style_every_group)
    for note in brackets:
        follow_names(note, renames)
    try:
        result = compute_chart(prepared, chart)
    except PreparationError as error:
        if brackets and error.code in COMPARISON_GONE:
            raise PreparationError(
                "bracket-result-gone",
                "Replacement data no longer holds the selected comparison.",
            ) from error
        raise
    if result["unit"] != recipe.expected_unit:
        raise PreparationError(
            "template-unit",
            f"Expected {recipe.expected_unit}; got {result['unit']}. "
            "Add an explicit conversion to the recipe.",
            expected=recipe.expected_unit,
            found=result["unit"],
        )
    for note in brackets:
        # Missing readings turn a repeated-measures ANOVA into the mixed model, and
        # complete ones turn it back.
        if chart.test is not None and (
            note.method == chart.test.method
            or (note.method, chart.test.method) == ("mixed_model", "repeated_anova")
        ):
            note.method = result["analysis"]["method"]
    return result


def preview_template(
    store: ResearchStore,
    project_id: str,
    spec: StoredTemplate,
    tables: list[NewTable],
    expected: str | None,
) -> dict[str, Any]:
    """Draw the template from new data, one table for each of its sources."""
    for old, new in zip(spec.sources, tables, strict=True):
        if set(new.mapping) - set(old.columns) or any(
            not value.strip() for value in new.mapping.values()
        ):
            raise PreparationError(
                "template-mapping", "Map only listed source columns to non-empty replacement names."
            )
    reports: list[dict[str, Any]] = []
    ready: list[dict[str, Any]] = []
    spec = spec.model_copy(deep=True)
    prepared: dict[int, dict[str, Any]] = {}
    for i, recipe in enumerate(spec.charts):
        table = tables[recipe.source]
        report: dict[str, Any] = {
            "panel": ", ".join(panels_of(spec, chart=i)),
            "title": title_of(recipe),
            "unit": recipe.expected_unit,
            "difference": None,
        }
        try:
            if recipe.chart is not None:
                plan = spec.sources[recipe.source].plan
                assert plan is not None
                if recipe.source not in prepared:
                    prepared[recipe.source] = prepare(table.raw, map_plan(plan, table.mapping))
                renames = Renames(plan, table.mapping)
                result = chart_on(
                    recipe,
                    renames,
                    prepared[recipe.source],
                    brackets_of(spec.figure, chart_key(i)),
                    style_every_group=spec.styles_every_group,
                )
                kind, count = "scientific", len(result["points"])
                styles = result["spec"]["categoryStyles"]
                before = spec.snapshot.charts[i] if spec.snapshot else None
                report["difference"] = difference(
                    before, result_facts(result), renames.group, renames.level
                )
            else:
                result = legacy_replacement(recipe, table.raw, table.mapping)
                kind, count = "legacy", len(result["rows"])
                styles = result.get("seriesColors", {})
            ready.append({"index": i, "kind": kind, "source": recipe.source, "result": result})
            report |= {
                "status": "ready",
                "observations": count,
                "styles": styles,
                "message": "Ready. Review source identity, QC and declared units before applying.",
                "refusal": None,
            }
        except (PreparationError, ProcessingError, ValueError, KeyError) as error:
            report |= {
                "status": "blocked",
                "observations": 0,
                "styles": [],
                "message": str(error),
                "refusal": refusal_view(error),
            }
        reports.append(report)
    figure_error, figure_refusal, image = None, None, None
    if len(ready) == len(spec.charts):
        loaded = {
            chart_key(entry["index"]): scientific_source(
                entry["result"], f"preview-{entry['source']}"
            )
            if entry["kind"] == "scientific"
            else entry["result"]
            for entry in ready
        }
        try:
            figure = spec.bind_figure([chart_key(i) for i in range(len(spec.charts))])
            image = small_image(draw_figure(loaded, figure)[0]["png"])
        except (PreparationError, ValueError) as error:
            figure_error, figure_refusal = str(error), refusal_view(error)
    token = uuid4().hex
    # Tables read from one file share it.
    files = list({id(table.raw): table.raw for table in tables}.values())
    payload = {
        "files": files,
        "fileOf": [next(i for i, raw in enumerate(files) if raw is t.raw) for t in tables],
        "prepared": {str(key): value for key, value in prepared.items()},
        "ready": ready,
        "template": spec.model_dump(exclude={"snapshot"}),
        "reports": reports,
        "figureError": figure_error,
    }
    with store.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        store.check_head(c, project_id, expected)
        c.execute(
            (
                "INSERT INTO research_workflow_drafts "
                "(project_id,token,expected_revision,payload_json,created_at) "
                "VALUES (?,?,?,?,?) ON "
                "CONFLICT(project_id) DO UPDATE SET token=excluded.token,expected_revision=ex"
                "cluded.expected_revision,payload_json=excluded.payload_json,created_at=exclu"
                "ded.created_at"
            ),
            (project_id, token, expected, json.dumps(payload, allow_nan=False), now()),
        )
    return {
        "token": token,
        "expectedRevision": expected,
        "panels": reports,
        "readyCount": len(ready),
        "figureReady": len(ready) == len(spec.charts) and figure_error is None,
        "figureError": figure_error,
        "figureRefusal": figure_refusal,
        "imageBefore": (spec.snapshot.image or None) if spec.snapshot else None,
        "imageAfter": image or None,
    }


def draw_figure(
    loaded: dict[str, dict[str, Any]], figure: FigureBoardSpec | FigureSpec
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Draw a figure from its charts' sources, as saving a layout does."""
    layers = [[loaded[key] for key in stack] for stack in layer_ids(figure)]
    return render_board([loaded[key] for key in chart_ids(figure)], figure, layers=layers)


def apply_template(
    store: ResearchStore, project_id: str, token: str, expected: str | None
) -> dict[str, Any]:
    with store.connect() as c:
        draft = c.execute(
            "SELECT * FROM research_workflow_drafts WHERE project_id=? AND token=?",
            (project_id, token),
        ).fetchone()
    if (
        draft is None
        or draft["expected_revision"] != expected
        or datetime.fromisoformat(draft["created_at"]) < datetime.now(UTC) - timedelta(minutes=30)
    ):
        raise PreparationError("preview-expired", "Preview the replacement workflow again.")
    payload = json.loads(draft["payload_json"])
    if not payload["ready"]:
        raise PreparationError("template-blocked", "Resolve at least one panel before applying.")
    spec = StoredTemplate.model_validate(payload["template"])
    timestamp = now()
    charts, legacy_panels, ids = [], [], []
    loaded: dict[str, dict[str, Any]] = {}
    # One revision for each table, however many charts it has.
    revisions: dict[int, tuple[str, str | None]] = {}
    artifacts: dict[str, bytes] | None = None
    parent = expected
    for entry in payload["ready"]:
        key = uuid4().hex
        ids.append(key)
        result = entry["result"]
        if entry["kind"] == "scientific":
            if entry["source"] not in revisions:
                revisions[entry["source"]] = (uuid4().hex, parent)
                parent = revisions[entry["source"]][0]
            revision = revisions[entry["source"]][0]
            plan = marked_plan(result)
            artifacts = draw_plan(plan)
            charts.append(
                (
                    key,
                    project_id,
                    revision,
                    json.dumps(result, allow_nan=False),
                    artifacts["svg"],
                    artifacts["png"],
                    artifacts["pdf"],
                    plan_bytes(plan),
                    timestamp,
                )
            )
            loaded[key] = scientific_source(result, revision)
        else:
            legacy_panels.append((key, project_id, json.dumps(result, allow_nan=False), timestamp))
            loaded[key] = result
    datasets = {
        index: encode_raw(payload["files"][index])
        for index in sorted({payload["fileOf"][table] for table in revisions})
    }
    board_id = None
    artifacts = None
    scene = None
    if len(ids) == len(spec.charts) and payload["figureError"] is None:
        figure = spec.bind_figure(ids)
        artifacts, scene = draw_figure(loaded, figure)
        board_id = uuid4().hex
    with store.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        store.check_head(c, project_id, expected)
        if (
            c.execute(
                "SELECT token FROM research_workflow_drafts WHERE project_id=? AND token=?",
                (project_id, token),
            ).fetchone()
            is None
        ):
            raise PreparationError(
                "preview-expired", "Preview has already been consumed or replaced."
            )
        for table, (revision_id, parent_id) in revisions.items():
            file = payload["fileOf"][table]
            store.insert_revision(
                c,
                revision_id=revision_id,
                project_id=project_id,
                parent_id=parent_id,
                raw=payload["files"][file],
                dataset=datasets[file],
                prepared_json=json.dumps(payload["prepared"][str(table)], allow_nan=False),
                created_at=timestamp,
            )
        c.executemany(
            "INSERT INTO research_charts "
            "(id,project_id,revision_id,result_json,svg_sha256,png_sha256,pdf_sha256,"
            "plan_sha256,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    *chart[:4],
                    *(
                        remember(c, store.artifacts, payload, media_type=MEDIA_TYPES[kind])
                        for kind, payload in zip(
                            ("svg", "png", "pdf", "json"), chart[4:8], strict=True
                        )
                    ),
                    chart[8],
                )
                for chart in charts
            ],
        )
        c.executemany(
            "INSERT INTO research_figure_sources (id,project_id,result_json,created_at) "
            "VALUES (?,?,?,?)",
            legacy_panels,
        )
        if revisions:
            c.execute(
                (
                    "INSERT INTO research_heads (project_id,revision_id,future_json) "
                    "VALUES (?,?,'[]') ON CONFLICT(project_id) DO "
                    "UPDATE SET revision_id=excluded.revision_id,future_json='[]'"
                ),
                (project_id, parent),
            )
            c.execute("DELETE FROM research_drafts WHERE project_id=?", (project_id,))
        if board_id and artifacts is not None:
            c.execute(
                "INSERT INTO research_figure_boards (id,project_id,spec_json,created_at) "
                "VALUES (?,?,?,?)",
                (board_id, project_id, figure.model_dump_json(), timestamp),
            )
            insert_artifacts(c, store, board_id, artifacts, json.dumps(scene, allow_nan=False))
        c.execute("DELETE FROM research_workflow_drafts WHERE project_id=?", (project_id,))
    return {
        "chartIds": ids,
        "boardId": board_id,
        "revisionId": parent,
        "panels": payload["reports"],
    }
