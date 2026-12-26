"""A figure's charts drawn again on the applied data, for an unsaved draft of the figure.

The new charts are saved beside the old ones; no saved chart or figure is changed.
"""

from __future__ import annotations

from typing import Any

from pydantic_core import from_json

from .figure_spec import FigureBoardSpec, FigureSpec, as_figure, layer_ids, project_board
from .plan_notes import marked_plan
from .refusals import PreparationError
from .research_chart_render import draw_plan
from .research_chart_store import save_chart
from .research_figure_sources import source
from .research_preparation import PreparationPlan
from .research_reuse import Renames, brackets_of, chart_on, scientific_recipe
from .research_store import ResearchStore
from .table_changes import KEPT, compare_tables
from .workbook_changes import new_names, source_table


def successor(
    old_raw: dict[str, Any],
    old_plan: PreparationPlan,
    new_raw: dict[str, Any],
    new_plan: PreparationPlan,
) -> Renames | None:
    """The new names, when the new data are a later version of the old; else None."""
    first = [plan.steps[0] if plan.steps else None for plan in (old_plan, new_plan)]
    if [getattr(step, "table_type", None) for step in first][0] != getattr(
        first[1], "table_type", None
    ):
        return None
    before, after = source_table(old_raw, old_plan), source_table(new_raw, new_plan)
    changes = compare_tables(before, after)
    sheets = [
        plan.workbook and (plan.workbook.file, plan.workbook.sheet) for plan in (old_plan, new_plan)
    ]
    # Without the same workbook behind both, most rows have to be there again.
    smaller = min(len(before.rows), len(after.rows))
    if (sheets[0] is None or sheets[0] != sheets[1]) and len(changes.rows) < KEPT * smaller:
        return None
    return Renames(old_plan, new_names(before, after, changes))


def redraw_figure(
    store: ResearchStore, project_id: str, spec: FigureBoardSpec | FigureSpec, revision_id: str
) -> dict[str, Any]:
    """The figure with every chart of an earlier version of the data drawn from the applied one.

    A chart of other data, or one that the new data cannot give, stays as it is and is named.
    """
    with store.connect() as connection:
        store.check_head(connection, project_id, revision_id)
        prepared = from_json(
            store.prepared(connection, project_id, revision_id, keep=False), allow_inf_nan=False
        )
        raw = store.raw(connection, project_id, revision_id)
        plan = PreparationPlan.model_validate(prepared["plan"])
    figure = as_figure(spec).model_copy(deep=True)
    keys = list(dict.fromkeys(key for stack in layer_ids(figure) for key in stack))
    followed: dict[str, Renames | None] = {revision_id: None}
    names: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    for key in keys:
        with store.connect() as connection:
            panel = source(connection, project_id, key)
            revision = panel["revisionId"]
            if revision == revision_id:
                continue
            if "scientific" in panel and revision not in followed:
                old_plan = PreparationPlan.model_validate_json(
                    store.revision(connection, project_id, revision)["plan_json"]
                )
                old_raw = store.raw(connection, project_id, revision)
                followed[revision] = successor(old_raw, old_plan, raw, plan)
        renames = followed.get(revision)
        refusal = None
        if renames is not None:
            draft = figure.model_copy(deep=True)
            try:
                result = chart_on(
                    scientific_recipe(panel, 0), renames, prepared, brackets_of(draft, key)
                )
            except PreparationError as error:
                refusal = error.body()
            else:
                figure = draft
                names[key] = saved(store, project_id, revision_id, result)
                continue
        kept.append(
            {
                "panels": labels(figure, key),
                "title": panel["title"],
                "refusal": refusal,
                # Count and survival panels are not followed to new data yet.
                "redrawable": "scientific" in panel,
            }
        )
    redrawn = [
        panel.label
        for panel, stack in zip(figure.panels, layer_ids(figure), strict=True)
        if set(stack) & set(names)
    ]
    for placed, stack in zip(figure.panels, layer_ids(figure), strict=True):
        if set(stack) & set(names):
            placed.dataset_ref = None
        for layer in placed.layers:
            if layer.chart_id is not None:
                layer.chart_id = names.get(layer.chart_id, layer.chart_id)
        for note in placed.annotations:
            chart = getattr(note, "chart_id", None)
            if chart in names:
                note.chart_id = names[chart]  # type: ignore[union-attr]
    answer = (project_board(figure) if isinstance(spec, FigureBoardSpec) else None) or figure
    return {
        "figure": answer.model_dump(mode="json", by_alias=True),
        "charts": names,
        "redrawn": redrawn,
        "kept": kept,
    }


def labels(figure: FigureSpec, key: str) -> list[str]:
    return [
        panel.label
        for panel, stack in zip(figure.panels, layer_ids(figure), strict=True)
        if key in stack
    ]


def saved(store: ResearchStore, project_id: str, revision_id: str, result: dict[str, Any]) -> str:
    """The chart with this result, saved now unless it was drawn before."""
    with store.connect() as connection:
        row = connection.execute(
            "SELECT c.id FROM research_charts c JOIN research_panel_headers h ON h.id=c.id "
            "WHERE c.project_id=? AND c.revision_id=? "
            "AND json_extract(h.header_json,'$.resultSha256')=?",
            (project_id, revision_id, result["resultSha256"]),
        ).fetchone()
    if row is not None:
        return str(row["id"])
    plan = marked_plan(result)
    return save_chart(store, project_id, revision_id, result, draw_plan(plan), plan)
