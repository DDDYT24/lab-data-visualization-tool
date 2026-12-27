"""The one place that reads what LabViz has saved, for the version that runs now.

Saved work was checked when it was saved. What this version does not take was saved by a later one,
and is refused by that name instead of being read without the part that is unknown. What an earlier
version left out is filled in here and nowhere else.
"""

from __future__ import annotations

import json
from typing import Any, cast, get_args

from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from .engine.layers import LAYERS
from .figure_spec import FigureBoardSpec, FigureSpec, figure_version
from .models import ChartSpec
from .refusals import later_version
from .research_charts import ScientificChartSpec, chosen_styles
from .research_preparation import PreparationPlan
from .table_charts import TABLE_CHARTS, TableChartRequest, table_chart
from .workflow_template import StoredTemplate, WorkflowTemplate, upgrade_template

#: What a captured panel can be: a chart of an imported file, or that of a count or survival table.
CAPTURED_KINDS = {
    *get_args(ChartSpec.model_fields["type"].annotation),
    *(table.kind for table in TABLE_CHARTS),
}


def known[Model: BaseModel](model: type[Model], saved: str | dict[str, Any]) -> Model:
    try:
        # Some models leave out what they do not know when a request is read.
        if isinstance(saved, str):
            return model.model_validate_json(saved, extra="forbid")
        return model.model_validate(saved, extra="forbid")
    except ValidationError as error:
        raise later_version() from error


def content(saved: str) -> dict[str, Any]:
    """Saved work as it is stored, also that of a later version.

    Only to hand it on, or to tell whether a recipe is that of a chart table.
    """
    return cast(dict[str, Any], from_json(saved, cache_strings="all", allow_inf_nan=False))


def table_plan(saved: str | dict[str, Any]) -> PreparationPlan:
    """The recipe a table was prepared with, as text or out of a prepared table."""
    return known(PreparationPlan, saved)


def recipe(saved: str) -> dict[str, Any]:
    """The recipe a table was prepared with, as it is stored."""
    plan = content(saved)
    known(PreparationPlan, plan)
    return plan


def chart_choices(saved: str) -> dict[str, Any]:
    """The spec of a saved chart, as it is stored."""
    spec = content(saved)
    known(ScientificChartSpec, spec)
    return spec


def chart_result(saved: str) -> dict[str, Any]:
    """What was computed for a saved chart, or the first page of it, as it is stored."""
    result = content(saved)
    # The rest of a result can be read only where its spec is known.
    known(ScientificChartSpec, result["spec"])
    return result


def chart_spec(result: dict[str, Any]) -> ScientificChartSpec:
    """The choices behind what `chart_result` gave, without the styles that were filled in."""
    return known(ScientificChartSpec, {**result["spec"], "categoryStyles": chosen_styles(result)})


def table_request(panel: dict[str, Any]) -> TableChartRequest | None:
    """What the captured chart of a count or survival table is computed from again."""
    table = table_chart(panel)
    return known(table.request, panel[table.key]["request"]) if table else None


def panel_kind(saved: str) -> str:
    """The kind of a captured panel."""
    if saved not in LAYERS and saved not in CAPTURED_KINDS:
        raise later_version()
    return saved


def panel_header(saved: str) -> dict[str, Any]:
    """What is kept beside a chart or a captured panel."""
    header = content(saved)
    if "spec" in header:
        known(ScientificChartSpec, header["spec"])
    else:
        panel_kind(header["kind"])
    return header


def captured_panel(saved: str) -> dict[str, Any]:
    """A panel that was captured whole, with its data."""
    panel = panel_header(saved)
    if table_request(panel) is None:
        if "legacySpec" not in panel:
            raise later_version()
        known(ChartSpec, panel["legacySpec"])
    return panel


def figure(saved: str) -> FigureBoardSpec | FigureSpec:
    """A saved figure, read by the model its `schemaVersion` names."""
    if figure_version(json.loads(saved)) == "v2":
        return known(FigureSpec, saved)
    return known(FigureBoardSpec, saved)


def template(saved: str) -> StoredTemplate:
    """A saved template of either version, as the second."""
    if figure_version(json.loads(saved)) == "v1":
        return upgrade_template(known(WorkflowTemplate, saved))
    return known(StoredTemplate, saved)


def template_file(saved: str) -> dict[str, Any]:
    """A saved template as a file: its recipe alone."""
    template(saved)
    stored = content(saved)
    stored.pop("snapshot", None)
    return stored
