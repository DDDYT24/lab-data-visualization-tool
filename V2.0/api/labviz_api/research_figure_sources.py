"""Frozen adapters for existing 2D panels and scientific chart results."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
else:
    np = scientific_module("numpy")
    pd = scientific_module("pandas")

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, get_args
from uuid import uuid4

from pydantic_core import from_json, to_json

from .engine.layers import LAYERS
from .models import ChartSpec
from .plan_classic import envelope_positions
from .processing import _json_value, analyze_chart, serialize_dataframe
from .refusals import PreparationError, later_version
from .research_charts import ScientificChartSpec, saved_chart_spec
from .research_count_chart import CountChartRequest
from .research_panel_headers import remember_header, source_header
from .research_preparation import stable_id
from .research_survival_chart import SurvivalChartRequest

#: What a captured panel can be: a chart of an imported file, or that of a count or survival table.
CAPTURED_KINDS = {*get_args(ChartSpec.model_fields["type"].annotation), "contingency", "survival"}
#: What the panel of a table is drawn from again.
CAPTURED_REQUESTS: dict[str, type[CountChartRequest | SurvivalChartRequest]] = {
    "countChart": CountChartRequest,
    "survivalChart": SurvivalChartRequest,
}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def legacy_snapshot(
    repository: Any,
    project_id: str,
    panel: int,
    sample_field: str | None = None,
    sample_namespace: str | None = None,
) -> dict[str, Any]:
    before = repository.get_workspace(project_id)
    if before["chart"] is None:
        raise PreparationError("project-without-file", "This project has no imported file.")
    chart = ChartSpec.model_validate(before["chart"])
    if chart.type not in {"line", "scatter", "box", "heatmap"}:
        raise PreparationError(
            "figure-type", "Choose line, scatter, box or correlation in the main workspace."
        )
    selected = [s.model_copy(update={"panel": 1}) for s in chart.series if s.panel == panel]
    if not selected:
        raise PreparationError("figure-panel", "The selected saved panel has no series.")
    if chart.secondary_y_axis.enabled:
        raise PreparationError(
            "figure-secondary-axis", "Disable the secondary axis before capturing a panel."
        )
    chart = chart.model_copy(update={"series": selected, "panel_count": 1})
    frame = repository.load_chart_dataframe(project_id)
    if len(frame) > 100_000:
        raise PreparationError("figure-size", "A figure panel supports up to 100,000 source rows.")
    if sample_field and (sample_field not in frame.columns or not sample_namespace):
        raise PreparationError(
            "figure-sample-mapping",
            "Choose an existing sample column and apply a research revision first.",
        )
    after = repository.get_workspace(project_id)
    if any(before[key] != after[key] for key in ("chart", "decisions", "quality", "preview")):
        raise PreparationError("research-conflict", "The workspace changed. Retry the capture.")
    analysis = analyze_chart(frame, chart)
    data_hash = hashlib.sha256(
        serialize_dataframe(repository.load_quality_dataframe(project_id))
    ).hexdigest()
    # Row positions come from the retained dataframe index, not sorted/sampled display positions.
    rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        values = {str(k): _json_value(v) for k, v in row.items()}
        sample_label = (
            None
            if not sample_field or pd.isna(row[sample_field])
            else str(row[sample_field]).strip() or None
        )
        rows.append(
            {
                "id": f"legacy:{data_hash}:{index}",
                "sampleId": stable_id(sample_namespace, "sample", sample_label)
                if sample_label and sample_namespace
                else None,
                "sampleLabel": sample_label,
                "value": None,
                "unit": "",
                "values": values,
                "lineage": [
                    {"sourceId": data_hash, "row": int(index) + 2, "column": "*", "sheet": None}
                ],
            }
        )
    marks: list[dict[str, Any]] = []
    if chart.type in {"line", "scatter"}:
        for series in analysis["series"]:
            subset = (
                frame
                if series["group"] is None
                else frame[frame[chart.group_field] == series["group"]]
            )
            fields = list(dict.fromkeys([chart.x_axis.field, series["field"]]))
            complete = subset[fields].dropna()
            numeric = pd.to_numeric(complete[series["field"]], errors="coerce")
            complete = complete[numeric.notna()]
            # The same positions the analysis picked its points from.
            values = numeric[numeric.notna()].to_numpy(dtype=float)
            complete = complete.iloc[envelope_positions(values)]
            valid = complete[np.isfinite(pd.to_numeric(complete[series["field"]]).to_numpy())]
            for point, index in zip(series["points"], valid.index, strict=True):
                marks.append(
                    {
                        "kind": "point",
                        "x": point["x"],
                        "y": point["y"],
                        "rowIds": [f"legacy:{data_hash}:{index}"],
                        "label": series["label"],
                    }
                )
    elif chart.type == "box":
        for i, box in enumerate(analysis["preview"]["boxes"]):
            ids = [
                row["id"]
                for row in rows
                if isinstance(row["values"].get(box["field"]), (int, float))
                and np.isfinite(row["values"][box["field"]])
            ]
            marks.append(
                {
                    "kind": "aggregate",
                    "x": i + 1,
                    "y": box["median"],
                    "rowIds": ids,
                    "label": box["label"],
                }
            )
    else:
        fields = [s.field for s in selected]
        for i, a in enumerate(fields):
            for j, b in enumerate(fields):
                ids = [
                    row["id"]
                    for row in rows
                    if all(
                        isinstance(row["values"].get(f), (int, float))
                        and np.isfinite(row["values"][f])
                        for f in [a, b]
                    )
                ]
                marks.append(
                    {
                        "kind": "aggregate",
                        "x": j,
                        "y": i,
                        "rowIds": ids,
                        "label": f"{a} / {b}: pairwise correlation inputs",
                    }
                )
    x_values = [p["x"] for a in analysis["series"] for p in a["points"]]
    x_categories = (
        list(dict.fromkeys(x_values)) if any(isinstance(v, str) for v in x_values) else None
    )
    spec = chart.model_dump(mode="json", by_alias=True)
    result = {
        "kind": chart.type,
        "sampleField": sample_field,
        "title": chart.title,
        "legacySpec": spec,
        "frame": json.loads(frame.to_json(orient="split")),
        "analysis": analysis,
        "rows": rows,
        "marks": marks,
        "unit": chart.y_axis.unit,
        "revisionId": "legacy:" + digest({"frame": rows, "decisions": before["decisions"]})[:32],
        "xSignature": ["legacy", chart.x_axis.field, chart.x_axis.unit, x_categories]
        if chart.type in {"line", "scatter"}
        else [chart.type, [s.label for s in selected]],
        "ySignature": ["numeric", chart.y_axis.title, chart.y_axis.unit]
        if chart.type != "heatmap"
        else ["correlation", [s.label for s in selected]],
        "sampled": len(marks) < len(rows) if chart.type in {"line", "scatter"} else False,
    }
    result["resultSha256"] = digest(result)
    return result


def scientific_source(result: dict[str, Any], revision: str) -> dict[str, Any]:
    rows = [p["observation"] for p in result["points"]]
    # Bound hit-target allocation before composition; scientific data/export remain complete.
    targets = set(range(min(len(rows), 500)))
    if len(rows) > 500:
        low: dict[str | None, int] = {}
        high: dict[str | None, int] = {}
        for i, point in enumerate(result["points"]):
            group = point["observation"]["group"]
            if group not in low or point["y"] < result["points"][low[group]]["y"]:
                low[group] = i
            if group not in high or point["y"] > result["points"][high[group]]["y"]:
                high[group] = i
        targets = set(low.values()) | set(high.values())
        available = max(1, 500 - len(targets))
        stride = max(1, (len(rows) + available - 1) // available)
        targets.update(range(0, len(rows), stride))
    marks = (
        [
            {
                "kind": "point",
                "sourceIndex": index,
                "x": p["x"],
                "y": p["y"],
                "rowIds": [p["observation"]["id"]],
                "label": p["observation"]["sampleLabel"] or p["observation"]["id"],
            }
            for index, p in enumerate(result["points"])
            if index in targets
        ]
        if result["spec"]["showPoints"]
        else []
    )
    for density in result["densities"]:
        marks.append(
            {
                "kind": "density",
                "x": density["position"],
                "y": density["grid"][len(density["grid"]) // 2],
                "rowIds": density["observationIds"],
                "label": "Density input subset",
            }
        )
    by_cell: dict[tuple[Any, Any], list[str]] = {}
    if result["spec"]["summary"] != "none" or any("box" in g for g in result["groups"]):
        for row in rows:
            key = (row["group"], row.get("factorB") if "factorLevels" in result else None)
            by_cell.setdefault(key, []).append(row["id"])
    for group in result["groups"]:
        for cell in group.get("cells", [group]):
            if cell["summary"] is None and "box" not in cell:
                continue
            members = by_cell[group["label"], cell["label"] if "cells" in group else None]
            if "box" in cell:
                marks.append(
                    {
                        "kind": "aggregate",
                        "x": cell["position"],
                        "y": cell["box"]["median"],
                        "rowIds": members,
                        "label": "Box input subset",
                    }
                )
            if cell["summary"] is not None:
                marks.append(
                    {
                        "kind": "aggregate",
                        "x": cell["position"],
                        "y": cell["summary"],
                        "rowIds": members,
                        "label": "Summary input subset",
                    }
                )
    next_index = len(rows) if result["spec"]["showPoints"] else 0
    for mark in marks:
        if mark["kind"] != "point":
            mark["sourceIndex"] = next_index
            next_index += 1
    kind = result["spec"]["kind"]
    return {
        "kind": kind,
        "title": result["spec"]["title"],
        "scientific": result,
        "revisionId": revision,
        "unit": result["unit"],
        "rows": rows,
        "marks": marks,
        "resultSha256": result["resultSha256"],
        "sampled": len(targets) < len(rows) and result["spec"]["showPoints"],
        "xSignature": LAYERS[kind].x_signature(result),
        "ySignature": ["numeric", rows[0]["measurementType"], result["unit"]],
    }


def check_header(header: dict[str, Any]) -> None:
    """Refuses a chart that a later version saved, by its panel header alone."""
    if "spec" in header:
        ScientificChartSpec.stored(header["spec"])
    elif header["kind"] not in LAYERS and header["kind"] not in CAPTURED_KINDS:
        raise later_version()


def source(connection: Any, project_id: str, identifier: str) -> dict[str, Any]:
    row = connection.execute(
        "SELECT revision_id,result_json FROM research_charts WHERE project_id=? AND id=?",
        (project_id, identifier),
    ).fetchone()
    if row:
        result = from_json(row["result_json"], cache_strings="all", allow_inf_nan=False)
        saved_chart_spec(result)
        return scientific_source(result, row["revision_id"])
    row = connection.execute(
        "SELECT result_json FROM research_figure_sources WHERE project_id=? AND id=?",
        (project_id, identifier),
    ).fetchone()
    if row:
        captured = dict(from_json(row["result_json"], cache_strings="all", allow_inf_nan=False))
        check_header(captured)
        for chart, request in CAPTURED_REQUESTS.items():
            if chart in captured:
                request.stored(captured[chart]["request"])
        return captured
    raise PreparationError(
        "figure-chart-unavailable", "Choose saved panels belonging to this project."
    )


def save_source(store: Any, project_id: str, result: dict[str, Any]) -> str:
    identifier = uuid4().hex
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO research_figure_sources (id,project_id,result_json,created_at) "
            "VALUES (?,?,?,?)",
            (
                identifier,
                project_id,
                # Each builder already checks finite JSON through its full digest.
                to_json(result, ensure_ascii=False, round_trip=True).decode("utf-8"),
                datetime.now(UTC).isoformat(),
            ),
        )
        remember_header(connection, project_id, identifier, source_header(result))
    return identifier
