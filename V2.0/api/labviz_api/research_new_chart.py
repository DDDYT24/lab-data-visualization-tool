"""A new chart of the applied revision: today's defaults, computed, drawn once and saved."""

from __future__ import annotations

import gc
from collections.abc import Callable
from time import perf_counter
from typing import Any

from pydantic_core import from_json

from .refusals import PreparationError
from .render_plan import build_research_plan
from .research_chart_render import draw_plan
from .research_chart_store import chart_row, chart_view, save_chart
from .research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from .research_store import ResearchStore


def save_new_chart(
    active: ResearchStore,
    project_id: str,
    revision_id: str,
    spec: ScientificChartSpec,
    evict_scene: Callable[[], None],
) -> tuple[dict[str, Any], str, bool]:
    """Compute, draw and save a chart of the applied revision: its view, the timings of the
    three as a header, and whether it is large. The caller holds the execution lock."""
    started = perf_counter()
    evict_scene()
    current = active.current(project_id, prepared_only=True)
    if current is None or current["id"] != revision_id:
        raise PreparationError("research-conflict", "Reload the applied research revision.")
    # Batch one bounded compute/render/save under the execution lock.
    # Release the large acyclic snapshot before collecting the
    # renderer's cycles, instead of repeatedly scanning live data.
    cyclic_enabled = gc.isenabled()
    if cyclic_enabled:
        gc.disable()
    try:
        prepared = from_json(current["prepared_json"], cache_strings="all", allow_inf_nan=False)
        del current
        result = compute_chart(prepared, new_chart_spec(prepared, spec))
        del prepared
        large = len(result["points"]) > 20_000
        computed = perf_counter()
        plan = build_research_plan(result)
        artifacts = draw_plan(plan)
        rendered = perf_counter()
        identifier = save_chart(active, project_id, revision_id, result, artifacts, plan)
        stored = perf_counter()
        view = chart_view(
            chart_row(active, project_id, identifier, header_only=True), result=result
        )
        # The response owns only its bounded first page. Release the full
        # snapshot and exports before collecting Matplotlib's cycles.
        del result, plan, artifacts
    finally:
        if cyclic_enabled:
            gc.enable()
    timings = (
        f"compute;dur={(computed - started) * 1000:.2f}, "
        f"render;dur={(rendered - computed) * 1000:.2f}, "
        f"persist;dur={(stored - rendered) * 1000:.2f}"
    )
    return view, timings, large
