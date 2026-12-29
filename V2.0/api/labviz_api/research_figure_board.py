"""Phase 3A: immutable layouts referencing already-frozen local scientific charts."""

from __future__ import annotations

import gc
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic_core import to_json

from . import saved_work
from .figure_spec import FigureBoardSpec, FigureSpec, as_figure, chart_ids, layer_ids
from .preflight import PreflightReport, inspect_figure
from .refusals import PreparationError, readable
from .research_figure_render import drawn_inches, render_board
from .research_figure_sources import source
from .research_figure_store import (
    artifact_row,
    board_row,
    board_rows,
    drawn_panels,
    job_row,
    read_panel_plan,
    refusal,
    save_drawn_board,
    tiff_is_redrawn,
)
from .research_store import ResearchStore


def resolve_panels(
    store: ResearchStore, project_id: str, spec: FigureBoardSpec | FigureSpec
) -> list[dict[str, Any]]:
    charts = chart_ids(spec)
    loaded = {
        identifier: source(store, project_id, identifier) for identifier in dict.fromkeys(charts)
    }
    return panel_metadata([loaded[identifier] for identifier in charts], spec)


def panel_metadata(
    sources: list[dict[str, Any]], spec: FigureBoardSpec | FigureSpec
) -> list[dict[str, Any]]:
    figure = as_figure(spec)
    panels = []
    for placed, identifier, panel in zip(figure.panels, chart_ids(spec), sources, strict=True):
        observations = panel["rows"]
        units = {item.get("experimentalUnit") for item in observations}
        panels.append(
            {
                "label": placed.label,
                "chartId": identifier,
                "revisionId": panel["revisionId"],
                "kind": panel["kind"],
                "title": placed.title or panel["title"],
                "unit": panel["unit"],
                "observations": panel.get("observations", len(observations)),
                "independentUnits": None if None in units else len(units),
                "resultSha256": panel["resultSha256"],
            }
        )
    return panels


def board_view(store: ResearchStore, row: Any) -> dict[str, Any]:
    spec = saved_work.figure(row["spec_json"])
    job = job_row(store, row["id"])
    if job:
        error = job["error"] if job["state"] == "failed" else None
        refused = refusal(error)
        return {
            "id": row["id"],
            "createdAt": row["created_at"],
            "spec": spec.model_dump(),
            "panels": json.loads(job["panels_json"]),
            "composed": job["state"] == "ready",
            "artifactState": job["state"],
            "artifactError": refused["message"] if refused else error,
            "artifactRefusal": refused["refusal"] if refused else None,
            "artifactRefusalParams": refused["params"] if refused else {},
            "artifactTimings": json.loads(job["timings_json"]),
        }
    artifact = drawn_panels(store, row["id"])
    panels = (
        json.loads(artifact["panels"])
        if artifact and artifact["panels"]
        else resolve_panels(store, row["project_id"], spec)
    )
    # Duplicates remap chart/revision IDs but retain artifact bytes and original provenance.
    if [panel["chartId"] for panel in panels] != chart_ids(spec):
        panels = resolve_panels(store, row["project_id"], spec)
    return {
        "id": row["id"],
        "createdAt": row["created_at"],
        "composed": artifact is not None,
        "spec": spec.model_dump(),
        "panels": panels,
        "artifactState": "ready" if artifact else "unavailable",
        "artifactError": None,
        "artifactRefusal": None,
        "artifactRefusalParams": {},
    }


def save_board(
    store: ResearchStore,
    project_id: str,
    spec: FigureBoardSpec | FigureSpec,
    on_scene: Callable[[str, dict[str, Any]], None] | None = None,
    timings: dict[str, float] | None = None,
    *,
    batch_sources: bool = False,
) -> dict[str, Any]:
    started = perf_counter()
    row = {
        "id": uuid4().hex,
        "project_id": project_id,
        "spec_json": spec.model_dump_json(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    # Only decoded JSON and derived row metadata are constructed here.
    # Route callers opt in under the shared research execution lock;
    # cyclic drawing objects are created after restoring the caller state.
    restore_gc = batch_sources and gc.isenabled()
    if restore_gc:
        gc.disable()
    try:
        # Resolve each immutable source once, even when it is placed in several panels.
        charts, stacks = chart_ids(spec), layer_ids(spec)
        loaded = {
            identifier: source(store, project_id, identifier)
            for identifier in dict.fromkeys(charts + [key for stack in stacks for key in stack])
        }
        sources = [loaded[identifier] for identifier in charts]
        layers = [[loaded[key] for key in stack] for stack in stacks]
        view: dict[str, Any] = {
            "id": row["id"],
            "createdAt": row["created_at"],
            "composed": False,
            "spec": spec.model_dump(),
            "panels": panel_metadata(sources, spec),
        }
    finally:
        if restore_gc:
            gc.enable()
    rendered_start = perf_counter()
    artifacts, scene = render_board(sources, spec, layers=layers)
    rendered_end = perf_counter()
    # Small frozen panel summaries allow reopen without decoding complete chart results.
    scene["panelMetadata"] = view["panels"]
    # The scene owns complete source rows. Release render-only snapshots before
    # allocating serialized scene bytes and SQLite's transaction buffers.
    drawn_from = list(loaded)
    del loaded, sources, layers
    if sum(panel["observations"] for panel in view["panels"]) > 20_000:
        gc.collect()
    save_drawn_board(
        store,
        project_id,
        row["id"],
        row["spec_json"],
        row["created_at"],
        panels=drawn_from,
        artifacts=artifacts,
        scene_json=to_json(scene, ensure_ascii=False, round_trip=True).decode("utf-8"),
    )
    view["composed"] = True
    view["artifactState"] = "ready"
    view["artifactError"] = None
    view["artifactRefusal"] = None
    view["artifactRefusalParams"] = {}
    persisted_end = perf_counter()
    if on_scene is not None:
        on_scene(row["id"], scene)
    if timings is not None:
        timings["load"] = (rendered_start - started) * 1000
        timings["render"] = (rendered_end - rendered_start) * 1000
        timings["persist"] = (persisted_end - rendered_end) * 1000
        timings["index"] = (perf_counter() - persisted_end) * 1000
    return view


def read_board(store: ResearchStore, project_id: str, identifier: str) -> dict[str, Any]:
    row = board_row(store, project_id, identifier)
    if row is None:
        raise PreparationError("figure-not-found", "This layout is not available in this project.")
    return board_view(store, row)


def board_sources(
    store: ResearchStore, project_id: str, board: dict[str, Any]
) -> tuple[list[dict[str, Any]], FigureBoardSpec | FigureSpec, list[list[dict[str, Any]]]]:
    """What `render_board` draws a saved figure from: its panels, its layout and every layer."""
    if not board["composed"]:
        raise PreparationError("figure-not-ready", "The saved figure artifacts are not ready.")
    spec = saved_work.figure(json.dumps(board["spec"]))
    stacks = layer_ids(spec)
    loaded = {
        key: source(store, project_id, key)
        for key in dict.fromkeys(key for stack in stacks for key in stack)
    }
    layers = [[loaded[key] for key in stack] for stack in stacks]
    panels = [loaded[key] for key in chart_ids(spec)]
    for panel, saved in zip(panels, board["panels"], strict=True):
        if panel["resultSha256"] != saved["resultSha256"]:
            raise PreparationError(
                "figure-source-changed", "The frozen source fingerprint changed."
            )
    return panels, spec, layers


def board_tiff(store: ResearchStore, project_id: str, board: dict[str, Any], dpi: int) -> bytes:
    """Replay the immutable layout and full source layers without creating an artifact row."""
    panels, spec, layers = board_sources(store, project_id, board)
    artifacts, _ = render_board(panels, spec, layers=layers, tiff_dpi=dpi)
    return artifacts["tiff"]


def list_boards(store: ResearchStore, project_id: str) -> dict[str, Any]:
    def header(row: Any) -> dict[str, Any]:
        saved_work.figure(row["spec_json"])
        return {
            "id": row["id"],
            "spec": saved_work.content(row["spec_json"]),
            "createdAt": row["created_at"],
        }

    boards, later = readable(board_rows(store, project_id), header)
    return {"boards": boards, "later": later}


def board_preflight(
    store: ResearchStore, project_id: str, board_id: str, width_mm: float | None, tiff_dpi: int
) -> PreflightReport:
    board = read_board(store, project_id, board_id)
    if not board["composed"]:
        raise PreparationError("figure-not-ready", "The saved figure artifacts are not ready.")
    saved = saved_work.figure(json.dumps(board["spec"]))
    spec = as_figure(saved)
    labels = [panel.label for panel in spec.panels]
    plans, sources = {}, {}
    for label, stack in zip(labels, layer_ids(saved), strict=True):
        try:
            plan = json.loads(read_panel_plan(store, project_id, board_id, label))
        except PreparationError as error:
            if error.code != "figure-plan-missing":
                raise
            continue
        plans[label] = plan
        # Group summaries carry n and the statistic in the saved plan. XY and classic
        # bars need their frozen chart result for the method and per-X sample sizes.
        ranks = {
            mark.get("layer", 0)
            for mark in plan["panels"][0]["marks"]
            if mark["kind"] == "errorbar" and mark["id"].rsplit(":", 2)[-2] != "interval"
        }
        if ranks:
            sources[label] = {
                rank: source(store, project_id, stack[rank]) for rank in sorted(ranks)
            }
    svg = artifact_row(store, project_id, board_id, "svg")["svg"]
    png = artifact_row(store, project_id, board_id, "png")["png"]
    pdf = artifact_row(store, project_id, board_id, "pdf")["pdf"]
    return inspect_figure(
        native=drawn_inches(spec, [plans.get(label) for label in labels]),
        labels=labels,
        plans=plans,
        sources=sources,
        svg=svg,
        png=png,
        pdf=pdf,
        provenance=spec.provenance_on_figure,
        width_mm=width_mm,
        tiff_dpi=tiff_dpi,
        tiff_redrawn=tiff_is_redrawn(store, board_id),
    )


def scene_row_references(scene: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Read both original flat scenes and compact v2 scenes without copying observations."""
    if "rowSets" not in scene:
        return [(row, row["panel"]) for row in scene["rows"]]
    return [
        (row, label)
        for label, key in scene["panelRowSets"].items()
        for row in scene["rowSets"][key]
    ]


@dataclass
class SceneIndex:
    references: list[tuple[dict[str, Any], str]]
    by_id: dict[str, list[tuple[dict[str, Any], str]]]
    samples_by_id: dict[str, tuple[str, ...]]
    ids_by_sample: dict[str, tuple[str, ...]]
    duplicate_keys: bool = False

    @classmethod
    def build(cls, scene: dict[str, Any]) -> SceneIndex:
        references = scene_row_references(scene)
        # Stable scalar sorts preserve the exact (row ID, panel) order and equal-key
        # row order without allocating one compound key tuple per panel reference.
        references.sort(key=lambda item: item[1])
        references.sort(key=lambda item: item[0]["id"])
        by_id: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        # Independent samples usually have one member. Retain a scalar until a
        # second distinct member occurs, avoiding two singleton sets per row.
        samples_by_id: dict[str, str | set[str]] = {}
        ids_by_sample: dict[str, str | set[str]] = {}

        def add(groups: dict[str, str | set[str]], key: str, value: str) -> None:
            previous = groups.get(key)
            if previous is None:
                groups[key] = value
            elif isinstance(previous, str):
                if previous != value:
                    groups[key] = {previous, value}
            else:
                previous.add(value)

        def freeze(groups: dict[str, str | set[str]]) -> dict[str, tuple[str, ...]]:
            return {
                key: (value,) if isinstance(value, str) else tuple(value)
                for key, value in groups.items()
            }

        duplicate_keys = False
        for reference in references:
            row, label = reference
            identifier = row["id"]
            # Reuse the row/panel pair already owned by the sorted table index.
            group = by_id[identifier]
            if group and group[-1][1] == label:
                duplicate_keys = True
            group.append(reference)
            if row.get("sampleId"):
                add(samples_by_id, identifier, row["sampleId"])
                add(ids_by_sample, row["sampleId"], identifier)
        return cls(references, by_id, freeze(samples_by_id), freeze(ids_by_sample), duplicate_keys)


def interaction(
    scene: dict[str, Any],
    mark_id: str | None,
    row_id: str | None,
    offset: int,
    query: str,
    descending: bool,
    index: SceneIndex | None = None,
    *,
    highlights_only: bool = False,
) -> dict[str, Any]:
    marks = scene["marks"]
    references = index.references if index else scene_row_references(scene)
    selected = next((m for m in marks if m["id"] == mark_id), None)
    ids = set(selected["rowIds"] if selected else [row_id] if row_id else [])
    if mark_id and selected is None:
        raise PreparationError("figure-mark", "This mark is not part of the saved figure.")
    if index:
        if row_id and row_id not in index.by_id:
            raise PreparationError("figure-row", "This row is not part of the saved figure.")
        samples = {
            sample for identifier in ids for sample in index.samples_by_id.get(identifier, ())
        }
        linked = set(ids)
        for sample in samples:
            linked.update(index.ids_by_sample[sample])
        rows = (
            [ref for identifier in linked for ref in index.by_id.get(identifier, [])]
            if ids
            else references
        )
    else:
        if row_id and not any(r["id"] == row_id for r, _ in references):
            raise PreparationError("figure-row", "This row is not part of the saved figure.")
        samples = {r["sampleId"] for r, _ in references if r["id"] in ids and r.get("sampleId")}
        linked = {r["id"] for r, _ in references if r["id"] in ids or r.get("sampleId") in samples}
        rows = [(r, label) for r, label in references if not ids or r["id"] in linked]
    if query:
        rows = [
            (r, label)
            for r, label in rows
            if query.casefold() in json.dumps({**r, "panel": label}, ensure_ascii=False).casefold()
        ]
    if index is not None and not ids and not query and (not descending or not index.duplicate_keys):
        # The immutable index already owns the ascending order. Slice before
        # reversing so pagination allocates at most 100 row references.
        if descending:
            end = max(0, len(rows) - offset)
            page = rows[max(0, end - 100) : end][::-1]
        else:
            page = rows[offset : offset + 100]
    else:
        if rows is references:
            rows = list(rows)
        rows.sort(key=lambda item: (item[0]["id"], item[1]), reverse=descending)
        page = rows[offset : offset + 100]
    highlighted = [bool(linked.intersection(mark["rowIds"])) for mark in marks]
    return {
        "marks": [
            {k: v for k, v in m.items() if k != "rowIds"}
            | {
                "inputCount": len(m["rowIds"]),
                "highlighted": is_highlighted,
            }
            for m, is_highlighted in zip(marks, highlighted, strict=True)
            if not highlights_only or is_highlighted
        ],
        "rows": [{**r, "panel": label} for r, label in page],
        "totalRows": len(rows),
        "offset": offset,
        "sampled": scene["sampled"],
        "selectedKind": selected["kind"] if selected else "row" if row_id else None,
        "selectedInputs": len(ids),
        "panels": scene["panels"],
    }
