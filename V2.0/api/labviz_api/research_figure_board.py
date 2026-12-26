"""Phase 3A: immutable layouts referencing already-frozen local scientific charts."""

from __future__ import annotations

import gc
import json
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic_core import to_json

from . import __version__, saved_work
from .artifacts import MEDIA_TYPES, remember
from .figure_spec import FigureBoardSpec, FigureSpec, as_figure, chart_ids, layer_ids
from .preflight import PreflightReport, inspect_figure
from .refusals import PreparationError, readable
from .research_chart_store import read_stored_plan
from .research_figure_render import drawn_inches, render_board
from .research_figure_sources import source
from .research_panel_headers import install_headers
from .research_store import ResearchStore

ARTIFACT_KINDS = ("svg", "png", "pdf")


def install_boards(store: ResearchStore) -> None:
    with store.connect() as connection:
        connection.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS research_figure_boards (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                spec_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS research_figure_boards_project
                ON research_figure_boards(project_id);
            CREATE TABLE IF NOT EXISTS research_figure_sources (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS research_figure_sources_catalog
                ON research_figure_sources(project_id, created_at DESC, id DESC);
            CREATE TABLE IF NOT EXISTS research_figure_artifacts (
                board_id TEXT PRIMARY KEY REFERENCES research_figure_boards(id) ON DELETE CASCADE,
                svg BLOB NOT NULL, png BLOB NOT NULL, pdf BLOB NOT NULL, scene_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS research_figure_jobs (
                board_id TEXT PRIMARY KEY REFERENCES research_figure_boards(id) ON DELETE CASCADE,
                state TEXT NOT NULL CHECK(state IN ('queued','running','ready','failed')),
                panels_json TEXT NOT NULL,
                error TEXT,
                attempt TEXT,
                timings_json TEXT NOT NULL DEFAULT '{}'
            );
            COMMIT;
        """)
        install_headers(connection)


def resolve_panels(
    connection: sqlite3.Connection, project_id: str, spec: FigureBoardSpec | FigureSpec
) -> list[dict[str, Any]]:
    charts = chart_ids(spec)
    loaded = {
        identifier: source(connection, project_id, identifier)
        for identifier in dict.fromkeys(charts)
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


def job_error_text(code: str, message: str, params: dict[str, str | int] | None = None) -> str:
    """Encode a structured failure for the job's error column."""
    return json.dumps({"refusal": code, "message": message, "params": params or {}})


def refusal_text(error: PreparationError) -> str:
    return job_error_text(error.code, str(error), error.params)


def refusal(error: str | None) -> dict[str, Any] | None:
    """Decode a structured failure stored in the job's error column."""
    if not error or not error.startswith('{"refusal"'):
        return None
    # A refusal that 2.4 stored has no params.
    return {"params": {}, **json.loads(error)}


def board_view(connection: sqlite3.Connection, row: Any) -> dict[str, Any]:
    spec = saved_work.figure(row["spec_json"])
    job = connection.execute(
        "SELECT state,panels_json,error,timings_json FROM research_figure_jobs WHERE board_id=?",
        (row["id"],),
    ).fetchone()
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
    artifact = connection.execute(
        "SELECT json_extract(scene_json, '$.panelMetadata') AS panels "
        "FROM research_figure_artifacts WHERE board_id=?",
        (row["id"],),
    ).fetchone()
    panels = (
        json.loads(artifact["panels"])
        if artifact and artifact["panels"]
        else resolve_panels(connection, row["project_id"], spec)
    )
    # Duplicates remap chart/revision IDs but retain artifact bytes and original provenance.
    if [panel["chartId"] for panel in panels] != chart_ids(spec):
        panels = resolve_panels(connection, row["project_id"], spec)
    return {
        "id": row["id"],
        "createdAt": row["created_at"],
        "composed": connection.execute(
            "SELECT 1 FROM research_figure_artifacts WHERE board_id=?", (row["id"],)
        ).fetchone()
        is not None,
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
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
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
                identifier: source(connection, project_id, identifier)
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
        del loaded, sources, layers
        if sum(panel["observations"] for panel in view["panels"]) > 20_000:
            gc.collect()
        connection.execute(
            "INSERT INTO research_figure_boards (id,project_id,spec_json,created_at) "
            "VALUES (?,?,?,?)",
            (row["id"], project_id, row["spec_json"], row["created_at"]),
        )
        insert_artifacts(
            connection,
            store,
            row["id"],
            artifacts,
            to_json(scene, ensure_ascii=False, round_trip=True).decode("utf-8"),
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
    with store.connect() as connection:
        row = connection.execute(
            "SELECT * FROM research_figure_boards WHERE project_id=? AND id=?",
            (project_id, identifier),
        ).fetchone()
        if row is None:
            raise PreparationError(
                "figure-not-found", "This layout is not available in this project."
            )
        return board_view(connection, row)


def tiff_is_redrawn(connection: sqlite3.Connection, board_id: str) -> bool:
    """Whether another version saved the figure: its TIFF is drawn by this one and can differ.

    Versions before 2.7 did not write theirs down.
    """
    row = connection.execute(
        "SELECT json_extract(scene_json, '$.labvizVersion') AS version "
        "FROM research_figure_artifacts WHERE board_id=?",
        (board_id,),
    ).fetchone()
    return row is not None and row["version"] != __version__


def board_tiff(store: ResearchStore, project_id: str, board: dict[str, Any], dpi: int) -> bytes:
    """Replay the immutable layout and full source layers without creating an artifact row."""
    if not board["composed"]:
        raise PreparationError("figure-not-ready", "The saved figure artifacts are not ready.")
    spec = saved_work.figure(json.dumps(board["spec"]))
    stacks = layer_ids(spec)
    with store.connect() as connection:
        loaded = {
            key: source(connection, project_id, key)
            for key in dict.fromkeys(key for stack in stacks for key in stack)
        }
    layers = [[loaded[key] for key in stack] for stack in stacks]
    panels = [loaded[key] for key in chart_ids(spec)]
    for panel, saved in zip(panels, board["panels"], strict=True):
        if panel["resultSha256"] != saved["resultSha256"]:
            raise PreparationError(
                "figure-source-changed", "The frozen source fingerprint changed."
            )
    artifacts, _ = render_board(panels, spec, layers=layers, tiff_dpi=dpi)
    return artifacts["tiff"]


def list_boards(store: ResearchStore, project_id: str) -> dict[str, Any]:
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT id,spec_json,created_at FROM research_figure_boards "
            "WHERE project_id=? ORDER BY created_at DESC,id DESC",
            (project_id,),
        ).fetchall()

    def header(row: Any) -> dict[str, Any]:
        saved_work.figure(row["spec_json"])
        return {
            "id": row["id"],
            "spec": saved_work.content(row["spec_json"]),
            "createdAt": row["created_at"],
        }

    boards, later = readable(rows, header)
    return {"boards": boards, "later": later}


def newest_drawings(store: ResearchStore) -> dict[str, dict[str, str]]:
    """The last chart or drawn figure of every project: its `view`, `id` and `created_at`."""
    with store.connect() as connection:
        # With one max(), SQLite takes the other columns from the row that holds it.
        rows = connection.execute(
            "SELECT project_id, view, id, max(created_at) AS created_at FROM ("
            "SELECT project_id, 'analysis' AS view, id, created_at FROM research_charts "
            "UNION ALL "
            "SELECT b.project_id, 'figures', b.id, b.created_at FROM research_figure_boards b "
            "JOIN research_figure_artifacts a ON a.board_id=b.id"
            ") GROUP BY project_id"
        ).fetchall()
    return {row["project_id"]: dict(row) for row in rows}


def insert_artifacts(
    connection: sqlite3.Connection,
    store: ResearchStore,
    board_id: str,
    artifacts: dict[str, bytes],
    scene_json: str,
) -> None:
    """Store a board's exports and panel plans; ``plan:A`` keys carry the plans."""
    digests = [
        remember(connection, store.artifacts, artifacts[kind], media_type=MEDIA_TYPES[kind])
        for kind in ARTIFACT_KINDS
    ]
    connection.execute(
        "INSERT INTO research_figure_artifacts "
        "(board_id,svg_sha256,png_sha256,pdf_sha256,scene_json) VALUES (?,?,?,?,?)",
        (board_id, *digests, scene_json),
    )
    for key, payload in artifacts.items():
        if key.startswith("plan:"):
            connection.execute(
                "INSERT INTO research_figure_panel_plans (board_id,panel,plan_sha256) "
                "VALUES (?,?,?)",
                (
                    board_id,
                    key.removeprefix("plan:"),
                    remember(connection, store.artifacts, payload, media_type=MEDIA_TYPES["json"]),
                ),
            )


def artifact_row(
    store: ResearchStore,
    project_id: str,
    identifier: str,
    field: Literal["svg", "png", "pdf", "scene_json"] | None = None,
) -> dict[str, Any]:
    # Inspecting one row must not load every multi-megabyte export into memory.
    if field is not None and field not in {"svg", "png", "pdf", "scene_json"}:
        raise ValueError("Unknown figure artifact field")
    columns = (
        "a.*"
        if field is None
        else ("a.scene_json" if field == "scene_json" else f"a.{field}_sha256 AS {field}")
    )
    if field == "scene_json":
        # Read frozen UTF-8 directly for the JSON parser. Persistence remains TEXT;
        # avoid decoding a large Unicode string only to re-encode it in from_json.
        columns = "CAST(a.scene_json AS BLOB) AS scene_json"
    with store.connect() as connection:
        row = connection.execute(
            f"SELECT {columns} FROM research_figure_artifacts a JOIN research_figure_boards b "
            "ON b.id=a.board_id WHERE b.project_id=? AND b.id=?",
            (project_id, identifier),
        ).fetchone()
    if row is None:
        with store.connect() as connection:
            pending = connection.execute(
                "SELECT j.state FROM research_figure_jobs j JOIN research_figure_boards b "
                "ON b.id=j.board_id WHERE b.project_id=? AND b.id=?",
                (project_id, identifier),
            ).fetchone()
        if pending:
            raise PreparationError("figure-not-ready", "The saved figure artifacts are not ready.")
        raise PreparationError(
            "figure-files-missing", "Save a new layout revision to create composed artifacts."
        )
    artifact = dict(row)
    if field is None:
        for kind in ARTIFACT_KINDS:
            artifact[kind] = store.artifacts.read(artifact.pop(f"{kind}_sha256"))
    elif field != "scene_json":
        artifact[field] = store.artifacts.read(artifact[field])
    return artifact


def read_panel_plan(store: ResearchStore, project_id: str, board_id: str, panel: str) -> bytes:
    with store.connect() as connection:
        row = connection.execute(
            "SELECT p.plan_sha256 FROM research_figure_panel_plans p "
            "JOIN research_figure_boards b ON b.id=p.board_id "
            "WHERE b.project_id=? AND b.id=? AND p.panel=?",
            (project_id, board_id, panel),
        ).fetchone()
    if row is None:
        raise PreparationError("figure-plan-missing", "This panel has no render plan.")
    return read_stored_plan(store, row["plan_sha256"])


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
            with store.connect() as connection:
                sources[label] = {
                    rank: source(connection, project_id, stack[rank]) for rank in sorted(ranks)
                }
    svg = artifact_row(store, project_id, board_id, "svg")["svg"]
    png = artifact_row(store, project_id, board_id, "png")["png"]
    pdf = artifact_row(store, project_id, board_id, "pdf")["pdf"]
    with store.connect() as connection:
        redrawn = tiff_is_redrawn(connection, board_id)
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
        tiff_redrawn=redrawn,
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
