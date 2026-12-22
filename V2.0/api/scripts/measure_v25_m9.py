"""Measure the 100,000-row V2.5 export and recompute baselines locally."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from time import perf_counter, sleep
from typing import Any, cast
from unittest.mock import patch

import labviz_api

API = Path(__file__).resolve().parents[1]
if Path(labviz_api.__file__ or "").resolve() != API / "labviz_api" / "__init__.py":
    raise RuntimeError("Run from this worktree's api directory with the project interpreter.")

from fastapi import FastAPI, Response  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from labviz_api import (  # noqa: E402
    render_plan,
    research_chart_routes,
    research_chart_store,
    research_charts,
    research_figure_jobs,
    research_figure_render,
    research_figure_routes,
    research_new_chart,
    research_raster,
)
from labviz_api.engine.layers import LAYERS  # noqa: E402
from labviz_api.engine.stats.units import summarize  # noqa: E402
from labviz_api.figure_spec import FigureBoardSpec, FigureSpec  # noqa: E402
from labviz_api.local_schema import prepare_local_database  # noqa: E402
from labviz_api.repository import ProjectRepository  # noqa: E402
from labviz_api.research_charts import ScientificChartSpec  # noqa: E402
from labviz_api.research_figure_board import read_board  # noqa: E402
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare  # noqa: E402
from labviz_api.research_store import ResearchStore  # noqa: E402
from labviz_api.research_strip import build_strip  # noqa: E402
from scripts import measure_v23_phase5 as phase5  # noqa: E402
from scripts.measure_v22_performance import _csv_payload  # noqa: E402

OUTPUTS = API.parent / "outputs"
ROWS = 100_000
KINDS = ("grouped_strip", "violin")
FORMATS = ("png", "svg", "pdf")
PHASES = ("geometry", "rasterPreparation", *FORMATS, "figureClear")
EXPORTS = ("fourPanel", "sixPanel")
CACHE_EFFECT = {
    "current": "Reuse the revision snapshot after checking the current head.",
    "decodePreparedJson": "Reuse the immutable decoded revision snapshot.",
    "build_strip": "Reuse immutable strip inputs with matching jitter settings.",
    "build_research_plan": "Reuse the initial plan and apply layout changes per panel.",
    "plan_bytes": "Reuse canonical bytes when the full serializer input matches.",
    "artifact_row": "Saved artifacts already avoid drawing. These calls read stored bytes.",
}
BUDGETS = {
    **{f"fourPanel{kind.title()}Ms": 8000 for kind in FORMATS},
    **{f"sixPanel{kind.title()}Ms": 10000 for kind in FORMATS},
    **{kind + "RecomputeMs": 3000 for kind in KINDS},
}


def ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fingerprint(value: Any) -> str:
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8"))


def coverage(total: float, steps: dict[str, float], label: str) -> float:
    difference = abs(total - sum(steps.values())) / total * 100
    if difference > 10:
        raise RuntimeError(f"{label}: phase sum differs from wall clock by {difference:.2f}%")
    return difference


def timed_board(
    prefix: str,
    sources: list[dict[str, Any]],
    spec: FigureBoardSpec | FigureSpec,
    times: dict[str, float],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    phases: dict[str, float] = {}
    original_clear = Figure.clear

    def clear(figure: Any, *args: Any, **kwargs: Any) -> None:
        started = perf_counter()
        original_clear(figure, *args, **kwargs)
        if "pdf" in phases:
            phases["figureClear"] = phases.get("figureClear", 0.0) + ms(started)

    with patch.object(Figure, "clear", clear):
        started = perf_counter()
        artifacts, scene = research_figure_render.render_board(sources, spec, timings=phases)
        total = ms(started)
    if set(phases) != set(PHASES):
        raise RuntimeError(f"{prefix}: unexpected render phases {sorted(phases)}")
    times[prefix + "CoverageErrorPct"] = coverage(total, phases, prefix)
    times[prefix + "AllFormatsMs"] = total
    for step, duration in phases.items():
        times[f"{prefix}_{step}Ms"] = duration
    for kind in FORMATS:
        vector_preparation = phases["rasterPreparation"] if kind != "png" else 0.0
        times[prefix + kind.title() + "Ms"] = phases["geometry"] + vector_preparation + phases[kind]
    return artifacts, scene


def measure_core() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Reuse the original workload and unwrapped compute_chart budget timer."""
    preparation_plan: PreparationPlan | None = None
    parse_args: tuple[Any, ...] = ()

    def remember_sources(*args: Any) -> dict[str, Any]:
        nonlocal parse_args
        parse_args = args
        return parse_sources(*args)

    def remember_plan(raw: dict[str, Any], plan: PreparationPlan) -> dict[str, Any]:
        nonlocal preparation_plan
        preparation_plan = plan
        return prepare(raw, plan)

    with (
        patch.object(phase5, "timed_board", timed_board),
        patch.object(phase5, "parse_sources", remember_sources),
        patch.object(phase5, "prepare", remember_plan),
    ):
        case = phase5.measure(ROWS)
    # Rebuild diagnostics input after the budget runs, keeping their memory lifetime.
    assert preparation_plan is not None
    raw = parse_sources(*parse_args)
    return case, raw, prepare(raw, preparation_plan)


def elapsed_call(
    original: Callable[..., Any], record: Callable[[float, Any, Any, Any], None]
) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = perf_counter()
        result = original(*args, **kwargs)
        record(ms(started), result, args, kwargs)
        return result

    return wrapped


def profile_compute(prepared: dict[str, Any], kind: str) -> dict[str, Any]:
    """Time coarse, nonoverlapping calls in a separate invocation of compute_chart."""
    steps: dict[str, float] = {}

    def timed(step: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def record(duration: float, _: Any, _args: Any, _kwargs: Any) -> None:
            steps[step] = steps.get(step, 0.0) + duration

        return elapsed_call(function, record)

    layer = LAYERS[kind]
    with (
        patch.object(research_charts, "build_strip", timed("buildStrip", build_strip)),
        patch.object(research_charts, "summarize", timed("summarize", summarize)),
        patch.object(
            research_charts,
            "result_fingerprint",
            timed("resultFingerprint", research_charts.result_fingerprint),
        ),
        patch.dict(
            LAYERS,
            {kind: replace(layer, compute=timed("computeLayer", layer.compute))},
        ),
    ):
        gc.collect()
        started = perf_counter()
        result = research_charts.compute_chart(
            prepared, ScientificChartSpec.model_validate({"kind": kind})
        )
        total = ms(started)
    error = coverage(total, steps, kind)
    return {
        "totalMs": total,
        "stepsMs": steps,
        "coverageErrorPct": error,
        "otherComputeMs": total - sum(steps.values()),
        "resultSha256": result["resultSha256"],
    }


class RequestTrace:
    """Count completed calls and record matching inputs outside each timed call."""

    def __init__(self) -> None:
        self.calls: dict[str, list[dict[str, Any]]] = {}
        self.stage = ""

    @contextmanager
    def request(self, name: str) -> Iterator[None]:
        self.stage = name
        self.calls[name] = []
        yield

    def probe(
        self,
        stack: ExitStack,
        module: Any,
        name: str,
        input_key: Callable[[Any, Any, Any], Any],
        *,
        step: str | None = None,
        output_key: Callable[[Any], str] | None = None,
    ) -> None:
        def record(duration: float, result: Any, args: Any, kwargs: Any) -> None:
            call = {"step": step or name, "input": input_key(result, args, kwargs), "ms": duration}
            if output_key is not None:
                call["outputSha256"] = output_key(result)
            self.calls[self.stage].append(call)

        stack.enter_context(patch.object(module, name, elapsed_call(getattr(module, name), record)))


def install_probes(stack: ExitStack, trace: RequestTrace, prepared_hash: str) -> None:
    chart, board = research_new_chart, research_figure_render
    for module in (chart, board):
        trace.probe(
            stack,
            module,
            "build_research_plan",
            lambda result, args, options: {
                "resultSha256": args[0]["resultSha256"],
                "optionsSha256": fingerprint(options),
            },
            output_key=lambda result: str(result["planHash"]),
        )
        trace.probe(
            stack,
            module,
            "draw_plan",
            lambda _, args, options: {
                "planHash": args[0]["planHash"],
                "target": (
                    options["target_figure"].axes.index(options["target_axis"])
                    if "target_axis" in options
                    else "standalone"
                ),
            },
        )
    trace.probe(
        stack,
        chart,
        "from_json",
        lambda _, args, opts: digest(args[0].encode("utf-8")),
        step="decodePreparedJson",
    )
    trace.probe(
        stack,
        chart,
        "compute_chart",
        lambda _, args, opts: fingerprint([prepared_hash, args[1].model_dump()]),
    )
    trace.probe(
        stack,
        research_charts,
        "build_strip",
        lambda _, args, opts: fingerprint([prepared_hash, args[1].model_dump()]),
    )
    trace.probe(stack, chart, "save_chart", lambda _, args, opts: args[3]["resultSha256"])
    trace.probe(
        stack, research_figure_jobs, "source", lambda result, args, opts: result["resultSha256"]
    )
    # plan_hash also calls the render_plan module's own serializer with planHash omitted.
    for module in (render_plan, board, research_chart_store):
        trace.probe(stack, module, "plan_bytes", lambda result, args, opts: digest(result))
    trace.probe(
        stack,
        research_figure_jobs,
        "render_board",
        lambda _, args, opts: fingerprint(
            [args[1].model_dump(), [source["resultSha256"] for source in args[0]]]
        ),
    )
    trace.probe(stack, research_raster, "freeze_raster_layers", lambda _, args, opts: trace.stage)
    trace.probe(
        stack,
        Figure,
        "savefig",
        lambda _, args, opts: {"render": trace.stage, "format": opts["format"]},
    )
    trace.probe(
        stack,
        research_figure_routes,
        "artifact_row",
        lambda result, args, opts: {"format": args[3], "sha256": digest(result[args[3]])},
    )


def trace_requests(
    raw: dict[str, Any], prepared: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    def no_access_check(*_args: Any, **_kwargs: Any) -> None:
        pass

    with TemporaryDirectory(prefix="labviz-m9-") as temporary:
        database = Path(temporary) / "labviz.db"
        prepare_local_database(database, project_ttl_seconds=3600)
        repository = ProjectRepository(database, 3600)
        project_id = "measurement"
        repository.create_project(
            project_id=project_id,
            job_id="measurement-job",
            title="Measurement fixture",
            source={},
            guest_token_digest="measurement",
        )
        store = ResearchStore(database)
        revision = store.apply(project_id, store.stage(project_id, None, raw, prepared), None)
        current = store.current(project_id, prepared_only=True)
        assert current is not None
        prepared_hash = digest(current["prepared_json"].encode("utf-8"))
        del current
        app = FastAPI()
        slots, execution = BoundedSemaphore(2), Lock()
        for register in (
            research_figure_routes.register_figure_routes,
            research_chart_routes.register_chart_routes,
        ):
            register(
                app, store, lambda: store, None, None, no_access_check, "unused", slots, execution
            )
        endpoints = {
            (route.path, method): route.endpoint
            for route in app.routes
            if isinstance(route, APIRoute)
            for method in route.methods or ()
        }
        base = "/api/v1/projects/{project_id}/research"
        boards = base + "/figure-boards"
        trace = RequestTrace()
        chart_ids: list[str] = []
        result_hashes: dict[str, str] = {}
        request_times: dict[str, Any] = {}
        actor = {"user": None, "guest_token": None, "repository": repository}
        with ExitStack() as stack:
            install_probes(stack, trace, prepared_hash)
            trace.probe(stack, store, "current", lambda _, args, opts: prepared_hash)
            for kind in KINDS:
                with trace.request(kind):
                    response = Response()
                    started = perf_counter()
                    chart = endpoints[base + "/charts", "POST"](
                        project_id,
                        research_chart_routes.CreateScientificChart(
                            revision_id=revision,
                            spec=ScientificChartSpec.model_validate({"kind": kind}),
                        ),
                        response,
                        **actor,
                    )
                    request_times[kind] = {
                        "totalMs": ms(started),
                        "serverTiming": response.headers["Server-Timing"],
                    }
                    chart_ids.append(chart["id"])
                    result_hashes[kind] = chart["resultSha256"]
            with trace.request("boardBuild"):
                jobs = app.state.figure_jobs
                try:
                    started = perf_counter()
                    response = Response()
                    view = endpoints[boards, "POST"](
                        project_id,
                        FigureBoardSpec(
                            title="Four scientific panels", panel_chart_ids=chart_ids * 2
                        ),
                        response,
                        defer_artifacts=True,
                        **actor,
                    )
                    assert response.status_code == 202
                    board_id = view["id"]
                    while (view := read_board(store, project_id, board_id))[
                        "artifactState"
                    ] != "ready":
                        if view["artifactState"] == "failed" or ms(started) > 300_000:
                            raise RuntimeError(f"Figure generation did not complete: {view}")
                        sleep(0.05)
                    request_times["boardBuild"] = {"readyMs": ms(started)}
                finally:
                    jobs.close()
            downloads: dict[str, list[str]] = {}
            for name in ("firstDownload", "secondDownload"):
                with trace.request(name):
                    downloads[name] = [
                        digest(
                            endpoints[boards + "/{board_id}/artifact/{format}", "GET"](
                                project_id, board_id, kind, download=True, **actor
                            ).body
                        )
                        for kind in FORMATS
                    ]
            if downloads["firstDownload"] != downloads["secondDownload"]:
                raise RuntimeError("Repeated downloads returned different artifacts.")
        return {"calls": trace.calls, "requests": request_times}, result_hashes


def write_browser_fixtures() -> dict[str, str]:
    destination = OUTPUTS / "v23-phase5"
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for rows in (10_000, ROWS):
        path = destination / f"legacy-linear-{rows}.csv"
        payload = _csv_payload(rows)
        try:
            with path.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise RuntimeError(f"Existing browser fixture differs: {path.name}") from None
        hashes[path.name] = digest(payload)
    return hashes


def timing_stats(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        key: {
            "medianMs": median(sample[key] for sample in samples),
            "maxMs": max(sample[key] for sample in samples),
        }
        for key in samples[0]
    }


def summarize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    counts = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for stage, calls in trace["calls"].items():
        counts[stage] = dict(Counter(call["step"] for call in calls))
        for call in calls:
            groups[call["step"], fingerprint(call["input"])].append(
                {"stage": stage, "ms": call["ms"]}
            )
    return {
        "callCounts": counts,
        "repeatedInputs": [
            {
                "step": step,
                "inputSha256": key,
                "calls": calls,
                "cacheEffect": CACHE_EFFECT.get(
                    step, "Requires the destination and render context."
                ),
            }
            for (step, key), calls in groups.items()
            if len(calls) > 1
        ],
    }


def compare(baseline: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:

    changes = {}
    for key in BUDGETS:
        first = baseline["medianMs"][key]
        difference = report["medianMs"][key] - first
        changes[key] = {
            "changePct": 100 * difference / first,
            "over15Pct": abs(difference) > 0.15 * first,
        }
    return {
        "identicalCallCounts": (
            baseline["requestTrace"]["summary"]["callCounts"]
            == report["requestTrace"]["summary"]["callCounts"]
        ),
        "sameDominantPhases": baseline["dominantPhases"] == report["dominantPhases"],
        "headlineMedians": changes,
    }


def print_details(report: dict[str, Any]) -> None:
    for title, sections in (
        ("Export phases", report["exportPhaseStats"]),
        ("Recompute profiles (separate from the budget samples)", report["computeProfileStats"]),
    ):
        print(f"\n{title}")
        print(f"{'Workload':<16} {'Step':<21} {'Median ms':>12} {'Max ms':>12}")
        for workload, steps in sections.items():
            for step, stats in steps.items():
                print(
                    f"{workload:<16} {step:<21} {stats['medianMs']:>12.2f} {stats['maxMs']:>12.2f}"
                )

    trace = report["requestTrace"]["summary"]
    counts = trace["callCounts"]
    print("\nRequest call counts")
    print(f"{'Step':<22}" + "".join(f"{stage:>17}" for stage in counts))
    for step in dict.fromkeys(step for stage in counts.values() for step in stage):
        print(f"{step:<22}" + "".join(f"{stage.get(step, 0):>17}" for stage in counts.values()))

    print("\nChart request steps (ms)")
    print(f"{'Step':<22}" + "".join(f"{kind:>17}" for kind in KINDS))
    durations = {
        kind: {call["step"]: call["ms"] for call in report["requestTrace"]["calls"][kind]}
        for kind in KINDS
    }
    for step in (
        "current",
        "decodePreparedJson",
        "compute_chart",
        "build_research_plan",
        "draw_plan",
        "save_chart",
    ):
        print(f"{step:<22}" + "".join(f"{durations[kind][step]:>17.2f}" for kind in KINDS))

    print("\nRepeated inputs (all call times in ms)")
    for group in trace["repeatedInputs"]:
        calls = ", ".join(f"{call['stage']} {call['ms']:.2f}" for call in group["calls"])
        print(f"{group['step']} [{group['inputSha256'][:12]}]  {calls}")
        print(f"  {group['cacheEffect']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="JSON file name within V2.0/outputs/v25-m9")
    parser.add_argument("--compare", help="Earlier JSON file within V2.0/outputs/v25-m9")
    parser.add_argument(
        "--write-browser-fixtures",
        action="store_true",
        help="Write the shared CSV payloads to V2.0/outputs/v23-phase5",
    )
    args = parser.parse_args()
    now = datetime.now(UTC)
    filename = args.output or now.strftime("measurement-%Y%m%dT%H%M%S%fZ.json")
    for name in (filename, args.compare):
        if name is not None and re.fullmatch(r"[a-zA-Z0-9_-]+\.json", name) is None:
            parser.error("Use a simple JSON file name, such as run-1.json.")
    directory = OUTPUTS / "v25-m9"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / filename
    if output.exists():
        parser.error(f"{filename} already exists.")
    baseline = (
        json.loads((directory / args.compare).read_text(encoding="utf-8")) if args.compare else None
    )
    script_hash = digest(Path(__file__).read_bytes())
    if baseline is not None and baseline["scriptSha256"] != script_hash:
        raise RuntimeError("Comparison requires two runs of the same script.")
    fixture_hashes = write_browser_fixtures() if args.write_browser_fixtures else {}
    print("Measuring three 100,000-row repetitions", flush=True)
    case, raw, prepared = measure_core()
    runs = cast(list[dict[str, float]], case["runs"])
    medians = {key: median(run[key] for run in runs) for key in runs[0]}
    print("Profiling recompute and tracing local requests", flush=True)
    profiles = {kind: [profile_compute(prepared, kind) for _ in runs] for kind in KINDS}
    trace, result_hashes = trace_requests(raw, prepared)
    trace["summary"] = summarize_trace(trace)
    for kind, samples in profiles.items():
        if {sample["resultSha256"] for sample in samples} != {result_hashes[kind]}:
            raise RuntimeError(f"{kind}: profiled and stored chart results differ.")
    if baseline is not None and baseline["datasetSha256"] != case["datasetSha256"]:
        raise RuntimeError("Comparison fixture differs.")
    dominant = {
        prefix + kind.title() + "Ms": max(
            ("geometry", kind) if kind == "png" else ("geometry", "rasterPreparation", kind),
            key=lambda phase: medians[f"{prefix}_{phase}Ms"],
        )
        for prefix in EXPORTS
        for kind in FORMATS
    }
    for kind, samples in profiles.items():
        dominant[kind + "RecomputeMs"] = max(
            samples[0]["stepsMs"],
            key=lambda step: median(sample["stepsMs"][step] for sample in samples),
        )
    report = {
        **case,
        "measuredAt": now.isoformat(),
        "scriptSha256": script_hash,
        "python": platform.python_version(),
        "os": platform.platform(),
        "browserFixtureSha256": fixture_hashes,
        "medianMs": medians,
        "budgetsMs": BUDGETS,
        "dominantPhases": dominant,
        "exportPhaseStats": {
            prefix: timing_stats(
                [
                    {step: run[f"{prefix}_{step}Ms"] for step in PHASES}
                    | {"allFormats": run[prefix + "AllFormatsMs"]}
                    for run in runs
                ]
            )
            for prefix in EXPORTS
        },
        "computeProfiles": profiles,
        "computeProfileStats": {
            kind: timing_stats(
                [
                    sample["stepsMs"]
                    | {"otherCompute": sample["otherComputeMs"], "total": sample["totalMs"]}
                    for sample in samples
                ]
            )
            for kind, samples in profiles.items()
        },
        "requestTrace": trace,
    }
    if baseline is not None:
        report["comparison"] = compare(baseline, report)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{'Measurement':<28} {'Limit ms':>10} {'Median ms':>12} {'Max ms':>12}   Status")
    for key, budget in BUDGETS.items():
        worst = report["maxMs"][key]
        print(
            f"{key:<28} {budget:>10} {medians[key]:>12.2f} {worst:>12.2f}   "
            f"{'over budget' if worst > budget else 'within budget'}"
        )
    print_details(report)
    if baseline is not None:
        print(json.dumps(report["comparison"], indent=2))
    print(f"Saved V2.0/outputs/v25-m9/{filename}")


if __name__ == "__main__":
    main()
