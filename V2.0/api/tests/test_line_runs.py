"""A line chart never joins two runs of a table, and one saved before 2.7 keeps its look."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import pytest
from matplotlib.figure import Figure

from labviz_api.classic_chart_render import render_chart
from labviz_api.models import ChartAnalysis, ChartSpec
from labviz_api.processing import analyze_chart, classic_plan, default_chart_spec
from labviz_api.render_plan import RenderPlan
from labviz_api.sample_catalog import SAMPLES_ROOT

TIMES = [0, 5, 10, 15]


def table(x: list[Any], **columns: list[Any]) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "y": [float(i) for i in range(len(x))], **columns})


def drawn(plan: dict[str, Any]) -> list[tuple[str, list[list[float]]]]:
    """The kind of each mark and the X values it joins, one list for each unbroken line."""
    marks = []
    for mark in plan["panels"][0]["marks"]:
        edges = [0, *mark.get("breaks", []), len(mark["x"])]
        marks.append(
            (mark["kind"], [mark["x"][a:b] for a, b in zip(edges, edges[1:], strict=False)])
        )
    return marks


def new_chart(frame: pd.DataFrame, **changes: Any) -> ChartSpec:
    fields = {"type": "line", "xAxis": {"field": "x", "title": "x", "unit": ""}, "groupField": None}
    series = [{"field": "y", "label": "y", "color": "#2563EB"}]
    return ChartSpec.model_validate(
        {**default_chart_spec(frame, "line"), **fields, "series": series, **changes}
    )


def plans(frame: pd.DataFrame, chart: ChartSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    analysis = analyze_chart(frame, chart)
    full = classic_plan(frame, chart, analysis)
    preview = classic_plan(frame, chart, analysis, detail="preview")
    assert full and preview
    for plan in (full, preview):
        RenderPlan.model_validate_json(json.dumps(plan))
    return full, preview


@pytest.mark.parametrize("grouped", [True, False])
def test_the_repeated_runs_sample_draws_a_line_for_each_run(grouped: bool) -> None:
    frame = pd.read_excel(SAMPLES_ROOT / "02_repeated_runs.xlsx")
    chart = ChartSpec.model_validate(default_chart_spec(frame))
    if not grouped:
        chart = chart.model_copy(update={"group_field": None})
    full, preview = plans(frame, chart)
    marks = drawn(full)
    assert marks == drawn(preview)
    assert [len(lines) for _, lines in marks] == ([3, 3] if grouped else [6])
    assert all(line == TIMES for _, lines in marks for line in lines)
    assert len(full["panels"][0]["legend"]) == len(marks)


@pytest.mark.parametrize(
    ("frame", "source", "fields", "lines"),
    [
        # A column tells them apart, also where the rows are sorted by X.
        (
            table([0, 0, 5, 5, 9, 9], dish=["a", "b"] * 3),
            "columns",
            ["dish"],
            [[0, 5, 9], [0, 5, 9]],
        ),
        # Runs measured at different times: only the name of the column says so.
        (
            table([0, 1, 5, 6, 9, 10], Replicate=[1, 2] * 3),
            "columns",
            ["Replicate"],
            [[0, 5, 9], [1, 6, 10]],
        ),
        (
            table([0, 1, 5, 6, 9, 10], 重复编号=[1, 2] * 3),
            "columns",
            ["重复编号"],
            [[0, 5, 9], [1, 6, 10]],
        ),
        # Neither column is enough alone; one that numbers the rows tells nothing.
        (
            table(
                [0, 5] * 4,
                row=list(range(8)),
                drug=["A"] * 4 + ["B"] * 4,
                plate=[1, 1, 2, 2] * 2,
            ),
            "columns",
            ["drug", "plate"],
            [[0, 5]] * 4,
        ),
        # Without a column, X starts again.
        (table([0, 5, 9, 0, 5, 9]), "order", [], [[0, 5, 9]] * 2),
        (table([9, 5, 0, 9, 5, 0]), "order", [], [[9, 5, 0]] * 2),
        (table([0, 5, 9, 1, 6, 10]), "order", [], [[0, 5, 9], [1, 6, 10]]),
        (table(["Mon", "Tue", "Mon", "Tue"]), "order", [], [[0, 1]] * 2),
        # One run stays one line, whatever else the table holds.
        (table([0, 5, 9]), "single", [], [[0, 5, 9]]),
        (table([0, 5, 9, 12], stage=["a", "a", "b", "b"]), "single", [], [[0, 5, 9, 12]]),
    ],
)
def test_runs_are_told_apart(
    frame: pd.DataFrame, source: str, fields: list[str], lines: list[list[float]]
) -> None:
    chart = new_chart(frame)
    (series,) = analyze_chart(frame, chart)["series"]
    assert series["runs"] == {"source": source, "fields": fields, "count": len(lines)}
    full, _ = plans(frame, chart)
    assert drawn(full) == [("polyline", lines)]


@pytest.mark.parametrize(
    "x",
    [
        [0, 0, 5, 5, 9, 9],  # replicates side by side, and nothing names them
        [0, 1, 2, 1, 0],  # out and back: one loop, or two runs
        [9, 0, 5],
    ],
)
def test_no_line_is_drawn_where_the_rows_do_not_tell_the_runs(x: list[int]) -> None:
    frame = table(x)
    chart = new_chart(frame)
    (series,) = analyze_chart(frame, chart)["series"]
    assert series["runs"]["source"] == "unknown"
    full, preview = plans(frame, chart)
    assert drawn(full) == drawn(preview) == [("points", [x])]
    # The user may know better: every row in one line, as before.
    joined, _ = plans(frame, new_chart(frame, runs=None))
    assert drawn(joined) == [("polyline", [x])]


def test_the_export_draws_the_breaks_of_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = table([0, 5, 9, 0, 5, 9])
    original = Figure.savefig
    found: list[list[float]] = []

    def capture(figure: Any, *args: Any, **kwargs: Any) -> Any:
        found.extend(list(line.get_xdata()) for line in figure.axes[0].get_lines())
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    assert render_chart(frame, new_chart(frame))
    (line,) = found
    assert [None if math.isnan(x) else x for x in line] == [0, 5, 9, None, 0, 5, 9]


def test_a_reduced_preview_keeps_the_breaks_between_long_runs() -> None:
    x = [float(i) for i in range(3000)]
    frame = table(x * 2)
    _, preview = plans(frame, new_chart(frame))
    (mark,) = preview["panels"][0]["marks"]
    (start,) = mark["breaks"]
    assert mark["decimation"]["drawn"] == len(mark["x"]) < 6000
    assert mark["x"][: start + 1] == [*sorted(mark["x"][:start]), mark["x"][start]]
    assert mark["x"][start] < 50 and mark["x"][start - 1] > 2950
    assert mark["x"][start:] == sorted(mark["x"][start:])


def test_the_analysis_response_names_the_runs() -> None:
    frame = table([0, 5, 0, 5], dish=["a", "a", "b", "b"])
    chart = new_chart(frame)
    analysis = analyze_chart(frame, chart)
    sent = ChartAnalysis.model_validate({"projectId": "p", **analysis}).model_dump(mode="json")
    assert sent["series"][0]["runs"] == {"source": "columns", "fields": ["dish"], "count": 2}
    assert [point["run"] for point in sent["series"][0]["points"]] == [0, 0, 1, 1]


# Drawn by 2.6 and by the commit before this rule: a saved chart says nothing about runs.
SAVED = {
    "line": "6c8df3808f3214f4b472573c89a5ad5f3dc6be35f3feb776066113e05e4466f7",
    "scatter": "65d5a4393b86edce541f5d491d462e91abc7fe03dc3e131f3a90a407589fc7bf",
}


@pytest.mark.parametrize("kind", SAVED)
def test_a_saved_chart_keeps_its_plan(kind: str) -> None:
    frame = table([0, 5, 9, 0, 5, 9], replicate=[1, 1, 1, 2, 2, 2])
    chart = ChartSpec.model_validate(
        {
            "schemaVersion": 1,
            "type": kind,
            "title": "Saved",
            "xAxis": {"field": "x", "title": "Time", "unit": "min"},
            "yAxis": {"field": "y", "title": "Signal", "unit": "mV"},
            "series": [{"field": "y", "label": "Signal", "color": "#2563EB"}],
            "panelCount": 1,
            "export": {
                "format": "png",
                "dpi": 300,
                "sizePreset": "single-column",
                "grayscalePreview": False,
            },
        }
    )
    assert "runs" not in chart.model_dump(mode="json")
    full, _ = plans(frame, chart)
    assert full["planHash"] == SAVED[kind]
