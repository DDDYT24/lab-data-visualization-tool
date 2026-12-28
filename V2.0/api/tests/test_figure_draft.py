"""Draft renders of an unsaved figure: element boxes, newest wins, nothing stored."""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_bound_brackets import bracket
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_figure_board import charts
from test_research_tests import R09, chart, r01, reference

import labviz_api.research_figure_draft as drafts
from labviz_api.figure_spec import BracketNote, FigureSpec
from labviz_api.main import create_app
from labviz_api.research_figure_render import DRAFT_PIXELS, figure_elements, render_board
from labviz_api.research_figure_sources import scientific_source, source


@pytest.fixture
def opened(tmp_path: Path) -> Any:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        identifier = project(client)
        ids = [item["id"] for item in charts(client, identifier)]
        base = f"/api/v1/projects/{identifier}/research"

        def draw(body: dict[str, Any], sequence: int = 1, session: str = "one") -> Any:
            query = f"?session={session}&sequence={sequence}"
            return client.post(base + "/figure-drafts" + query, json=body)

        yield client, base, ids, draw, config


def rows(database: Path) -> dict[str, int]:
    with sqlite3.connect(database) as connection:
        names = [
            name
            for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        return {
            name: connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            for name in names
        }


ROW = {"rows": 1, "cols": 3}
NOTES = [
    {"kind": "text", "x": 0.0, "y": 3.0, "text": "Peak"},
    {"kind": "hline", "value": 2.0, "label": "Limit"},
    {"kind": "rect", "x": [0.0, 0.5], "y": [1.0, 2.0], "label": ""},
]


def test_a_draft_states_every_element_and_writes_nothing(opened: Any) -> None:
    client, base, ids, draw, config = opened
    body = figure(
        ids[:1],
        "AB",
        title="Figure",
        layout={"rows": 1, "cols": 2, "labelStyle": "journal", "labelTitle": True},
        canvas={"sizePreset": "journal_183"},
    )
    body["panels"][1]["annotations"] = NOTES
    stored = rows(config.database_path), client.get(base + "/figure-boards").json()
    objects = sorted(str(p) for p in tmp_files(config))
    response = draw(body)
    assert response.status_code == 200, response.text
    view = response.json()
    assert (rows(config.database_path), client.get(base + "/figure-boards").json()) == stored
    assert sorted(str(p) for p in tmp_files(config)) == objects

    with Image.open(io.BytesIO(base64.b64decode(view["image"]))) as image:
        assert image.size == (view["width"], view["height"]) and image.width == DRAFT_PIXELS
    found = {(e["kind"], e["panel"], e["index"]): e["box"] for e in view["elements"]}
    assert len(found) == len(view["elements"])
    assert {("title", None, None), ("panel", "A", None), ("panelTitle", "B", None)} <= set(found)
    assert {("panelLabel", "B", None), ("yAxis", "A", None), ("xAxis", "A", None)} <= set(found)
    assert [key for key in found if key[0] == "note"] == [("note", "B", n) for n in range(3)]
    assert all(0 <= edge <= 1 for x, y, w, h in found.values() for edge in (x, y, x + w, y + h))
    # Panel B is on the right; its notes are inside it and its title above it.
    left, top, width, height = found["panel", "B", None]
    assert left > found["panel", "A", None][0]
    for n in range(3):
        x, y, w, h = found["note", "B", n]
        assert left - 0.01 <= x and x + w <= left + width + 0.01
        assert top - 0.01 <= y and y + h <= top + height + 0.01
    assert found["panelTitle", "B", None][1] < top
    # The axes are beside the panel; a box holds the labels of every tick, not a title alone.
    assert found["xAxis", "B", None][1] >= top + height
    x, _, w, h = found["yAxis", "B", None]
    assert x + w <= left and h > height / 2


def tmp_files(config: Any) -> list[Path]:
    root = Path(config.object_storage_root)
    return [path for path in root.rglob("*") if path.is_file()] if root.exists() else []


def test_the_boxes_of_a_draft_are_those_of_the_saved_figure(
    opened: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids, draw, _ = opened
    from matplotlib.figure import Figure

    import labviz_api.research_figure_render as render

    body = figure(ids, "ABC", title="Figure", layout=ROW, canvas={"sizePreset": "journal_183"})
    body["panels"][0]["annotations"] = NOTES
    seen: list[Any] = []
    laid_out: dict[str, Any] = {}

    def keep(*args: Any) -> Any:
        laid_out["args"] = args
        return figure_elements(*args)

    monkeypatch.setattr(render, "figure_elements", keep)
    view = draw(body).json()
    _, _, _, spec, plans, *_ = laid_out["args"]
    original = Figure.savefig

    def capture(drawn: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(drawn, *args, **kwargs)
        if not seen:
            axes = [ax for ax in drawn.axes if not (ax.get_gid() or "").startswith("fit-")]
            renderer = drawn.canvas.get_renderer()
            legends = [ax.get_legend() for ax in axes[:3]]
            seen.extend(figure_elements(drawn, axes[:3], legends, spec, plans, set(), renderer, {}))
        return result

    monkeypatch.setattr(Figure, "savefig", capture)
    assert client.post(base + "/figure-boards", json=body).status_code == 200
    # The edges between panels are no drawing, only a place to take hold of.
    parts = [e for e in view["elements"] if not e["kind"].endswith("Edge")]
    assert [(e["kind"], e["panel"], e["index"]) for e in seen] == [
        (e["kind"], e["panel"], e["index"]) for e in parts
    ]
    for mine, theirs in zip(parts, seen, strict=True):
        # Text is measured in whole pixels, which are larger in the draft.
        assert mine["box"] == pytest.approx(theirs["box"], abs=0.008), mine


def test_a_newer_draft_ends_the_one_before_it(opened: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, ids, draw, _ = opened
    entered, release = threading.Event(), threading.Event()
    drawn: list[str] = []

    def slow(sources: Any, spec: Any, **kwargs: Any) -> Any:
        if not entered.is_set():
            entered.set()
            assert release.wait(30)
        result = render_board(sources, spec, **kwargs)
        drawn.append(spec.title)
        return result

    monkeypatch.setattr(drafts, "render_board", slow)
    answers: dict[int, Any] = {}

    def ask(sequence: int) -> threading.Thread:
        body = figure(ids[:1], "A", title=f"Draft {sequence}")
        run = threading.Thread(target=lambda: answers.update({sequence: draw(body, sequence)}))
        run.start()
        return run

    first = ask(1)
    assert entered.wait(10)
    third = ask(3)
    # A request that was overtaken on its way is refused while the newer one still waits.
    while ("one", 3) not in {(key[1], value[0]) for key, value in active(opened).items()}:
        assert third.is_alive()
    assert draw(figure(ids[:1], "A"), 2).json() == {"sequence": 2, "superseded": True}
    release.set()
    first.join(30)
    third.join(30)
    assert answers[1].json() == {"sequence": 1, "superseded": True}
    assert answers[3].json()["superseded"] is False and drawn == ["Draft 3"]
    assert not active(opened)


def active(opened: Any) -> Any:
    return opened[0].app.state.research.figures.drafts.active


def test_an_overtaken_draft_gives_its_thread_back_while_others_work(opened: Any) -> None:
    _, _, ids, draw, config = opened
    execution = opened[0].app.state.research.figures.drafts.execution
    answers: dict[int, Any] = {}

    def ask(sequence: int) -> threading.Thread:
        body = figure(ids[:1], "A")
        run = threading.Thread(target=lambda: answers.update({sequence: draw(body, sequence)}))
        run.start()
        return run

    with execution:
        first = ask(1)
        while not active(opened):
            assert first.is_alive()
        second = ask(2)
        # The long work has not ended, and only the newest draft still waits for it.
        first.join(10)
        assert answers[1].json() == {"sequence": 1, "superseded": True}
        assert second.is_alive()
    second.join(30)
    assert answers[2].json()["superseded"] is False


def test_a_project_deleted_while_its_charts_are_read_is_not_kept(
    opened: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, ids, draw, _ = opened
    held = client.app.state.research.figures.drafts

    def deleted(*args: Any) -> Any:
        held.forget()
        return source(*args)

    monkeypatch.setattr(drafts, "source", deleted)
    assert draw(figure(ids[:1], "A")).status_code == 200
    assert held.kept is None


def test_a_draft_is_drawn_while_the_job_queue_is_full(opened: Any) -> None:
    client, _, ids, draw, _ = opened
    slots = client.app.state.research.figures.jobs.slots
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
    try:
        assert draw(figure(ids[:1], "A")).status_code == 200
    finally:
        slots.release()
        slots.release()


def test_the_kept_charts_are_drawn_again_unchanged_and_freed(
    opened: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids, draw, _ = opened
    import labviz_api.research_figure_render as render

    body = figure(ids, "ABC", layout=ROW, palette={"categorical": "okabe_ito"})
    body["panels"][0]["annotations"] = NOTES
    once = draw(body, 1).json()
    kept = client.app.state.research.figures.drafts.kept[1]
    before = json.dumps(kept, sort_keys=True, default=str)
    # Only what changed is planned again, and a plan used twice is drawn as a new one.
    monkeypatch.setattr(render, "build_research_plan", lambda *_, **__: pytest.fail("planned"))
    again = draw(body, 2).json()
    assert {**again, "sequence": 1} == once
    assert json.dumps(kept, sort_keys=True, default=str) == before
    monkeypatch.undo()
    plain = draw(body | {"palette": {"categorical": "grayscale"}}, 3).json()
    client.app.state.research.figures.drafts.forget()
    fresh = draw(body | {"palette": {"categorical": "grayscale"}}, 4).json()
    assert {**fresh, "sequence": 3} == plain and plain["image"] != once["image"]
    assert client.post(base + "/figure-boards", json=body).status_code == 200
    assert client.app.state.research.figures.drafts.kept is None


def test_a_draft_that_cannot_be_drawn_says_why(opened: Any) -> None:
    _, _, ids, draw, _ = opened
    body = figure(ids[:1], "A")
    body["panels"][0]["annotations"] = [{"kind": "hline", "value": 1e9, "label": ""}]
    refused = draw(body)
    assert refused.status_code == 422 and refused.json()["code"] == "annotation-outside"
    assert draw(figure(["missing"], "A")).json()["code"] == "figure-chart-unavailable"
    assert draw(figure(ids[:1], "A"), 2).status_code == 200


def test_the_first_chart_listed_stands_for_a_panel_whatever_lies_lowest(
    opened: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, base, ids, draw, _ = opened
    revision = client.get(base).json()["revisionId"]
    layers = []
    for kind, title, index in (("grouped_strip", "Points", 1), ("violin", "Spread", 0)):
        saved = client.post(
            base + "/charts",
            json={"revisionId": revision, "spec": {"kind": kind, "title": title}},
        )
        assert saved.status_code == 200, saved.text
        layers.append({"kind": "chart", "chartId": saved.json()["id"], "style": {"zIndex": index}})
    body = figure(ids[:1], "A")
    body["panels"][0]["layers"] = layers
    used: list[Any] = []

    def seen(sources: Any, spec: Any, **kwargs: Any) -> Any:
        used.append(([item["title"] for item in sources], len(kwargs["layers"][0])))
        return render_board(sources, spec, **kwargs)

    monkeypatch.setattr(drafts, "render_board", seen)
    assert draw(body).status_code == 200
    board = client.post(base + "/figure-boards", json=body).json()
    assert used == [(["Points"], 2)]
    assert [panel["title"] for panel in board["panels"]] == ["Points"]


def test_legends_and_brackets_are_parts_also_on_a_shared_axis() -> None:
    compared = chart(r01(), test={"method": "welch_t"})
    factors = chart(reference("R09_two_factor", R09), kind="factor_strip")
    spec = FigureSpec.model_validate(
        figure(["compared", "factors"], "AB", layout={"rows": 1, "cols": 2}, axisMode="shared_y")
    )
    spec.panels[0].annotations = [
        BracketNote(x=[0, 1], y=2, label="n.s."),
        bracket(chartId="compared"),
    ]
    sources = [scientific_source(compared, "a"), scientific_source(factors, "b")]
    for layer in sources:
        layer["ySignature"] = sources[0]["ySignature"]
    _, scene = render_board(sources, spec, draft=True)
    found = {(e["kind"], e["panel"], e["index"]): e["box"] for e in scene["elements"]}
    assert ("legend", "B", None) in found
    left, top, width, height = found["panel", "A", None]
    for note in range(2):
        x, y, w, h = found["note", "A", note]
        # The bracket spans both groups inside the panel.
        assert left <= x and x + w <= left + width and w > width / 4
        assert top - 0.01 <= y and y + h <= top + height
