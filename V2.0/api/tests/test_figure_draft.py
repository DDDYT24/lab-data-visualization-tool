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
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_figure_board import charts

import labviz_api.research_figure_draft as drafts
from labviz_api.main import create_app
from labviz_api.research_figure_render import DRAFT_PIXELS, figure_elements, render_board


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
    found = {(e["kind"], e["panel"], e["note"]): e["box"] for e in view["elements"]}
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
    _, _, spec, plans, _, _ = laid_out["args"]
    original = Figure.savefig

    def capture(drawn: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(drawn, *args, **kwargs)
        if not seen:
            axes = [ax for ax in drawn.axes if not (ax.get_gid() or "").startswith("fit-")]
            renderer = drawn.canvas.get_renderer()
            seen.extend(figure_elements(drawn, axes[:3], spec, plans, set(), renderer))
        return result

    monkeypatch.setattr(Figure, "savefig", capture)
    assert client.post(base + "/figure-boards", json=body).status_code == 200
    assert [(e["kind"], e["panel"], e["note"]) for e in seen] == [
        (e["kind"], e["panel"], e["note"]) for e in view["elements"]
    ]
    for mine, theirs in zip(view["elements"], seen, strict=True):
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
    return opened[0].app.state.figure_drafts.active


def test_a_draft_is_drawn_while_the_job_queue_is_full(opened: Any) -> None:
    client, _, ids, draw, _ = opened
    slots = client.app.state.figure_jobs.slots
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
    try:
        assert draw(figure(ids[:1], "A")).status_code == 200
    finally:
        slots.release()
        slots.release()


def test_the_kept_charts_are_drawn_again_unchanged_and_freed(opened: Any) -> None:
    client, base, ids, draw, _ = opened
    body = figure(ids, "ABC", layout=ROW, palette={"categorical": "okabe_ito"})
    body["panels"][0]["annotations"] = NOTES
    once = draw(body, 1).json()
    kept = client.app.state.figure_drafts.kept[1]
    before = json.dumps(kept, sort_keys=True, default=str)
    again = draw(body, 2).json()
    assert {**again, "sequence": 1} == once
    assert json.dumps(kept, sort_keys=True, default=str) == before
    assert client.post(base + "/figure-boards", json=body).status_code == 200
    assert client.app.state.figure_drafts.kept is None


def test_a_draft_that_cannot_be_drawn_says_why(opened: Any) -> None:
    _, _, ids, draw, _ = opened
    body = figure(ids[:1], "A")
    body["panels"][0]["annotations"] = [{"kind": "hline", "value": 1e9, "label": ""}]
    refused = draw(body)
    assert refused.status_code == 422 and refused.json()["code"] == "annotation-outside"
    assert draw(figure(["missing"], "A")).json()["code"] == "figure-chart-unavailable"
    assert draw(figure(ids[:1], "A"), 2).status_code == 200
