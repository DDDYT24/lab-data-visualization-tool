"""Work that 2.5.0 saved opens as it was, and goes on with everything that was chosen.

``contracts/fixtures/v25-store`` holds a store the code of v2.5.0 wrote (``scripts/saved_work.py``),
without its pictures, and today's answers for it, which the web reads with its own schemas.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_stored_results import same

from labviz_api.research_chart_store import CHART_VIEW_VERSION
from scripts.saved_work import FIXTURE, answers, client, unlock, unpack

ANSWERS: dict[str, Any] = json.loads((FIXTURE / "answers.json").read_text(encoding="utf-8"))
#: What the web asks for when only the title of each chart is changed.
GOES_ON: dict[str, Any] = json.loads((FIXTURE / "goes-on.json").read_text(encoding="utf-8"))
SAVED = (
    "research_charts",
    "research_panel_headers",
    "research_revisions",
    "research_figure_boards",
)


def rows(root: Path) -> dict[str, list[Any]]:
    with closing(sqlite3.connect(root / "labviz.db")) as connection:
        return {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
            for table in SAVED
        }


@pytest.fixture
def store(tmp_path: Path) -> Iterator[tuple[Path, TestClient]]:
    unpack(tmp_path)
    with client(tmp_path) as api:
        unlock(api)
        yield tmp_path, api


def test_everything_is_answered_as_recorded_and_nothing_is_rewritten(
    store: tuple[Path, TestClient],
) -> None:
    root, api = store
    before = rows(root)
    assert answers(api) == ANSWERS, "Changed on purpose? Run `python -m scripts.saved_work answers`"
    assert rows(root) == before


@pytest.mark.parametrize("url", GOES_ON)
def test_a_chart_goes_on_with_what_was_chosen(store: tuple[Path, TestClient], url: str) -> None:
    root, api = store
    before = rows(root)
    old = api.get(url).json()
    base = url.partition("/charts/")[0]
    head = api.get(base).json()
    revision = head["revisionId"]
    while revision != old["revisionId"]:
        # The table of counts that 2.5 put in the place of the measurements is taken back.
        body = {"direction": "undo", "expectedRevision": revision}
        revision = api.post(f"{base}/history", json=body).json()["revisionId"]
    saved = api.post(f"{base}/charts", json={"revisionId": revision, "spec": GOES_ON[url]})
    assert saved.status_code == 200, saved.text
    new = saved.json()
    assert new["spec"] == old["spec"] | {"title": "Changed"}
    assert new["chosenStyles"] == old["chosenStyles"]
    same(old["groups"], new["groups"])
    drawn, again = (
        api.get(f"{base}/charts/{chart['id']}/plan").json()["panels"][0] for chart in (old, new)
    )
    same(drawn["marks"], again["marks"])
    same(drawn["axes"]["x"], again["axes"]["x"])
    after = rows(root)
    assert all(row in after[table] for table in SAVED for row in before[table])


def test_another_view_of_a_chart_has_another_version(store: tuple[Path, TestClient]) -> None:
    """The first page kept with a chart is read by its version: one that lacks a field the web
    requires would close every chart saved until then."""
    _, api = store
    fields = {
        1: "analysis chosenStyles columnNumbers counts createdAt densityMethods excluded groups "
        "hasPlan id marksFit normalisation observations offset pairCount pairs resultSha256 "
        "revisionId rows sources spec totalRows"
    }
    view = api.get(next(iter(GOES_ON))).json()
    assert " ".join(sorted(view)) == fields[CHART_VIEW_VERSION], "Raise CHART_VIEW_VERSION too"
