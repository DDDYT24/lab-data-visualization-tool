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


def header_of(root: Path, chart: str, change: dict[str, Any] | None = None) -> dict[str, Any]:
    """What is kept of a chart beside its result, after ``change`` was written into it."""
    with closing(sqlite3.connect(root / "labviz.db")) as connection, connection:
        found = connection.execute(
            "SELECT header_json FROM research_panel_headers WHERE id=?", (chart,)
        ).fetchone()
        header: dict[str, Any] = json.loads(found[0]) | (change or {})
        connection.execute(
            "UPDATE research_panel_headers SET header_json=? WHERE id=?",
            (json.dumps(header), chart),
        )
    return header


def test_a_page_kept_with_a_chart_is_one_2_5_can_read(store: tuple[Path, TestClient]) -> None:
    """2.5 answers `firstPage` as it stands with the names of the chart, whoever wrote it."""
    root, api = store
    url, old = next(
        (url, old)
        for url in GOES_ON
        if (old := api.get(url).json())["revisionId"]
        == api.get(url.partition("/charts/")[0]).json()["revisionId"]
    )
    base = url.partition("/charts/")[0]
    body = {"revisionId": old["revisionId"], "spec": GOES_ON[url]}
    new = api.post(f"{base}/charts", json=body).json()
    header = header_of(root, new["id"])
    assert header["firstPageVersion"] == CHART_VIEW_VERSION
    assert set(header_of(root, old["id"])) == set(header) - {"firstPageVersion"}
    own = {name: new[name] for name in ("id", "revisionId", "createdAt", "hasPlan")}
    assert header["firstPage"] | own == new
    assert set(header_of(root, old["id"])["firstPage"]) <= set(header["firstPage"])

    # This version reads it only as its own; every other is built from the result.
    page = {**header["firstPage"], "totalRows": -1}
    for version, rows_told in (
        (CHART_VIEW_VERSION, -1),
        (CHART_VIEW_VERSION + 1, new["totalRows"]),
    ):
        header_of(root, new["id"], {"firstPage": page, "firstPageVersion": version})
        assert api.get(f"{base}/charts/{new['id']}").json()["totalRows"] == rows_told

    # A figure is told nothing of it.
    body = {"panelChartIds": [new["id"], old["id"]]}
    board = api.post(f"{base}/figure-boards?deferArtifacts=true", json=body)
    assert board.status_code == 202, board.text
    told, before = board.json()["panels"]
    assert set(told) == set(before)


def names(value: Any, above: str = "") -> Iterator[str]:
    """Every field of an answer, with those it stands in."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield above + key
            yield from names(inner, f"{above}{key}.")
    elif isinstance(value, list):
        for inner in value:
            yield from names(inner, above)


def test_another_view_of_a_chart_has_another_version(store: tuple[Path, TestClient]) -> None:
    """The first page kept with a chart is read by its version: one that lacks a field the web
    requires, at any depth, would close every chart saved until then."""
    _, api = store
    recorded = json.loads((FIXTURE / "view-fields.json").read_text(encoding="utf-8"))
    fields = {name for url in GOES_ON for name in names(api.get(url).json())}
    # The spec is the chart's own, whatever the version of the view.
    told = sorted(name for name in fields if not name.startswith("spec."))
    assert told == recorded.get(str(CHART_VIEW_VERSION)), (
        "Raise CHART_VIEW_VERSION and record its fields beside the others in view-fields.json"
    )
