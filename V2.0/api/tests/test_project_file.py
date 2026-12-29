"""A project saved as one file, opened somewhere else, and what a file by others can do."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from test_chart_tables_beside_data import MEASUREMENTS, STRUCK, TABLES, Research, tables
from test_figure_layout import figure
from test_reproduction_bundle import changed
from test_research_api import project, settings, unlock
from test_research_figure_jobs import wait_state
from test_table_projects import table_project

from labviz_api import __version__, project_file, reproduction_bundle, research_work
from labviz_api.main import create_app
from labviz_api.project_file import ProjectContents
from labviz_api.refusals import PreparationError
from labviz_api.reproduction_bundle import BundleTable
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_figure_jobs import draw_files
from labviz_api.research_preparation import PreparationPlan

API = "/api/v1"


@pytest.fixture
def here(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path / "here"))) as client:
        unlock(client)
        yield client


@pytest.fixture
def there(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path / "there"))) as client:
        unlock(client)
        yield client


def ready(client: TestClient, session: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = client.get(f"{API}/jobs/{session['job']['id']}").json()
        if job["stage"] in {"ready", "failed"}:
            return dict(job)
        time.sleep(0.05)
    raise AssertionError("The project did not become ready.")


def saved(client: TestClient, identifier: str) -> bytes:
    response = client.get(f"{API}/projects/{identifier}/file")
    assert response.status_code == 200, response.text
    assert ".labviz" in response.headers["content-disposition"]
    return response.content


def sent(client: TestClient, payload: bytes) -> Any:
    return client.post(f"{API}/projects/file", files={"file": ("mine.labviz", payload)})


def opened(client: TestClient, payload: bytes) -> tuple[str, dict[str, Any]]:
    response = sent(client, payload)
    assert response.status_code == 201, response.text
    session = response.json()
    return session["projectId"], ready(client, session)


def listed(client: TestClient) -> list[str]:
    return [item["id"] for item in client.get(f"{API}/projects").json()["projects"]]


def example(client: TestClient, slug: str = "six-panels") -> str:
    session = client.post(f"{API}/examples/{slug}/projects", json={"locale": "en"}).json()
    assert ready(client, session)["stage"] == "ready"
    base = f"{API}/projects/{session['projectId']}/research"
    for board in client.get(base + "/figure-boards").json()["boards"]:
        wait_state(client, f"{base}/figure-boards/{board['id']}")
    return str(session["projectId"])


def unzipped(payload: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def zipped(entries: dict[str, bytes], **options: Any) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", **options) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    return stream.getvalue()


def with_contents(payload: bytes, change: Callable[[Any], None]) -> bytes:
    entries = unzipped(payload)
    entries["project.json"] = changed(entries["project.json"], change)
    return zipped(entries)


def contents(payload: bytes) -> dict[str, Any]:
    """The contents with each new id replaced by its place."""
    text = unzipped(payload)["project.json"].decode()
    told = json.loads(text)
    drawn = [item.pop("drawn") for item in told["figures"]]
    text = json.dumps(told)
    for kind in ("revisions", "charts"):
        for place, item in enumerate(told[kind]):
            text = text.replace(item["id"], f"{kind} {place}")
    return {**json.loads(text), "drawn": drawn}


def hashes(client: TestClient, identifier: str) -> dict[str, list[str]]:
    base = f"{API}/projects/{identifier}/research"

    def of(path: str) -> str:
        answer = client.get(base + path)
        assert answer.status_code == 200, (path, answer.text)
        return str(answer.json()["planHash"])

    boards = [
        client.get(f"{base}/figure-boards/{item['id']}").json()
        for item in client.get(base + "/figure-boards").json()["boards"]
    ]
    return {
        "charts": [
            of(f"/charts/{item['id']}/plan")
            for item in client.get(base + "/charts").json()["charts"]
        ],
        "panels": [
            of(f"/figure-boards/{board['id']}/plans/{panel['label']}")
            for board in boards
            for panel in board["panels"]
        ],
    }


def test_a_project_goes_to_another_profile_and_back(here: TestClient, there: TestClient) -> None:
    first = example(here)
    base = f"{API}/projects/{first}/research"
    file = saved(here, first)
    second, job = opened(there, file)
    assert (job["stage"], job["errorCode"]) == ("ready", None), job
    back = saved(there, second)
    assert contents(back) == contents(file)
    assert hashes(there, second) == hashes(here, first)
    assert len(hashes(here, first)["panels"]) == 6
    # The tables and results are the same bytes.
    same = {name: body for name, body in unzipped(file).items() if name != "project.json"}
    assert {name: body for name, body in unzipped(back).items() if name != "project.json"} == same
    third, job = opened(here, back)
    assert (job["stage"], job["errorCode"]) == ("ready", None), job
    assert contents(saved(here, third)) == contents(file)
    # Its parts work: a figure's file, a point of a chart, the template on new data.
    base = f"{API}/projects/{second}/research"
    board = there.get(base + "/figure-boards").json()["boards"][0]["id"]
    assert there.get(f"{base}/figure-boards/{board}/artifact/tiff").content[:2] == b"II"
    assert there.get(f"{base}/figure-boards/{board}/interaction").status_code == 200


def shown(charts: list[str]) -> dict[str, Any]:
    return figure(charts, "AB"[: len(charts)], layout={"rows": 1, "cols": len(charts)})


def small(client: TestClient) -> tuple[Research, str]:
    """A project with two steps, one undone, a chart of each, both chart tables and a figure of a
    chart brought from another project."""
    research = Research(client, table_project(client, None, title="Dose / day: 1"))
    first = research.save("column", MEASUREMENTS, exclude=2)
    charts = [research.chart(first["revisionId"])["id"]]
    second = research.save("column", [["Control", "Drug"], ["7", "8"], ["9", "4"]])
    charts.append(research.chart(second["revisionId"])["id"])
    body = {"expectedRevision": second["revisionId"], "direction": "undo"}
    research.send("POST", "/history", json=body)
    for kind in TABLES:
        research.save(kind, TABLES[kind], struck=STRUCK[kind])
    there = Research(client, table_project(client, title="Elsewhere"))
    made = there.chart(there.view()["revisionId"])["id"]
    other = there.url.split("/")[4]
    body = {"projectId": other, "chartId": made}
    brought = research.send("POST", "/figure-sources/project", json=body)["id"]
    board = research.send("POST", "/figure-boards", json=shown([charts[0], brought]))["id"]
    plain = research.send("POST", "/figure-boards", json=shown(charts[:1]))["id"]
    research.send("POST", "/templates", json={"boardId": plain, "name": "Mine"})
    return research, board


def test_the_history_the_chart_tables_and_brought_charts_travel(
    here: TestClient, there: TestClient
) -> None:
    research, _ = small(here)
    identifier = research.url.split("/")[4]
    file = saved(here, identifier)
    copy, job = opened(there, file)
    assert (job["stage"], job["errorCode"]) == ("ready", None), job
    assert contents(saved(there, copy)) == contents(file)
    assert listed(there) == [copy]
    opened_there = Research(there, copy)
    before, after = research.view(), opened_there.view()
    assert after["data"] | {"revisionId": ""} == before["data"] | {"revisionId": ""}
    assert (after["canUndo"], after["canRedo"]) == (False, True)
    assert set(tables(after)) == set(TABLES)
    for kind, revision in tables(after).items():
        assert opened_there.table(revision)["cells"] == TABLES[kind]
        assert opened_there.table(revision)["struck"] == STRUCK[kind]
    # The brought chart belongs to its figure, and says where it was made.
    sources = opened_there.send("GET", "/figure-sources")["charts"]
    assert [item["origin"]["title"] for item in sources if item.get("origin")] == ["Elsewhere"]
    # Redo, then a step of its own: the opened project goes on as any other.
    body = {"expectedRevision": after["revisionId"], "direction": "redo"}
    redone = opened_there.send("POST", "/history", json=body)
    assert (redone["canUndo"], redone["canRedo"]) == (True, False)
    assert opened_there.table(redone["revisionId"])["cells"][1] == ["7", "8"]
    opened_there.save("column", MEASUREMENTS)
    opened_there.chart(opened_there.view()["revisionId"])


def test_an_empty_project_travels_with_its_name_and_description(here: TestClient) -> None:
    identifier = table_project(here, None, title="空项目 <b>")
    session = here.get(f"{API}/projects/{identifier}").json()
    body = {"description": "What for.", "expectedRevisionId": session["currentRevisionId"]}
    assert here.patch(f"{API}/projects/{identifier}/description", json=body).status_code == 200
    copy, job = opened(here, saved(here, identifier))
    assert job["stage"] == "ready"
    session = here.get(f"{API}/projects/{copy}").json()
    assert (session["title"], session["description"]) == ("空项目 <b>", "What for.")


def test_what_cannot_travel_is_said_before(here: TestClient) -> None:
    research, board = small(here)
    root = research.url.removesuffix("/research")
    body = {"boardId": board, "reviewedIncludedData": True}
    research.send("POST", "/outputs/bundle", json=body)
    assert here.get(f"{root}/file/left-out").json() == {
        "quickPlot": False,
        "panels": 0,
        "figures": 0,
        "outputs": 1,
        "templates": 1,
        "workbook": None,
    }
    # An imported file with a captured quick plot in a figure of its own.
    imported = Research(here, project(here))
    quick = here.get(f"{imported.url.removesuffix('/research')}/workspace").json()["chart"]
    panel = imported.send("POST", "/figure-sources", json=quick)["id"]
    imported.send("POST", "/figure-boards", json=shown([panel]))
    chart = imported.chart(imported.save("column", MEASUREMENTS)["revisionId"])
    kept = imported.send("POST", "/figure-boards", json=shown([chart["id"]]))
    root = imported.url.removesuffix("/research")
    assert here.get(f"{root}/file/left-out").json() == {
        "quickPlot": True,
        "panels": 1,
        "figures": 1,
        "outputs": 0,
        "templates": 0,
        "workbook": None,
    }
    copy, job = opened(here, saved(here, root.split("/")[-1]))
    assert (job["stage"], job["errorCode"]) == ("ready", None), job
    boards = Research(here, copy).send("GET", "/figure-boards")["boards"]
    assert len(boards) == 1 and boards[0]["createdAt"] == kept["createdAt"]
    board = Research(here, copy).send("GET", f"/figure-boards/{boards[0]['id']}")
    assert board["artifactState"] == "ready"


def test_numbers_that_differ_are_computed_here_and_named(here: TestClient) -> None:
    research, _ = small(here)
    file = saved(here, research.url.split("/")[4])
    entries = unzipped(file)

    def lie(result: Any) -> None:
        result["points"][0]["y"] = 1e6

    entries["results/1.json"] = changed(entries["results/1.json"], lie)
    copy, job = opened(here, zipped(entries))
    assert (job["stage"], job["errorCode"]) == ("ready", "project-file-differs")
    assert job["errorParams"] == {
        "changed": 1,
        "changedNames": "Kept",
        "missing": 0,
        "missingNames": "",
    }
    assert contents(saved(here, copy)) == contents(file)
    assert unzipped(saved(here, copy))["results/1.json"] == unzipped(file)["results/1.json"]


def test_numbers_that_an_older_version_told_otherwise_are_named(here: TestClient) -> None:
    research = Research(here, table_project(here, None, title="Dunnett"))
    cells = [["Control", "Low", "High"], *([str(n), str(n + 2), str(2 * n)] for n in range(3, 8))]
    revision = research.save("column", cells)["revisionId"]
    test = {"method": "one_way_anova", "comparisons": "dunnett", "control": "Control"}
    spec = {"kind": "bar_points", "title": "Doses", "test": test}
    research.send("POST", "/charts", json={"revisionId": revision, "spec": spec})
    entries = unzipped(saved(here, research.url.split("/")[4]))

    def of_2_6(result: Any) -> None:
        # Its Dunnett was integrated at random: near, and set aside when a bundle is compared.
        result["analysis"]["seed"] = 20261129
        result["analysis"]["result"]["comparisons"]["rows"][0]["p"] += 5e-4

    entries["results/1.json"] = changed(entries["results/1.json"], of_2_6)
    _, job = opened(here, zipped(entries))
    assert (job["errorCode"], job["errorParams"]["changedNames"]) == (
        "project-file-differs",
        "Doses",
    )


def test_a_chart_that_cannot_be_drawn_here_is_left_out_by_name(here: TestClient) -> None:
    research, _ = small(here)

    def ask_too_much(told: Any) -> None:
        told["charts"][0]["spec"]["normalise"] = {"control": "Z", "scale": "fold"}

    file = with_contents(saved(here, research.url.split("/")[4]), ask_too_much)
    copy, job = opened(here, file)
    assert (job["stage"], job["errorCode"]) == ("ready", "project-file-differs")
    # With it the figures that showed it.
    assert (job["errorParams"]["changed"], job["errorParams"]["missing"]) == (0, 3)
    assert Research(here, copy).send("GET", "/figure-boards")["boards"] == []


HOSTILE: dict[str, Callable[[Any], None]] = {
    "a later parent": lambda told: told["revisions"][0].update(parent=1),
    "its own parent": lambda told: told["revisions"][1].update(parent=1),
    "no such table": lambda told: told["revisions"][0].update(table=9),
    "more tables": lambda told: told.update(tables=1000000),
    # Counting to it would take all of the memory.
    "tables without end": lambda told: told.update(tables=2**50),
    "a number without end": lambda told: told.update(tables=10**400),
    "too many revisions": lambda told: told.update(revisions=told["revisions"] * 4000),
    "too many figures": lambda told: told.update(figures=told["figures"] * 1001),
    "a time beyond the calendar": lambda told: told["charts"][0].update(
        createdAt="0001-01-01T00:00:00+14:00"
    ),
    "no such head": lambda told: told.update(head=77),
    "a place to redo twice": lambda told: told.update(future=[1, 1]),
    "the head to redo": lambda told: told.update(future=[told["head"]]),
    "too many to redo": lambda told: told.update(future=list(range(4001))),
    "too many values": lambda told: told.update(packages={"a": [[]] * 700_000}),
    "a negative place": lambda told: told.update(future=[-1]),
    "a chart twice": lambda told: told["charts"].append(told["charts"][0]),
    "a chart of nothing": lambda told: told["charts"][0].update(revision=40),
    "an id that is a path": lambda told: told["charts"][0].update(id="../../secret"),
    "a figure of nothing": lambda told: told["charts"].clear(),
    "a drawn name": lambda told: told["figures"][0].update(drawn=["<script>", None]),
    "an unknown field": lambda told: told.update(run="calc.exe"),
    "an unknown choice": lambda told: told["charts"][0]["spec"].update(kind="pie"),
    "no time": lambda told: told["charts"][0].update(createdAt="yesterday"),
    "a time without zone": lambda told: told["charts"][0].update(createdAt="2026-12-28"),
    "a long title": lambda told: told.update(title="x" * 5000),
    "a description too long": lambda told: told.update(description="x" * 200_000),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_a_file_that_does_not_fit_together_changes_nothing(here: TestClient, name: str) -> None:
    research, _ = small(here)
    before = listed(here)
    file = with_contents(saved(here, research.url.split("/")[4]), HOSTILE[name])
    answer = sent(here, file)
    assert (answer.status_code, answer.json()["code"]) == (422, "project-file-unreadable")
    assert listed(here) == before


def test_what_is_no_project_file_is_refused(
    here: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    research, board = small(here)
    file = saved(here, research.url.split("/")[4])
    entries = unzipped(file)
    before = listed(here)
    body = {"boardId": board, "reviewedIncludedData": True}
    bundle = research.send("POST", "/outputs/bundle", json=body)["id"]
    lacking = {name: item for name, item in entries.items() if name != "tables/1.json"}
    pages = {f"tables/{n}.json": b"{}" for n in range(project_file.MOST_ENTRIES + 1)}
    bad = [
        b"",
        b"PK\x05\x06" + bytes(18),
        b"Group,Value\nA,1\n",
        file[: len(file) // 2],
        file[:200] + bytes(200) + file[400:],
        here.get(f"{research.url}/outputs/{bundle}/download").content,
        zipped(lacking),
        zipped({**entries, "more.exe": b"MZ"}),
        zipped({**entries, "../../over.json": b"{}"}),
        zipped({**entries, **pages}),
        zipped(entries, compression=zipfile.ZIP_BZIP2),
        zipped({**entries, "project.json": b"[" * 100_000}),
        zipped({**entries, "project.json": b"null"}),
    ]
    for payload in bad:
        answer = sent(here, payload)
        assert (answer.status_code, answer.json()["code"]) == (422, "project-file-unreadable")
    # A few bytes that would fill the memory.
    monkeypatch.setattr(reproduction_bundle, "MAX_CONTENT", 100_000)
    bomb = zipped({**entries, "tables/1.json": bytes(200_000)}, compression=zipfile.ZIP_DEFLATED)
    assert sent(here, bomb).json()["code"] == "project-file-unreadable"
    monkeypatch.setattr(project_file, "MAX_FILE", len(file) - 1)
    assert sent(here, file).json()["code"] == "project-file-size"
    answer = here.get(f"{research.url.removesuffix('/research')}/file")
    assert (answer.status_code, answer.json()["code"]) == (422, "project-file-size")
    assert listed(here) == before


DAMAGED: dict[str, tuple[str, Callable[[Any], None]]] = {
    "a row without cells": ("tables/2.json", lambda table: table["cells"].pop()),
    "a row twice": (
        "tables/2.json",
        lambda table: table["ids"].__setitem__(1, table["ids"][0]),
    ),
    "a name of LabViz's own": (
        "tables/2.json",
        lambda table: table["columns"].__setitem__(0, "__labviz_row_id"),
    ),
    "a line without end": (
        "tables/2.json",
        lambda table: table["source_rows" if "source_rows" in table else "sourceRows"].__setitem__(
            0, 2**70
        ),
    ),
    "a result that is none": ("results/1.json", lambda result: result.update(peakFit=3)),
}


@pytest.mark.parametrize("name", DAMAGED)
def test_a_damaged_part_leaves_no_project(here: TestClient, name: str) -> None:
    research, _ = small(here)
    before = listed(here)
    entries = unzipped(saved(here, research.url.split("/")[4]))
    part, damage = DAMAGED[name]
    entries[part] = changed(entries[part], damage)
    copy, job = opened(here, zipped(entries))
    assert (job["stage"], job["errorCode"]) == ("failed", "project-file-unreadable")
    assert listed(here) == before
    assert here.get(f"{API}/projects/{copy}/research").status_code != 200


def test_a_file_of_a_later_version_is_refused_by_that_name(here: TestClient) -> None:
    file = saved(here, table_project(here))

    def later(told: Any) -> None:
        told.update(labvizVersion="99.0.0", newField=1)

    for change in (later, lambda told: told.update(schemaVersion=2)):
        answer = sent(here, with_contents(file, change))
        assert (answer.status_code, answer.json()["code"]) == (422, "later-version")
    # What is known of a later version is read.
    known = with_contents(file, lambda told: told.update(labvizVersion="99.0.0"))
    assert opened(here, known)[1]["stage"] == "ready"
    assert contents(file)["labvizVersion"] == __version__


def test_a_file_saved_by_2_9_opens_with_its_numbers(here: TestClient) -> None:
    """The file stays as it was saved then; a later version answers for it."""
    kept = Path(__file__).resolve().parents[2] / "contracts/fixtures/v29-project.labviz"
    copy, job = opened(here, kept.read_bytes())
    assert (job["stage"], job["errorCode"]) == ("ready", None), job
    told, before = contents(saved(here, copy)), contents(kept.read_bytes())
    for key in ("labvizVersion", "packages"):
        del told[key], before[key]
    assert told == before
    assert len(hashes(here, copy)["panels"]) == 3


def test_a_linked_workbook_is_named_and_its_version_travels(here: TestClient) -> None:
    research = Research(here, table_project(here, None, title="Linked"))
    origin = {"file": "Dose.xlsx", "sheet": "Data", "headerRow": 1, "sha256": "a" * 64}
    research.save("column", MEASUREMENTS, workbook=origin)
    root = research.url.removesuffix("/research")
    assert here.get(f"{root}/file/left-out").json()["workbook"] == "Dose.xlsx"
    copy, _ = opened(here, saved(here, root.split("/")[-1]))
    there = Research(here, copy)
    assert there.table(there.view()["revisionId"])["workbook"] == origin


def test_times_and_titles_are_kept_as_labviz_writes_them(here: TestClient) -> None:
    research, _ = small(here)

    def write_oddly(told: Any) -> None:
        told.update(title="  A\x00 long\n" + "x" * 400)
        told["figures"][0].update(createdAt="2026-W01-1T02:00:00+0200")

    file = with_contents(saved(here, research.url.split("/")[4]), write_oddly)
    copy, job = opened(here, file)
    assert job["stage"] == "ready", job
    (project,) = [
        item for item in here.get(f"{API}/projects").json()["projects"] if item["id"] == copy
    ]
    assert project["title"].startswith("A long x") and len(project["title"]) == 200
    times = [item["createdAt"] for item in contents(saved(here, copy))["figures"]]
    assert times[0] == "2025-12-29T00:00:00+00:00"


def test_a_long_list_of_wrong_items_is_told_once(here: TestClient) -> None:
    """Each error takes more memory than its item: a few bytes of file would fill the memory."""
    research, _ = small(here)
    entries = unzipped(saved(here, research.url.split("/")[4]))
    told, table = json.loads(entries["project.json"]), json.loads(entries["tables/1.json"])
    wrong: list[tuple[type[BaseModel], dict[str, Any]]] = [
        *((ProjectContents, told | {name: [{}] * 900}) for name in ("charts", "revisions")),
        *((ProjectContents, told | {name: [{}] * 900}) for name in ("figures", "templates")),
        (ProjectContents, told | {"future": [-1] * 900}),
        (PreparationPlan, told["revisions"][0]["plan"] | {"exclusions": [{}] * 900}),
        *((BundleTable, table | {name: [0] * 900}) for name in ("ids", "sourceIds", "cells")),
        (BundleTable, table | {"sourceRows": [-1] * 900}),
        (BundleTable, table | {"cells": [[0] * 900]}),
    ]
    for model, content in wrong:
        with pytest.raises(ValidationError) as refused:
            model.model_validate_json(json.dumps(content))
        assert refused.value.error_count() < 20


def test_drawing_that_is_cut_off_leaves_nothing_out(
    here: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    research, _ = small(here)
    file, before = saved(here, research.url.split("/")[4]), listed(here)
    work = here.app.state.research  # type: ignore[attr-defined]
    apart = work.apart

    stopping = [draw_plan, draw_files]

    def stops(function: Any, *args: Any, **options: Any) -> Any:
        if function is stopping[0]:
            raise PreparationError("export-stopped", "The process ended.")
        return apart(function, *args, **options)

    monkeypatch.setattr(work, "apart", stops)
    for _ in range(2):
        job = ready(here, sent(here, file).json())
        assert (job["stage"], job["errorCode"]) == ("failed", "export-stopped")
        stopping.reverse()
    assert listed(here) == before


def test_a_file_that_waits_is_heard_of_and_only_some_may_wait(
    here: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    research, _ = small(here)
    work = here.app.state.research  # type: ignore[attr-defined]
    monkeypatch.setattr(research_work, "OPENING_HEARD", 0.01)
    heard = threading.Event()
    inside, most = [0], [0]

    def opens() -> None:
        with work.opening(heard.set):
            inside[0] += 1
            most[0] = max(most[0], inside[0])
            time.sleep(0.02)
            inside[0] -= 1

    with ThreadPoolExecutor(8) as pool:
        for waiting in [pool.submit(opens) for _ in range(8)]:
            waiting.result()
    assert heard.is_set() and most == [1]
    with contextlib.ExitStack() as taken:
        for _ in range(8):
            work.openings.acquire()
            taken.callback(work.openings.release)
        file = saved(here, research.url.split("/")[4])
        job = ready(here, sent(here, file).json())
        assert (job["stage"], job["errorCode"]) == ("failed", "research-busy")


def test_files_are_opened_one_after_another_beside_other_work(here: TestClient) -> None:
    research, _ = small(here)
    file = saved(here, research.url.split("/")[4])
    work = here.app.state.research  # type: ignore[attr-defined]
    answers: list[Any] = []
    # Both places are taken: an opening asks for none.
    with work.place(), work.place(), ThreadPoolExecutor(3) as pool:
        answers += pool.map(lambda _: opened(here, file), range(3))
    assert [job["stage"] for _, job in answers] == ["ready"] * 3
