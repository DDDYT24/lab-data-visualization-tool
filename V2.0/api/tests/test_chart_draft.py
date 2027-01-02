"""A chart that is not saved: equal to the saved one, newest wins, and nothing is stored."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scipy import stats
from test_figure_draft import tmp_files
from test_research_api import project, settings, unlock

import labviz_api.research_chart_draft as drafts
from labviz_api.cancellation import (
    MAX_SESSIONS,
    QUIET,
    Cancelled,
    CancelToken,
    LatestDrafts,
    WorkTurn,
    stopped_by,
)
from labviz_api.engine.layers import LAYERS
from labviz_api.engine.stats.methods import METHODS, groups
from labviz_api.engine.stats.methods.base import Inputs
from labviz_api.main import create_app
from labviz_api.research_charts import compute_chart

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25"


def read(name: str) -> list[dict[str, str]]:
    (path,) = FIXTURES.glob(f"{name}_*.csv")
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def column(name: str, group: str, value: str = "value", repeat: str | None = None) -> Any:
    """A reference file as the grid holds it: a column per group, or one per technical repeat."""
    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in read(name):
        found[row[group]][row[repeat] if repeat else ""].append(row[value])
    columns = [
        [label if at == 0 else "", *values]
        for label, blocks in found.items()
        for at, values in enumerate(blocks.values())
    ]
    height = max(map(len, columns))
    cells = [[c[i] if i < len(c) else "" for c in columns] for i in range(height)]
    options = {"replicates": "technical_repeats"} if repeat else {}
    return {"tableType": "column", "cells": cells, **options}


def rows(kind: str, name: str, at: str, value: str, group: str | None = None, **more: Any) -> Any:
    """A grouped or XY table: a row per level of `at`, the readings of a group side by side."""
    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    labels: list[str] = []
    for row in read(name):
        label = row[group] if group else "All"
        labels += [label] if label not in labels else []
        found[row[at]][label].append(row[value])
    width = {label: max(len(line[label]) for line in found.values()) for label in labels}
    header = [at, *(n for label in labels for n in [label, *[""] * (width[label] - 1)])]
    body = [
        [level, *(v for n in labels for v in line[n] + [""] * (width[n] - len(line[n])))]
        for level, line in found.items()
    ]
    return {"tableType": kind, "cells": [header, *body], **more}


def test_of(method: str, comparisons: str = "none", **more: Any) -> dict[str, Any]:
    return {"test": {"method": method, "comparisons": comparisons, **more}}


test_of.__test__ = False  # type: ignore[attr-defined]

GLUCOSE = rows("xy", "R12", "time_min", "glucose", "group", replicates="repeated_units")
#: The same animals, one of them not read once.
GAPPED = {**GLUCOSE, "cells": [[*r] for r in GLUCOSE["cells"]]}
GAPPED["cells"][2][3] = ""
DOSES = rows("xy", "R13", "concentration_uM", "viability_pct", "compound")
CURVE = {"model": "four_parameter_logistic"}

SPECTRUM = {
    "tableType": "xy",
    "cells": [
        ["shift", "All"],
        *(
            [f"{x / 2:g}", f"{10 + (x * 7 % 5) / 10 + 50 * math.exp(-((x / 2 - 12) ** 2) / 6):.2f}"]
            for x in range(61)
        ),
    ],
}
TABLES: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {
    "R01": (
        column("R01", "group"),
        [
            {},
            {"kind": "bar_points", **test_of("welch_t")},
            {"kind": "box_points", **test_of("student_t")},
            {"kind": "violin", **test_of("mann_whitney")},
            test_of("one_sample_t", groups=["Control"], mu=1),
            test_of("wilcoxon_one_sample", groups=["Control"], mu=1),
            {"normalise": {"control": "Control", "scale": "percent"}, **test_of("welch_t")},
            {"kind": "frequency"},
            {"kind": "frequency", "bins": {"width": 0.5, "height": "percent"}},
        ],
    ),
    "R06": (
        column("R06", "treatment"),
        [
            {"kind": "bar_points", **test_of("one_way_anova", "tukey")},
            test_of("one_way_anova", "dunnett"),
            test_of("welch_anova", "games_howell"),
            test_of("kruskal_wallis", "dunn"),
        ],
    ),
    "R09": (
        rows("grouped", "R09", "treatment", "value", "genotype"),
        [
            {"kind": "factor_strip", **test_of("two_way_anova", "within_group")},
            {"kind": "factor_bar", **test_of("two_way_anova")},
            {"kind": "heat_grid"},
            {"kind": "heat_grid", "heat": {"show": "spearman"}},
        ],
    ),
    "R10": (column("R10", "group", repeat="technical_repeat"), [test_of("welch_t")]),
    "R12": (
        GLUCOSE,
        [
            {"kind": "xy", **test_of("repeated_anova", "per_time")},
            {"kind": "xy", "auc": {}, **test_of("one_way_anova", "tukey")},
            {"kind": "xy", "auc": {"baseline": "first"}},
            {"kind": "offset_lines"},
            {"kind": "offset_lines", "offset": {"step": 2.5}},
        ],
    ),
    "R12 with a gap": (GAPPED, [{"kind": "xy", **test_of("mixed_model", "levels_first")}]),
    "R13": (DOSES, [{"kind": "xy", "fit": CURVE}]),
    "R13 by unit": (
        {**DOSES, "replicates": "repeated_units"},
        [{"kind": "xy", "fit": {**CURVE, "compareEc50": True}}],
    ),
    "R14": (
        rows("xy", "R14", "substrate_uM", "rate"),
        [{"kind": "xy", "fit": {"model": "michaelis_menten"}}],
    ),
    "R15": (
        rows("xy", "R15", "time_h", "abundance"),
        [{"kind": "xy", "fit": {"model": "one_phase_decay"}}],
    ),
    "a spectrum": (
        SPECTRUM,
        [{"kind": "peaks"}, {"kind": "peaks", "peakFit": {"shape": "gaussian", "positions": [12]}}],
    ),
    "R18": (
        rows("xy", "R18", "predictor", "response"),
        [
            {"kind": "xy", **test_of("spearman")},
            {"kind": "xy", "summary": "none", "showPoints": False, **test_of("pearson")},
        ],
    ),
}
PAIRED = {
    "R03": ("slice", ["Before", "After"], "paired_t"),
    "R04": ("mouse", ["Cue absent", "Cue present"], "wilcoxon_paired"),
}


class Workbench:
    """One project, used as the browser uses it."""

    def __init__(self, client: TestClient, config: Any) -> None:
        self.client, self.config = client, config
        self.url = f"/api/v1/projects/{project(client)}/research"
        self.sequence = 0

    def ask(self, session: str = "one", sequence: int | None = None, **body: Any) -> Any:
        part = body.pop("part", "results")
        if sequence is None:
            self.sequence += 1
            sequence = self.sequence
        query = {"session": session, "sequence": sequence, "part": part}
        if body.pop("idle", False):
            query["idle"] = "true"
        return self.client.post(f"{self.url}/chart-drafts", params=query, json={"spec": {}, **body})

    def draft(self, **body: Any) -> dict[str, Any]:
        response = self.ask(**body)
        assert response.status_code == 200, response.text
        view = dict(response.json())
        assert view.pop("superseded") is False
        del view["sequence"]
        return view

    def send(self, method: str, path: str, **request: Any) -> Any:
        response = self.client.request(method, self.url + path, **request)
        assert response.status_code in (200, 202), response.text
        return response.json()

    def save(self, table: dict[str, Any]) -> str:
        """What `runPreview` and applying do with a table: plan, steps, unit and batch."""
        table = dict(table)
        steps = table.pop("steps", [])
        unit = table.pop("analysisUnit", "experimental_unit")
        batch = table.pop("batchLabel", None)
        source = self.send("POST", "/table", json=table)["table"]
        plan = source["plan"]
        plan |= {"steps": [*plan["steps"], *steps], "analysisUnit": unit}
        return self.apply(source["name"], source["text"].encode(), plan, batch)

    def apply(self, name: str, text: bytes, plan: dict[str, Any], batch: str | None = None) -> str:
        head = self.send("GET", "")["revisionId"]
        form = {"plan": json.dumps(plan), "expectedRevision": head, "batchLabel": batch}
        preview = self.send(
            "POST",
            "/preview",
            data={key: value for key, value in form.items() if value is not None},
            files={"files": (name, text)},
        )
        body = {"token": preview["token"], "expectedRevision": head}
        return str(self.send("POST", "/apply", json=body)["revisionId"])

    def stored(self) -> tuple[str, list[str]]:
        """Every row of the database, as a digest, and every file of the object store."""
        with sqlite3.connect(self.config.database_path) as connection:
            dump = "\n".join(connection.iterdump())
        files = sorted(str(path) for path in tmp_files(self.config))
        return hashlib.sha256(dump.encode()).hexdigest(), files

    def chart(self, revision: str, spec: dict[str, Any]) -> Any:
        """A saved chart: its view, its plan and its whole result."""
        view = self.send("POST", "/charts", json={"revisionId": revision, "spec": spec})
        plan = self.send("GET", f"/charts/{view['id']}/plan")
        return view, plan, self.send("GET", f"/charts/{view['id']}/artifact/json")["result"]


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workbench]:
    config = settings(tmp_path_factory.mktemp("drafts"))
    with TestClient(create_app(config)) as client:
        unlock(client)
        yield Workbench(client, config)


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Workbench]:
    config = settings(tmp_path)
    with TestClient(create_app(config)) as client:
        unlock(client)
        yield Workbench(client, config)


def equals_saved(draft: dict[str, Any], saved: Any) -> None:
    view, plan, result = saved
    assert draft["plan"] == plan and draft["pending"] is False
    chart = dict(draft["chart"])
    for name in ("fits", "auc"):
        assert chart.pop(name, None) == result.get(name)
    # The hash binds the whole result, every point included.
    assert chart["resultSha256"] == result["resultSha256"]
    assert chart == {name: view[name] for name in chart}


def test_the_cases_have_every_layer_and_every_test_of_a_chart() -> None:
    specs = [spec for _, items in TABLES.values() for spec in items]
    kinds = {spec.get("kind", "grouped_strip") for spec in specs} | {"paired"}
    methods = {spec["test"]["method"] for spec in specs if "test" in spec}
    methods |= {method for _, _, method in PAIRED.values()}
    assert kinds == set(LAYERS)
    # Counts and survival tables have an endpoint that draws them unsaved already.
    beside = {"contingency", "survival"}
    assert methods == {key for key, method in METHODS.items() if method.family not in beside}


def test_quantities_of_different_units_on_one_axis_are_named(shared: Workbench) -> None:
    """Trial of 2.9, T3: temperature, nitrate and oxygen of three rivers shared one axis."""
    cells = [
        ["Parameter", "River A", "River B", "River C"],
        ["Temperature (C)", "21", "21", "22"],
        ["Nitrate (mg/L)", "1.2", "2.3", "3.1"],
        ["Turbidity", "4.1", "4.6", "4.9"],
    ]
    # The first row is asked about, as a row of labels could look like it: these are data.
    table = {
        "tableType": "grouped",
        "cells": cells,
        "replicates": "experimental_units",
        "dataRows": [cells[1]],
    }
    names = sorted(row[0] for row in cells[1:])

    def said(kind: str, **spec: Any) -> list[str]:
        drawn = shared.draft(table=table, spec={"kind": kind, **spec})
        saved, *_ = shared.chart(revision, {"kind": kind, **spec})
        report = shared.send("GET", f"/charts/{saved['id']}/preflight")
        found = [item for item in report["findings"] if item["code"] == "units-mixed"]
        unlike = drawn.get("unlike", [])
        assert [item["measured"]["names"] for item in found] == ([unlike] if unlike else [])
        return sorted(unlike)

    revision = shared.save(table)
    for kind in ("factor_strip", "heat_grid"):
        assert said(kind) == names, kind
    # A correlation has no unit, whatever it is of.
    assert said("heat_grid", heat={"show": "pearson"}) == []
    bare = [[name.split(" (")[0] for name in row] for row in cells]
    table |= {"cells": bare, "dataRows": [bare[1]]}
    revision = shared.save(table)
    assert said("factor_strip") == []


@pytest.mark.parametrize("name", TABLES)
def test_a_draft_equals_the_chart_saved_afterwards(shared: Workbench, name: str) -> None:
    table, specs = TABLES[name]
    table = {**table, "unit": "mV", "batchLabel": "Plate 1"}
    before = shared.stored()
    early = [shared.draft(table=table, spec=spec, part="plan") for spec in specs]
    first = [shared.draft(table=table, spec=spec) for spec in specs]
    assert shared.stored() == before
    # They were made of one reading of the table, which no chart may change.
    turns = shared.client.app.state.research.chart_drafts  # type: ignore[attr-defined]
    of, held = turns._latest
    turns._latest = None
    shared.draft(table=table, spec=specs[0])
    assert turns._latest == (of, held) and turns._latest[1] is not held

    revision = shared.save(table)
    before = shared.stored()
    second = [shared.draft(revisionId=revision, spec=spec) for spec in specs]
    assert shared.stored() == before
    for spec, typed, applied, quick in zip(specs, first, second, early, strict=True):
        saved = shared.chart(revision, spec)
        equals_saved(typed, saved)
        assert applied == typed
        # Every point names the cell its value is typed in.
        for point in saved[2]["points"]:
            source, row, at = typed["cells"][point["observation"]["id"]]
            assert source == 0 and table["cells"][row][at] == point["observation"]["reportedText"]
        assert len(typed["cells"]) == len(saved[2]["points"])
        drawn_by_its_test = spec.get("test", {}).get("method") == "pearson"
        compares = "test" in spec or spec.get("fit", {}).get("compareEc50", False)
        assert quick["pending"] is (compares and not drawn_by_its_test)
        if not quick["pending"]:
            assert quick == typed
            continue
        # The figure is there before the comparison: only what states the comparison is not, and
        # the brackets that come with it find their room.
        assert quick["chart"]["analysis"] is None and typed["chart"]["analysis"]
        (awaiting,), (marked,) = quick["plan"]["panels"], typed["plan"]["panels"]
        assert not [note for note in awaiting.get("notes", []) if note["kind"] == "bracket"]
        marked = {**marked, "notes": [n for n in marked.get("notes", []) if n["kind"] != "bracket"]}
        assert {**awaiting, "notes": awaiting.get("notes", [])} == marked
        assert quick["plan"]["planHash"] != typed["plan"]["planHash"]


@pytest.mark.parametrize("name", PAIRED)
def test_a_draft_of_a_revision_of_files_equals_the_saved_chart(
    shared: Workbench, name: str
) -> None:
    unit, times, method = PAIRED[name]
    (path,) = FIXTURES.glob(f"{name}_*.csv")
    mapping = {"value": "value", "sample": unit, "pair": unit, "time": "condition"}
    revision = shared.apply(
        path.name, path.read_bytes(), {"mapping": {**mapping, "experimentalUnit": unit}}
    )
    spec = {"kind": "paired", "pairTimes": times, **test_of(method)}
    before = shared.stored()
    assert shared.draft(revisionId=revision, spec=spec, part="plan")["pending"] is True
    draft = shared.draft(revisionId=revision, spec=spec)
    assert shared.stored() == before
    saved = shared.chart(revision, spec)
    equals_saved(draft, saved)
    lines = path.read_text(encoding="utf-8").splitlines()
    for point in saved[2]["points"]:
        source, row, at = draft["cells"][point["observation"]["id"]]
        assert (source, draft["columns"][at]) == (0, "value")
        assert float(lines[row].split(",")[-1]) == point["observation"]["value"]


CELLS = [
    ["Control", "", "Drug", "Late"],
    ["1", "2", "3", "7"],
    ["4", "5", "60", "8"],
    ["7", "8", "9", "9"],
    ["10", "11", "12", "11"],
]
SPILLED = {"row": 2, "column": 2, "reason": "spilled"}
TABLE = {"tableType": "column", "cells": CELLS}
ANOVA = test_of("welch_anova", "games_howell")


def edited(row: int, at: int, value: str) -> dict[str, Any]:
    cells = [[*line] for line in CELLS]
    cells[row][at] = value
    return {**TABLE, "cells": cells}


def test_a_change_of_the_look_keeps_the_comparison_and_any_other_waits_for_it(
    bench: Workbench,
) -> None:
    spec: dict[str, Any] = {"kind": "bar_points", **ANOVA}

    def quick(table: dict[str, Any] = TABLE, **change: Any) -> Any:
        return bench.draft(table=table, spec={**spec, **change}, part="plan")

    assert quick()["pending"] is True
    bench.draft(table=TABLE, spec=spec)
    looks: dict[str, Any] = {
        "title": "Named",
        "locale": "zh",
        "marks": {"show": "control", "label": "stars"},
        "countLabels": "none",
        "categoryStyles": [{"group": "Drug", "color": "#c00000", "marker": "s"}],
    }
    styled = quick(**looks)
    assert styled["pending"] is False and styled["chart"]["analysis"]
    # Every setting a test reads, and every value, asks for another one.
    assert quick(**test_of("one_way_anova", "tukey"))["pending"] is True
    assert quick(summaryUnit="observation")["pending"] is True
    assert quick(edited(2, 2, "61"))["pending"] is True
    bench.draft(table=edited(2, 2, "61"), spec=spec)
    assert quick(**looks)["pending"] is True
    # What was kept is what is computed again.
    assert bench.draft(table=TABLE, spec={**spec, **looks}) == styled


def test_a_draft_takes_the_steps_the_unit_and_the_batch_of_the_save(bench: Workbench) -> None:
    table = {
        **TABLE,
        "steps": [{"kind": "filter", "field": "group", "values": ["Late"], "keep": False}],
        "analysisUnit": "sample",
        "batchLabel": " Plate 2 ",
        "excluded": [SPILLED],
    }
    draft = bench.draft(table=table, spec=test_of("welch_t"))
    equals_saved(draft, bench.chart(bench.save(table), test_of("welch_t")))
    assert [group["label"] for group in draft["chart"]["groups"]] == ["Control", "Drug"]
    other = bench.draft(table={**table, "batchLabel": "Plate 3"}, spec=test_of("welch_t"))
    assert other["chart"]["resultSha256"] != draft["chart"]["resultSha256"]


def points(draft: dict[str, Any]) -> dict[tuple[int, int], tuple[float, float]]:
    """Every drawn point by its cell."""
    return {
        (draft["cells"][item][1], draft["cells"][item][2]): (x, y)
        for mark in draft["plan"]["panels"][0]["marks"]
        if mark["kind"] == "points"
        for item, x, y in zip(mark["sourceRefs"], mark["x"], mark["y"], strict=True)
    }


def test_one_edited_value_moves_one_point(bench: Workbench) -> None:
    before, after = (points(bench.draft(table=table)) for table in (TABLE, edited(3, 1, "8.5")))
    assert before.keys() == after.keys() and len(before) == 16
    assert {at for at in before if before[at] != after[at]} == {(3, 1)}
    assert after[3, 1] == (before[3, 1][0], 8.5)


def test_an_excluded_value_stays_excluded(bench: Workbench) -> None:
    for table, row in (
        (TABLE, 2),
        (edited(1, 0, "1.5"), 2),
        ({**TABLE, "cells": [CELLS[0], ["0", "0", "0", "0"], *CELLS[1:]]}, 3),
    ):
        draft = bench.draft(table={**table, "excluded": [{**SPILLED, "row": row}]})
        assert draft["chart"]["excluded"] == 1 and "exclusionNotice" not in draft
        # The number in the line under the figure opens to the cell and the reason.
        (left_out,) = draft["excludedCells"]
        assert left_out == {
            "cell": [0, row, 2],
            "text": table["cells"][row][2],
            "reason": "spilled",
        }
        assert (row, 2) not in points(draft)
        assert len(points(draft)) == 4 * (len(table["cells"]) - 1) - 1
    struck = bench.draft(table={**TABLE, "struck": [[2, 2]]})
    assert struck["chart"]["excluded"] == 1 and (2, 2) not in points(struck)
    lost = bench.draft(table={**TABLE, "excluded": [SPILLED, {**SPILLED, "row": 9}]})
    assert lost["exclusionNotice"] == {"code": "exclusions-unplaced", "cells": [[9, 2]]}


def picture(bench: Workbench, sequence: int = 1, **body: Any) -> Any:
    query: dict[str, str | int] = {"session": "copy", "sequence": sequence}
    path = f"{bench.url}/chart-drafts/png"
    return bench.client.post(path, params=query, json={"spec": {}, **body})


@pytest.mark.parametrize("name", ["R06", "R13", "R12"])
def test_a_copied_figure_is_the_one_that_would_be_saved(bench: Workbench, name: str) -> None:
    table, specs = TABLES[name]
    before = bench.stored()
    copied = picture(bench, table=table, spec=specs[0])
    assert bench.stored() == before
    assert (copied.status_code, copied.headers["content-type"]) == (200, "image/png")
    assert "no-store" in copied.headers["cache-control"]

    revision = bench.save(table)
    view, _, _ = bench.chart(revision, specs[0])
    saved = bench.client.get(f"{bench.url}/charts/{view['id']}/artifact/png")
    assert copied.content == saved.content
    assert copied.headers["x-labviz-result-sha256"] == view["resultSha256"]
    # At slide size: 8 inches at 300 dpi, on white.
    with Image.open(BytesIO(copied.content)) as image:
        assert image.size[0] == 2400 and round(image.info["dpi"][0]) == 300
        assert image.convert("RGBA").getpixel((0, 0)) == (255, 255, 255, 255)
    assert picture(bench, 2, revisionId=revision, spec=specs[0]).content == saved.content


def test_a_picture_that_cannot_be_drawn_is_refused_and_an_older_one_ends(bench: Workbench) -> None:
    refused = picture(bench, table=TABLE, spec=test_of("student_t"))
    assert refused.status_code >= 400 and refused.json()["code"]
    assert picture(bench, 5, table=TABLE).status_code == 200
    overtaken = picture(bench, 4, table=TABLE)
    assert (overtaken.status_code, overtaken.content) == (204, b"")
    assert bench.client.post(
        f"{bench.url}/chart-drafts/cancel", params={"session": "copy", "sequence": 9}
    ).json() == {"status": "cancelled"}
    assert picture(bench, 9, table=TABLE).status_code == 204
    # The editor's own drafts are another session.
    assert bench.draft(table=TABLE)["chart"]["observations"] == 16


def test_the_counts_of_a_chart_say_what_its_values_stand_for(shared: Workbench) -> None:
    def counts(name: str, **spec: Any) -> Any:
        table, _ = TABLES[name]
        return shared.draft(table=table, spec=spec)["chart"]["counts"]

    values = Counter(row["treatment"] for row in read("R06"))
    assert counts("R06") == [{"n": [n, n], "readings": [n, n]} for n in values.values()]
    # Repeats of a unit are no n, and readings that share a unit have none.
    repeated = counts("R10")
    assert all(group["n"][0] < group["readings"][0] for group in repeated)
    assert [group["n"] for group in counts("R10", summaryUnit="observation")] == [None, None]
    # The cells of a factor chart stand together under their group.
    assert all(
        group["n"] and group["n"][0] <= group["n"][1] for group in counts("R09", kind="factor_bar")
    )


def test_the_foot_of_the_table_counts_the_values_of_its_columns(bench: Workbench) -> None:
    table = {**TABLE, "excluded": [SPILLED]}
    draft = bench.draft(table=table)
    # A second column of a group has a blank header, and still is a column of its own.
    assert len(draft["columns"]) == len(CELLS[0])
    kept = {
        name: [float(line[at]) for row, line in enumerate(CELLS) if row and (row, at) != (2, 2)]
        for at, name in enumerate(draft["columns"])
    }
    assert draft["chart"]["columnNumbers"] == [
        {"column": name, "n": len(values), "mean": pytest.approx(sum(values) / len(values))}
        for name, values in kept.items()
    ]
    # A saved chart says the same.
    saved, _, _ = bench.chart(bench.save(table), {})
    assert saved["columnNumbers"] == draft["chart"]["columnNumbers"]
    # Fold changes are not the values of the columns.
    control = {"normalise": {"control": CELLS[0][0], "scale": "fold"}}
    assert bench.draft(table=table, spec=control)["chart"]["columnNumbers"] is None


def test_a_revision_without_its_cached_snapshot_is_read_and_not_cached(bench: Workbench) -> None:
    revision = bench.save(TABLE)
    whole = bench.draft(revisionId=revision)
    with sqlite3.connect(bench.config.database_path) as connection:
        connection.execute("DELETE FROM research_prepared")
    # The latest data are held in memory; those of another table take their place.
    bench.draft(table=TABLE)
    before = bench.stored()
    assert bench.draft(revisionId=revision) == whole
    assert bench.stored() == before


def test_the_latest_data_are_read_once_and_never_taken_for_others(
    bench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[Any] = []
    whole = drafts.read_draft_table

    def counted(*of: Any) -> Any:
        read.append(of)
        return whole(*of)

    monkeypatch.setattr(drafts, "read_draft_table", counted)
    first = bench.draft(table=TABLE)
    titled = bench.draft(table=TABLE, spec={"title": "Dose"})
    assert len(read) == 1 and titled["cells"] == first["cells"]
    cells = [list(row) for row in TABLE["cells"]]
    cells[1][0] = "77"
    other = bench.draft(table={**TABLE, "cells": cells})
    assert len(read) == 2 and other["plan"]["panels"] != first["plan"]["panels"]
    assert bench.draft(table=TABLE) == first and len(read) == 3
    # A revision held in memory is still refused once another is current.
    revision = bench.save(TABLE)
    bench.draft(revisionId=revision)
    bench.save({**TABLE, "cells": cells})
    late = bench.ask(revisionId=revision)
    assert late.status_code == 409, late.text


def test_refusals_are_those_of_the_save(bench: Workbench) -> None:
    def refused(**body: Any) -> dict[str, Any]:
        view = bench.draft(**body)
        assert view.keys() == {"refusal", "data"}
        return view

    typo = refused(table=edited(2, 2, "6o"))
    assert typo["refusal"]["code"] == "table-invalid-number"
    assert typo["refusal"]["params"] == {"row": 3, "column": "Drug"}
    assert typo["data"] is None
    blank = {**TABLE, "cells": [["", "A"], ["1", "2"]]}
    read_only = bench.send("POST", "/table", json=blank)["refusal"]
    assert refused(table=blank)["refusal"] == read_only
    wide = {**TABLE, "cells": [["x"] * 129, ["1"] * 129]}
    assert refused(table=wide)["refusal"]["code"] == "column-limit"

    # The drawing does not wait for a test that cannot be made.
    spec = test_of("welch_t", groups=["Control", "Nobody"])
    revision = bench.save(TABLE)
    assert bench.draft(table=TABLE, spec=spec, part="plan")["pending"] is True
    unknown = refused(table=TABLE, spec=spec)
    saved = bench.client.post(bench.url + "/charts", json={"revisionId": revision, "spec": spec})
    assert unknown["refusal"]["code"] == "stats-unknown-group"
    assert saved.status_code == 422 and unknown["refusal"] == saved.json()
    # What there is to choose from is told all the same, or the choice could not be put right.
    data = bench.send("GET", "")["data"]
    listed = {"mapping": data["plan"]["mapping"], "groups": data["groups"], "levels": []}
    assert unknown["data"] == bench.draft(table=TABLE)["data"] == listed
    bench.save(edited(1, 1, "2.5"))
    outdated = bench.ask(revisionId=revision)
    assert outdated.status_code == 409 and outdated.json()["code"] == "research-conflict"
    assert not bench.client.app.state.research.chart_drafts.active  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"table": TABLE, "revisionId": "r"},
        {"chartId": "c", "revisionId": "r"},
        {"table": {**TABLE, "tableType": "contingency"}},
        {"table": {**TABLE, "exclusions": [{"observationId": "x", "reason": "y"}]}},
        {"table": {**TABLE, "steps": [{"kind": "table_to_long"}]}},
        {"table": TABLE, "session": "a b"},
        {"table": TABLE, "sequence": -1},
    ],
)
def test_a_request_that_names_no_chart_is_not_read(bench: Workbench, body: Any) -> None:
    assert bench.ask(**body).status_code == 422


class Held:
    """The first computation waits until it is let go; the others run at once."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered, self.release = threading.Event(), threading.Event()
        self.finished: list[str] = []

        def compute(prepared: Any, spec: Any, **options: Any) -> Any:
            if not self.entered.is_set():
                self.entered.set()
                assert self.release.wait(30)
            result = compute_chart(prepared, spec, **options)
            self.finished.append(spec.title)
            return result

        monkeypatch.setattr(drafts, "compute_chart", compute)


def in_background(bench: Workbench, answers: dict[int, Any], sequence: int, **body: Any) -> Any:
    def run() -> None:
        spec = {**ANOVA, "title": str(sequence)}
        answers[sequence] = bench.ask(sequence=sequence, table=TABLE, spec=spec, **body)

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_a_newer_draft_ends_the_one_before_it(
    bench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, answers = Held(monkeypatch), {}  # type: ignore[var-annotated]
    turns = bench.client.app.state.research.chart_drafts  # type: ignore[attr-defined]
    first = in_background(bench, answers, 1)
    assert held.entered.wait(30)
    third = in_background(bench, answers, 3)
    while [value[0] for value in turns.active.values()] != [3]:
        assert third.is_alive()
    # One overtaken on its way does not end the newer one.
    assert bench.ask(sequence=2, table=TABLE).json() == {"sequence": 2, "superseded": True}
    held.release.set()
    first.join(60)
    third.join(60)
    assert answers[1].json() == {"sequence": 1, "superseded": True}
    assert answers[3].json()["superseded"] is False and held.finished == ["3"]
    # Nor is an older one answered after the newer one, but the newest can ask for its results.
    assert bench.ask(sequence=2, table=TABLE).json()["superseded"] is True
    assert bench.ask(sequence=3, table=TABLE).json()["superseded"] is False
    assert not turns.active and not turns.execution.locked()


def test_a_cancelled_draft_stops_and_is_not_answered(
    bench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, answers = Held(monkeypatch), {}  # type: ignore[var-annotated]
    turns = bench.client.app.state.research.chart_drafts  # type: ignore[attr-defined]
    running = in_background(bench, answers, 4)
    assert held.entered.wait(30)

    def cancel(sequence: int) -> str:
        query = {"session": "one", "sequence": sequence}
        return str(bench.send("POST", "/chart-drafts/cancel", params=query)["status"])

    assert cancel(3) == "cancelled" and not running.join(0.2) and running.is_alive()
    assert cancel(4) == "cancelling"
    held.release.set()
    running.join(60)
    assert answers[4].json() == {"sequence": 4, "superseded": True} and held.finished == []
    assert not turns.active and not turns.execution.locked()
    # The same one arriving late is over too; the editor's next is not, nor another editor's.
    assert bench.ask(sequence=4, table=TABLE).json()["superseded"] is True
    assert bench.ask(sequence=5, table=TABLE).json()["superseded"] is False
    assert bench.ask(session="two", sequence=1, table=TABLE).json()["superseded"] is False


def test_an_idle_draft_gives_way_to_all_other_work(
    bench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = bench.client.app.state.research.chart_drafts  # type: ignore[attr-defined]
    busy = {"sequence": 1, "superseded": True}
    # While other work has the turn it is not begun, and it does not wait.
    with turns.execution:
        assert bench.ask(session="idle", sequence=1, table=TABLE, idle=True).json() == busy
    # Nor right after it, when more of the same may come.
    assert bench.ask(session="idle", sequence=1, table=TABLE, idle=True).json() == busy
    time.sleep(2 * QUIET)
    # The same one can be asked for again, and is the drawing any draft gives.
    again = bench.ask(session="idle", sequence=1, table=TABLE, idle=True).json()
    assert again["superseded"] is False
    assert again["plan"] == bench.draft(table=TABLE)["plan"]

    # Work of any kind that comes ends one that runs, at its next step.
    time.sleep(2 * QUIET)
    held, answers = Held(monkeypatch), {}  # type: ignore[var-annotated]
    running = in_background(bench, answers, 2, session="idle", idle=True)
    assert held.entered.wait(30)
    worked = threading.Event()

    def work() -> None:
        with turns.execution:
            worked.set()

    other = threading.Thread(target=work)
    other.start()
    ((_, token),) = turns.active.values()
    while not token._cancelled:
        assert other.is_alive()
    held.release.set()
    running.join(60)
    other.join(60)
    assert worked.is_set() and held.finished == []
    assert answers[2].json() == {"sequence": 2, "superseded": True}
    assert not turns.active and not turns.execution.locked()


class Between:
    """A lock before which something happens once work has asked for it, as threads may switch."""

    def __init__(self, lock: Any, happens: Callable[[], None]) -> None:
        self.lock, self.happens = lock, happens

    def acquire(self, blocking: bool = True, timeout: float = -1) -> Any:
        if blocking:
            self.happens()
        return self.lock.acquire(blocking, timeout)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.lock, name)


def test_idle_work_does_not_slip_in_before_work_that_has_asked_for_the_turn() -> None:
    turn, late = WorkTurn(), CancelToken()
    began: list[bool] = []
    turn._lock = Between(turn._lock, lambda: began.append(turn.acquire_idle(late)))  # type: ignore[assignment]
    # It has looked for idle work to end and found none; one that asks now has to stay out.
    assert turn.acquire(timeout=1), "waited for idle work that nobody told to end"
    assert began == [False]
    turn.release()
    # Nor may a second one follow the first, which is told to end and does.
    turn, first, second = WorkTurn(), CancelToken(), CancelToken()
    assert turn.acquire_idle(first)

    def ends() -> None:
        with pytest.raises(Cancelled):
            first.check()
        turn.release()
        began.append(turn.acquire_idle(second))

    turn._lock = Between(turn._lock, ends)  # type: ignore[assignment]
    assert turn.acquire(timeout=1)
    assert began == [False, False]
    turn.release()
    # Once nothing else works or waits it can begin again.
    time.sleep(2 * QUIET)
    assert turn.acquire_idle(second)
    turn.release()


def test_a_saved_chart_can_be_looked_at_in_another_way_with_its_own_data(bench: Workbench) -> None:
    saved, plan, _ = bench.chart(bench.save(TABLE), ANOVA)
    other = {**ANOVA, "kind": "bar_points"}
    then = bench.draft(table=TABLE, spec=other)
    bench.save(edited(1, 1, "2.5"))
    assert bench.draft(chartId=saved["id"], spec=ANOVA)["plan"] == plan
    before = bench.stored()
    now = bench.draft(chartId=saved["id"], spec=other)
    assert now["plan"] == then["plan"] and now["data"] == then["data"]
    # The comparison kept from the one is not taken for that of the other.
    current = bench.draft(revisionId=bench.send("GET", "")["revisionId"], spec=other)
    assert current["chart"]["analysis"]["result"] != now["chart"]["analysis"]["result"]
    assert bench.draft(chartId=saved["id"], spec=other)["chart"] == now["chart"]
    assert bench.stored() == before
    assert bench.draft(chartId="unknown")["refusal"]["code"] == "chart-not-found"


@pytest.mark.parametrize("kind", [k for k, layer in LAYERS.items() if "factorB" in layer.roles])
def test_a_table_without_a_second_factor_is_refused_a_chart_of_one(
    bench: Workbench, kind: str
) -> None:
    assert (
        bench.draft(table=TABLE, spec={"kind": kind})["refusal"]["code"] == "chart-missing-factor"
    )


def test_an_idle_draft_leaves_the_editor_its_comparison(bench: Workbench) -> None:
    turns = bench.client.app.state.research.chart_drafts  # type: ignore[attr-defined]
    bench.draft(table=TABLE, spec=ANOVA)
    kept = turns._compared
    assert kept is not None
    time.sleep(2 * QUIET)
    view = bench.ask(session="idle", table=TABLE, spec={**ANOVA, "kind": "bar_points"}, idle=True)
    assert view.json()["chart"]["analysis"] is not None
    assert turns._compared is kept


def test_a_draft_does_not_need_a_place_in_the_job_queue(bench: Workbench) -> None:
    slots = bench.client.app.state.research.figures.jobs.slots  # type: ignore[attr-defined]
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
    try:
        assert bench.ask(table=TABLE).status_code == 200
    finally:
        slots.release()
        slots.release()


def test_an_overtaken_draft_is_not_told_why_it_was_refused() -> None:
    turns = LatestDrafts(threading.Lock())
    with pytest.raises(Cancelled), turns.turn("p", "one", 1):
        assert turns.cancel("p", "one", 1) == "cancelling"
        raise ValueError("refused")
    assert not turns.active and not turns.execution.locked()
    for number in range(2 * MAX_SESSIONS):
        with turns.turn("p", str(number), 0):
            pass
    assert len(turns._first) == MAX_SESSIONS


@pytest.mark.parametrize("comparisons", ["tukey", "games_howell"])
def test_a_comparison_of_many_groups_stops_between_two_pairs(
    comparisons: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    token, tails = CancelToken(), []
    whole = stats.studentized_range.sf

    def tail(*args: Any) -> Any:
        tails.append(args)
        if len(tails) == 2:
            token.cancel()
        return whole(*args)

    monkeypatch.setattr(stats.studentized_range, "sf", tail)
    samples = tuple([float(i + j % 3) for j in range(5)] for i in range(8))
    method = "one_way_anova" if comparisons == "tukey" else "welch_anova"
    inputs = Inputs([], samples=samples, labels=tuple("ABCDEFGH"), comparisons=comparisons)  # type: ignore[arg-type]
    with pytest.raises(Cancelled), stopped_by(token):
        METHODS[method].compute(inputs)
    assert len(tails) == 2


@pytest.mark.parametrize("equal", [True, False])
@pytest.mark.parametrize("sizes", [(8, 8, 8), (5, 9, 12, 3)])
def test_the_pairs_are_those_of_scipy_to_the_last_digit(equal: bool, sizes: Any) -> None:
    samples = tuple(
        [1.7 * i + ((7 * j + 3 * i) % 11) / (3 + i) for j in range(size)]
        for i, size in enumerate(sizes)
    )
    labels = tuple("ABCD"[: len(sizes)])
    whole = stats.tukey_hsd(*samples, equal_var=equal)
    interval = whole.confidence_interval(0.95)
    for row in groups._tukey(Inputs([], samples=samples, labels=labels), equal):
        i, j = (labels.index(str(label)) for label in row["groups"])
        assert (row["estimate"], row["p"]) == (whole.statistic[i, j], whole.pvalue[i, j])
        if equal:
            assert (row["lower"], row["upper"]) == (interval.low[i, j], interval.high[i, j])


def readings(kind: str, groups: int) -> dict[str, Any]:
    """Four units a group, each read at three levels, or once in a table of columns."""
    names = "ABCD"[:groups]
    value = [[f"{g + unit * 1.3 + (g * unit) % 3:.1f}" for unit in range(4)] for g in range(groups)]
    if kind == "column":
        cells = [list(names), *map(list, zip(*value, strict=True))]
        return {"tableType": "column", "cells": cells}
    header = ["at", *(cell for name in names for cell in [name, "", "", ""])]
    body = [
        [str(at + 1), *(f"{float(v) + at * (1 + i % 3):.1f}" for i, v in enumerate(sum(value, [])))]
        for at in range(3)
    ]
    return {"tableType": kind, "cells": [header, *body], "replicates": "repeated_units"}


#: Units read at every level are not independent readings of one group: refused in words of its own.
POOLED = {"factor_strip": "chart-ambiguous-repeat", "xy": "stats-xy-pooling"}
#: How many groups the tests take that do not compare all.
NEEDED = {"one_sample": 1, "association": 1, "paired_readings": 1, "two_groups": 2}


def answers_without_groups(
    bench: Workbench, method: str, groups: int, spec: dict[str, Any], **data: Any
) -> None:
    family, auc = METHODS[method].family, "auc" in spec
    for follow_up in METHODS[method].follow_ups:
        control = {"control": "A"} if follow_up == "dunnett" else {}
        body = {**data, "spec": {**spec, **test_of(method, follow_up, **control)}}
        # The figure is there whatever is still to be chosen, but for the line this test draws.
        early = bench.draft(**body, part="plan")
        assert "plan" in early or method == "pearson", (method, follow_up, early)
        view = bench.draft(**body)
        code = view.get("refusal", {}).get("code")
        needed = NEEDED.get(family)
        if needed is None:
            expected = "stats-needs-groups" if groups == 1 and family != "repeated" else None
        elif groups == needed:
            expected = None
        else:
            expected = "stats-needs-groups" if groups < needed else "stats-choose-groups"
        if expected is None and family in {"one_sample", "two_groups", "groups"} and not auc:
            expected = POOLED.get(spec["kind"])
        elif expected is None and family == "association":
            expected = "chart-ambiguous-repeat"
        elif groups == 1 and follow_up == "per_time":
            expected = "stats-follow-up"
        assert code == expected, (method, follow_up, groups, view.get("refusal"))
        if expected:
            assert view["data"]["groups"] == list("ABCD"[:groups])
        elif needed:
            compared = [group["group"] for group in view["chart"]["analysis"]["groups"]]
            assert compared == list("AB"[:needed])


@pytest.mark.parametrize("groups", [1, 2, 3, 4])
@pytest.mark.parametrize(
    ("table", "kind"), [("column", "grouped_strip"), ("grouped", "factor_strip"), ("xy", "xy")]
)
def test_a_test_without_named_groups_takes_them_or_asks(
    shared: Workbench, table: str, kind: str, groups: int
) -> None:
    unfit = {"contingency", "survival", "paired_readings"}
    unfit |= {"association", "repeated"} if table == "column" else set()
    unfit |= {"two_factor"} if table != "grouped" else {"association"}
    for method in METHODS:
        if METHODS[method].family not in unfit:
            data = {"table": readings(table, groups)}
            answers_without_groups(shared, method, groups, {"kind": kind}, **data)
        if table == "xy" and METHODS[method].family in {"two_groups", "groups"}:
            areas = {"kind": kind, "auc": {}}
            answers_without_groups(shared, method, groups, areas, **data)


def test_a_pair_named_by_half_is_still_to_be_chosen(shared: Workbench) -> None:
    for named in (["A", None], [None, "B"]):
        body = {"table": readings("column", 3), "spec": test_of("welch_t", groups=named)}
        assert shared.draft(**body, part="plan")["plan"]
        assert shared.draft(**body)["refusal"]["code"] == "stats-choose-groups"


@pytest.mark.parametrize("groups", [1, 2, 3, 4])
def test_a_test_of_pairs_without_a_named_group_takes_it_or_asks(
    shared: Workbench, groups: int
) -> None:
    lines = [
        f"{name},{name}{unit},{time},{unit + at * (unit + g + 1)}"
        for g, name in enumerate("ABCD"[:groups])
        for unit in range(4)
        for at, time in enumerate(["before", "after"])
    ]
    text = "\n".join(["group,unit,time,value", *lines]).encode()
    roles = {name: "unit" for name in ("sample", "experimentalUnit", "pair")}
    mapping = {"value": "value", "group": "group", "time": "time", **roles}
    revision = shared.apply("pairs.csv", text, {"mapping": mapping})
    spec = {"kind": "paired", "pairTimes": ["before", "after"]}
    for method in ("paired_t", "wilcoxon_paired"):
        answers_without_groups(shared, method, groups, spec, revisionId=revision)
