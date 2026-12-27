"""Work saved by an earlier LabViz, and how today's API answers for it.

``write`` saves a chart of each kind of result, a board, a template, tables of counts and survival
and a preview that was not applied, over the HTTP API alone, so it runs with the code of any
version since 2.5. The committed store was written by the code of the tag v2.5.0 and is never
written again: take that code out with ``git archive`` and, from ``V2.0/api``, run::

    PYTHONPATH=<its V2.0/api> python scripts/saved_work.py write <store.zip>

``write <store.zip> first`` saves what 2.3 and 2.4 could, and ``write <store.zip> lying`` what 2.7
added. The stores of v2.3.0, v2.4.0 and v2.7.0 in ``fixtures/stores`` were written so, by the code
of these tags (2.6 was not released).

``answers`` reads the committed store of 2.5.0 with this code and records every answer the workbench
asks for. Run it when an answer changes on purpose::

    python -m scripts.saved_work answers

``tests/test_saved_work.py`` holds the API to these answers, and ``saved-work.test.ts`` of the web
reads them with the web's own schemas.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from labviz_api.artifacts import REGISTRY_TABLE
from labviz_api.config import Settings
from labviz_api.main import create_app

FIXTURE = Path(__file__).resolve().parents[2] / "contracts" / "fixtures" / "v25-store"
KEY = "v" * 43
RED = {"group": "Drug", "color": "#c00000", "marker": "s"}
COLUMNS = [["Vehicle", "Control", "Drug"], ["1", "2", "5"], ["2", "3", "7"], ["4", "4", "8"]]
GROUPED = [
    ["Dose", "WT", "WT", "KO", "KO"],
    ["low", "1", "2", "3", "5"],
    ["high", "2", "4", "6", "7"],
]
DOSES = [
    ["Dose", "A", "B"],
    ["0.01", "1.1", "1.0"],
    ["0.1", "2.4", "1.3"],
    ["0.3", "4.3", "2.2"],
    ["1", "7.6", "4.2"],
    ["3", "9.2", "7.1"],
    ["30", "9.9", "9.8"],
]
PAIRS = "s,t,v\na,before,1\na,after,2\nb,before,2\nb,after,4\nc,before,3\nc,after,6\n"
COUNTS = [["Outcome", "A", "B"], ["Alive", "8", "3"], ["Dead", "2", "7"]]
SURVIVAL = [["time", "event", "group"], ["1", "1", "A"], ["3", "0", "A"], ["2", "1", "B"]]


def client(root: Path) -> TestClient:
    return TestClient(
        create_app(
            Settings(
                database_path=root / "labviz.db",
                object_storage_root=root / "objects",
                allowed_origins=("http://127.0.0.1:3001",),
                public_web_url="http://127.0.0.1:3001",
                local_access_key=KEY,
            )
        )
    )


def unlock(api: TestClient) -> None:
    api.post("/api/v1/local/session", headers={"X-LabViz-Local-Key": KEY}).raise_for_status()


def spec(kind: str, **chosen: Any) -> dict[str, Any]:
    """What the web of 2.5 sent for a chart: every setting, chosen or not."""
    return {
        "schemaVersion": 1,
        "kind": kind,
        "title": "",
        "locale": "en",
        "jitterSeed": "labviz-strip-v1",
        "jitterWidth": 0.3,
        "showPoints": True,
        "summary": "none",
        "summaryUnit": "experimental_unit",
        "pairTimes": [],
        "bandwidth": None,
        "densityScale": "equal_width",
        "pointRendering": "auto",
        "test": None,
        "normalise": None,
        **chosen,
    }


def test(method: str, **chosen: Any) -> dict[str, Any]:
    return {"method": method, "unit": "experimental_unit", "groups": [], **chosen}


class Writer:
    def __init__(self, api: TestClient) -> None:
        self.api = api

    def post(self, url: str, **body: Any) -> dict[str, Any]:
        response = self.api.post(url, **body)
        if response.status_code >= 300:
            raise RuntimeError(f"{url}: {response.text}")
        answer: dict[str, Any] = response.json()
        return answer

    def project(self, name: str) -> str:
        files = {"file": (f"{name}.csv", b"x,y\n1,2\n2,3\n", "text/csv")}
        return (
            f"/api/v1/projects/{self.post('/api/v1/projects', files=files)['projectId']}/research"
        )

    def preview(self, base: str, plan: dict[str, Any], name: str, text: str) -> dict[str, Any]:
        head = self.api.get(base).json()["revisionId"]
        data = {"plan": json.dumps(plan), **({"expectedRevision": head} if head else {})}
        return self.post(f"{base}/preview", data=data, files={"files": (name, text, "text/csv")})

    def apply(self, base: str, plan: dict[str, Any], name: str, text: str) -> str:
        staged = self.preview(base, plan, name, text)
        body = {"token": staged["token"], "expectedRevision": staged["expectedRevision"]}
        return str(self.post(f"{base}/apply", json=body)["revisionId"])

    def table(self, base: str, kind: str, cells: list[list[str]], **options: str) -> str:
        read = self.post(f"{base}/table", json={"tableType": kind, "cells": cells, **options})
        source = read["source"] if "source" in read else read["table"]
        return self.apply(base, source["plan"], source["name"], source["text"])

    def chart(self, base: str, revision: str, settings: dict[str, Any]) -> str:
        body = {"revisionId": revision, "spec": settings}
        return str(self.post(f"{base}/charts", json=body)["id"])


def save_all(api: TestClient) -> None:
    writer = Writer(api)
    base = writer.project("columns")
    revision = writer.table(base, "column", COLUMNS)
    dunnett = test("one_way_anova", comparisons="dunnett", control="Control")
    marked = writer.chart(
        base,
        revision,
        spec("box_points", title="H_{2}O", categoryStyles=[RED], test=dunnett),
    )
    fold = {"control": "Control", "scale": "fold"}
    welch = test("welch_t", groups=["Drug", "Control"])
    writer.chart(base, revision, spec("bar_points", summary="mean_sd", normalise=fold, test=welch))
    writer.chart(base, revision, spec("violin", summary="median_iqr", bandwidth=0.8))
    writer.chart(base, revision, spec("grouped_strip"))
    bracket = {
        "kind": "bound_bracket",
        "chartId": marked,
        "method": "one_way_anova",
        "comparisonMethod": "dunnett",
        "pair": ["Drug", "Control"],
        "labelStyle": "stars",
    }
    layers = [{"kind": "chart", "chartId": marked}]
    panel = {"id": "p1", "label": "A", "layers": layers, "annotations": [bracket]}
    board = writer.post(f"{base}/figure-boards", json={"schemaVersion": 2, "panels": [panel]})
    writer.post(f"{base}/templates", json={"boardId": board["id"], "name": "Recipe"})
    base = writer.project("grouped")
    revision = writer.table(base, "grouped", GROUPED)
    low = {"group": "low", "color": "#123456", "marker": "D"}
    within = test("two_way_anova", comparisons="within_group")
    writer.chart(base, revision, spec("factor_bar", summary="mean_sem", test=within))
    writer.chart(base, revision, spec("factor_strip", categoryStyles=[low]))
    base = writer.project("xy")
    revision = writer.table(base, "xy", DOSES, replicates="repeated_units")
    fit = {"model": "four_parameter_logistic", "compareEc50": True}
    writer.chart(base, revision, spec("xy", fit=fit, summary="mean"))
    area = {"baseline": "first"}
    writer.chart(base, revision, spec("xy", auc=area, showPoints=False, summary="mean"))
    base = writer.project("paired")
    times = ["before", "after"]
    roles = {"value": "v", "sample": "s", "experimentalUnit": "s", "pair": "s", "time": "t"}
    plan = {"mapping": roles, "validatePairs": True, "pairTimes": times}
    revision = writer.apply(base, plan, "pairs.csv", PAIRS)
    writer.chart(base, revision, spec("paired", pairTimes=times, test=test("paired_t")))
    writer.preview(base, plan, "next.csv", PAIRS.replace(",6", ",7"))
    # A table of counts took the place of the measurements until 2.7.
    base = writer.project("counts")
    writer.chart(base, writer.table(base, "column", COLUMNS), spec("grouped_strip"))
    writer.table(base, "contingency", COUNTS)
    writer.table(writer.project("survival"), "survival", SURVIVAL)


def save_first(api: TestClient) -> None:
    """The three kinds of 2.3 and 2.4, a captured chart of an imported file, and a figure."""
    writer = Writer(api)
    base = writer.project("first")
    roles = {"value": "v", "sample": "s", "experimentalUnit": "s", "group": "g"}
    names = ["Vehicle", "Control", "Drug"]
    rows = [
        f"{name}-{i},{name},{value}"
        for name, column in zip(names, zip(*COLUMNS[1:], strict=True), strict=True)
        for i, value in enumerate(column)
    ]
    text = "\n".join(["s,g,v", *rows]) + "\n"
    revision = writer.apply(base, {"mapping": roles}, "groups.csv", text)
    first = {
        name: value
        for name, value in spec("grouped_strip", summary="mean", categoryStyles=[RED]).items()
        if name not in {"test", "normalise"}
    }
    strip = writer.chart(base, revision, first)
    writer.chart(base, revision, first | {"kind": "violin", "summary": "median"})
    captured = writer.post(f"{base}/figure-sources")["id"]
    board = writer.post(f"{base}/figure-boards", json={"panelChartIds": [strip, captured]})
    writer.post(f"{base}/templates", json={"boardId": board["id"], "name": "Recipe"})
    base = writer.project("first pairs")
    times = ["before", "after"]
    roles = {"value": "v", "sample": "s", "experimentalUnit": "s", "pair": "s", "time": "t"}
    plan = {"mapping": roles, "validatePairs": True, "pairTimes": times}
    revision = writer.apply(base, plan, "pairs.csv", PAIRS)
    alone = {"kind": "paired", "pairTimes": times, "summary": "none", "categoryStyles": []}
    paired = writer.chart(base, revision, first | alone)
    writer.post(f"{base}/figure-boards", json={"panelChartIds": [paired]})


def save_lying(api: TestClient) -> None:
    """What 2.7 added: a lying chart, marks of a test, charts of counts and survival on a figure."""
    writer = Writer(api)
    base = writer.project("lying")
    revision = writer.table(base, "column", COLUMNS)
    tukey = test("one_way_anova", comparisons="tukey")
    chosen = spec("bar_points", summary="mean_sd", categoryStyles=[RED], test=tukey)
    marked = chosen | {"marks": {"label": "p"}}
    upright = writer.chart(base, revision, marked)
    writer.chart(base, revision, marked | {"orientation": "horizontal"})
    counts = writer.post(f"{base}/figure-sources/counts", json={"cells": COUNTS})["id"]
    times = {"tableType": "survival", "cells": SURVIVAL}
    survival = writer.post(f"{base}/figure-sources/survival", json=times)["id"]
    ids = {"A": upright, "B": counts, "C": survival}
    panels = [
        {"id": label, "label": label, "layers": [{"kind": "chart", "chartId": chart}]}
        for label, chart in ids.items()
    ]
    layout = {"rows": 1, "cols": 3}
    figure = {"schemaVersion": 2, "layout": layout, "panels": panels}
    writer.post(f"{base}/figure-boards", json=figure)
    alone = writer.post(f"{base}/figure-boards", json={**figure, "panels": panels[:1]})
    writer.post(f"{base}/templates", json={"boardId": alone["id"], "name": "Recipe"})


SAVES = {"all": save_all, "first": save_first, "lying": save_lying}


def write(target: Path, saves: str = "all") -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with client(root) as api:
            unlock(api)
            SAVES[saves](api)
        database = root / "packed.db"
        with closing(sqlite3.connect(root / "labviz.db")) as connection:
            connection.execute("VACUUM INTO ?", (str(database),))
            # The pictures are most of the bytes, and no answer recorded here reads them.
            pictures = {
                digest
                for (digest,) in connection.execute(
                    f"SELECT sha256 FROM {REGISTRY_TABLE} WHERE media_type IN "
                    "('image/svg+xml','image/png','application/pdf')"
                )
            }
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as store:
            store.write(database, "labviz.db")
            for path in sorted((root / "objects").rglob("*")):
                if path.is_file() and path.name.removesuffix(".json") not in pictures:
                    store.write(path, path.relative_to(root).as_posix())


def answers(api: TestClient) -> dict[str, Any]:
    """Each request the workbench opens saved work with, and its answer.

    Without the plans, which are stored bytes: ``test_stored_plans.py`` keeps those readable.
    """
    found: dict[str, Any] = {}

    def get(url: str) -> Any:
        response = api.get(url)
        if response.status_code != 200:
            raise RuntimeError(f"{url}: {response.text}")
        found[url] = response.json()
        return found[url]

    for project in get("/api/v1/projects")["projects"]:
        url = f"/api/v1/projects/{project['id']}"
        get(url)
        for part in ("workspace", "preview", "quality"):
            get(f"{url}/{part}")
        base = f"{url}/research"
        view = get(base)
        head = view["revisionId"]
        kept = [table["revisionId"] for table in view["tables"]]
        for revision in dict.fromkeys([head, *kept]):
            get(f"{base}/table?revision={revision}")
        for kind, limit in (("samples", 200), ("observations", 100)):
            get(f"{base}/page?kind={kind}&offset=0&limit={limit}&revision={head}")
        for chart in get(f"{base}/charts")["charts"]:
            saved = f"{base}/charts/{chart['id']}"
            get(f"{saved}?offset=0")
            if chart["spec"]["kind"] == "xy":
                get(f"{saved}/artifact/json")
        get(f"{base}/figure-sources")
        get(f"{base}/templates")
        for board in get(f"{base}/figure-boards")["boards"]:
            get(f"{base}/figure-boards/{board['id']}")
    return found


def unpack(root: Path, source: Path = FIXTURE / "store.zip") -> None:
    with zipfile.ZipFile(source) as store:
        store.extractall(root)


def record() -> None:
    with tempfile.TemporaryDirectory() as folder:
        unpack(Path(folder))
        with client(Path(folder)) as api:
            unlock(api)
            lines = [
                f"{json.dumps(url)}: {json.dumps(body, ensure_ascii=False)}"
                for url, body in answers(api).items()
            ]
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    (FIXTURE / "answers.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(Path(sys.argv[2]), *sys.argv[3:])
    else:
        record()
