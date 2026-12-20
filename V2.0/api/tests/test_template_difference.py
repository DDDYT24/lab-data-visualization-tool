"""Templates of any research figure, applied to a second batch, and what the new data changed."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from semantic_figures import figure_content
from test_figure_layout import MOSAIC, figure
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_tests import R12, r12_by_reading

from labviz_api.main import create_app
from labviz_api.workflow_template import MAX_IMAGE, small_image

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25"
SEED = 20261219
#: Each reference design: its file, columns, and the chart drawn from it.
DESIGNS: dict[str, tuple[str, dict[str, str], dict[str, Any]]] = {
    "R01": (
        "R01_two_groups_unpaired.csv",
        {"sample": "animal", "group": "group", "value": "value"},
        {"summary": "mean_sd", "test": {"method": "welch_t"}},
    ),
    "R05": (
        "R05_treatments_vs_control.csv",
        {"sample": "well", "group": "treatment", "value": "value"},
        {
            "kind": "bar_points",
            "summary": "mean_sd",
            "test": {"method": "one_way_anova", "comparisons": "dunnett"},
        },
    ),
    "R09": (
        "R09_two_factor.csv",
        {"sample": "animal", "group": "genotype", "factorB": "treatment", "value": "value"},
        {
            "kind": "factor_bar",
            "summary": "mean_sd",
            "test": {"method": "two_way_anova", "comparisons": "within_group"},
        },
    ),
    "R12": (
        "R12_time_course.csv",
        {"sample": "animal", "group": "group", "x": "time_min", "value": "glucose"},
        {
            "kind": "xy",
            "summary": "mean_sem",
            "showPoints": False,
            "test": {"method": "repeated_anova", "comparisons": "per_time", "adjustment": "sidak"},
        },
    ),
    "R13": (
        "R13_dose_response.csv",
        {
            "sample": "replicate",
            "group": "compound",
            "x": "concentration_uM",
            "value": "viability_pct",
        },
        {"kind": "xy", "fit": {"model": "four_parameter_logistic", "compareEc50": True}},
    ),
}


def source(name: str) -> bytes:
    return (FIXTURES / DESIGNS[name][0]).read_bytes()


def second_batch(name: str, drop: Callable[[list[str]], bool] = lambda row: False) -> bytes:
    """The same design measured again: every value a little different, some rows missing."""
    header, *rows = source(name).decode().splitlines()
    noise = np.random.default_rng(SEED).normal(1.05, 0.04, len(rows))
    lines = [header]
    for row, factor in zip(rows, noise, strict=True):
        cells = row.split(",")
        if not drop(cells):
            lines.append(",".join([*cells[:-1], f"{float(cells[-1]) * factor:.4f}"]))
    return ("\n".join(lines) + "\n").encode()


def incomplete_experiment(row: list[str]) -> bool:
    """Experiment B3 was measured at four doses, too few for a curve of its own."""
    return row[0] == "B3" and row[2] not in {"0.003", "0.1", "1", "10"}


def plan_of(name: str) -> dict[str, Any]:
    mapping = DESIGNS[name][1]
    return {"mapping": {**mapping, "experimentalUnit": mapping["sample"]}}


class Lab:
    """One project, and the figures saved in it."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.project = project(client)
        self.base = f"/api/v1/projects/{self.project}/research"

    def post(self, path: str, body: Any) -> dict[str, Any]:
        response = self.client.post(self.base + path, json=body)
        assert response.status_code == 200, response.text
        return cast(dict[str, Any], response.json())

    def chart(self, name: str, data: bytes, **spec: Any) -> dict[str, Any]:
        revision = applied(self.client, self.project, data, plan_of(name))
        return self.post(
            "/charts", {"revisionId": revision, "spec": {**DESIGNS[name][2], "title": name, **spec}}
        )

    def board(self, charts: list[dict[str, Any]], **extra: Any) -> str:
        labels = "ABCDEF"[: len(charts)]
        extra = {"layout": {"rows": -(-len(charts) // 2), "cols": 2}, **extra}
        if len(charts) == 1:
            extra["layout"] = {"rows": 1, "cols": 1}
        return str(
            self.post("/figure-boards", figure([c["id"] for c in charts], labels, **extra))["id"]
        )

    def template(self, board: str) -> dict[str, Any]:
        return self.post("/templates", {"boardId": board, "name": "Again"})

    @property
    def head(self) -> str:
        return str(self.client.get(self.base).json()["revisionId"])

    def preview(self, template: str, files: list[bytes], tables: Any = None) -> Any:
        data = {"expectedRevision": self.head}
        if tables is not None:
            data["tables"] = json.dumps(tables)
        return self.client.post(
            f"{self.base}/templates/{template}/preview",
            data=data,
            files=[("file", ("chart.csv", content, "text/csv")) for content in files],
        )

    def apply(self, check: dict[str, Any]) -> dict[str, Any]:
        return self.post(
            "/template-apply",
            {"token": check["token"], "expectedRevision": check["expectedRevision"]},
        )

    def content(self, board: str) -> dict[str, Any]:
        return figure_content(self.client, self.base, board)


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        yield Lab(client)


def checked(response: Any) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    check = cast(dict[str, Any], response.json())
    assert check["figureReady"], check
    return check


def rows_of(difference: dict[str, Any], kind: str, name: str | None = None) -> list[dict[str, Any]]:
    return [
        row
        for row in difference["rows"]
        if row["kind"] == kind and (name is None or row["name"] == name)
    ]


def states(difference: dict[str, Any], side: str, result: dict[str, Any]) -> None:
    """Every n, estimate and p of a result is in the difference view, unrounded."""
    analysis = result["analysis"]
    numbers = analysis["result"]
    shown = {
        (row["kind"], row["name"], row["group"], row["other"], row["level"]): row[side]["value"]
        for row in difference["rows"]
        if row[side] is not None
    }
    for group in analysis["groups"]:
        assert shown["n", "n", group["group"], None, group.get("level")] == group["n"]
    if numbers["p"] is not None:
        assert shown["p", "p", None, None, None] == numbers["p"]
    if numbers["estimate"] is not None:
        estimate = numbers["estimate"]
        assert shown["estimate", estimate["name"], None, None, None] == estimate["value"]
    for effect in numbers.get("effects") or []:
        assert shown["p", effect["term"], None, None, None] == effect["p"]
    for row in (numbers.get("comparisons") or {}).get("rows", []):
        pair = (*map(str, row["groups"]), row.get("at"))
        assert shown["estimate", "comparison", *pair] == row["estimate"]
        assert shown["p", "comparison", *pair] == row["p"]


@pytest.mark.parametrize("name", ["R01", "R05", "R12", "R13"])
def test_a_design_drawn_again_equals_the_figure_made_by_hand(lab: Lab, name: str) -> None:
    drop = incomplete_experiment if name == "R13" else lambda row: False
    old = lab.chart(name, source(name))
    template = lab.template(lab.board([old], title="Figure"))
    new = second_batch(name, drop)
    check = checked(lab.preview(template["id"], [new]))
    made = lab.apply(check)["boardId"]
    by_hand_chart = lab.chart(name, new)
    by_hand = lab.board([by_hand_chart], title="Figure")
    assert lab.content(made) == lab.content(by_hand)
    (report,) = check["panels"]
    states(report["difference"], "before", old)
    states(report["difference"], "after", by_hand_chart)


def test_the_composed_figure_is_drawn_again_with_one_file_per_table(lab: Lab) -> None:
    names = ["R01", "R05", "R09", "R12"]
    look = {
        "layout": {"rows": 2, "cols": 2, "labelStyle": "journal"},
        "canvas": {"sizePreset": "journal_183"},
        "title": "第二批 Batch",
    }
    old = [lab.chart(name, source(name)) for name in names]
    template = lab.template(lab.board(old, **look))
    assert [table["panels"] for table in template["sources"]] == [["A"], ["B"], ["C"], ["D"]]
    new = [second_batch(name) for name in names]
    before = lab.head
    # The files in another order than the tables.
    tables = [{"file": 3 - i, "fields": {}} for i in range(4)]
    check = checked(lab.preview(template["id"], new[::-1], tables))
    made = lab.apply(check)
    assert lab.head == made["revisionId"] != before
    by_hand = [lab.chart(name, data) for name, data in zip(names, new, strict=True)]
    assert lab.content(made["boardId"]) == lab.content(lab.board(by_hand, **look))
    for report, was, now in zip(check["panels"], old, by_hand, strict=True):
        states(report["difference"], "before", was)
        states(report["difference"], "after", now)


def test_an_incomplete_experiment_changes_method_and_unit_not_the_estimate(lab: Lab) -> None:
    old = lab.chart("R13", source("R13"))
    assert old["analysis"]["analysisUnit"] == "experimental_unit"
    template = lab.template(lab.board([old]))
    new = second_batch("R13", incomplete_experiment)
    (report,) = checked(lab.preview(template["id"], [new]))["panels"]
    difference = report["difference"]
    assert difference["methodChanged"] and difference["unitChanged"]
    assert (difference["before"]["unit"], difference["after"]["unit"]) == (
        "experimental_unit",
        "observation",
    )
    for kind in ("estimate", "statistic", "p", "n"):
        assert rows_of(difference, kind)
        assert all(row["change"] is None for row in rows_of(difference, kind))
    # The curves are the same model fitted to observations before and after.
    assert all(row["change"] is not None for row in rows_of(difference, "fit"))


def test_a_missing_reading_changes_the_method_and_its_bracket_follows(lab: Lab) -> None:
    data = r12_by_reading()
    plan = {"mapping": {**R12, "sample": "reading", "factorB": "time_min"}}
    test = {"method": "repeated_anova", "comparisons": "per_time"}
    old = lab.post(
        "/charts",
        {
            "revisionId": applied(lab.client, lab.project, data, plan),
            "spec": {"kind": "factor_strip", "test": test},
        },
    )
    first = old["analysis"]["result"]["comparisons"]["rows"][0]
    spec = figure([old["id"]], "A")
    spec["panels"][0]["annotations"] = [
        {
            "kind": "bound_bracket",
            "chartId": old["id"],
            "method": "repeated_anova",
            "comparisonMethod": "per_time",
            "pair": first["groups"],
            "at": first["at"],
            "labelStyle": "stars",
        }
    ]
    template = lab.template(lab.post("/figure-boards", spec)["id"])
    lines = data.splitlines(keepends=True)
    check = checked(lab.preview(template["id"], [b"".join([*lines[:5], *lines[6:]])]))
    difference = check["panels"][0]["difference"]
    assert difference["methodChanged"] and not difference["unitChanged"]
    assert all(row["change"] is None for row in rows_of(difference, "p"))
    made = lab.client.get(f"{lab.base}/figure-boards/{lab.apply(check)['boardId']}").json()
    (note,) = made["spec"]["panels"][0]["annotations"]
    assert note["method"] == difference["after"]["method"] == "mixed_model"


def test_a_curve_says_at_which_point_a_reading_is_missing(lab: Lab) -> None:
    old = lab.chart("R12", source("R12"))
    template = lab.template(lab.board([old]))
    animal, group, time, _ = source("R12").decode().splitlines()[2].split(",")
    data = b"".join(
        line
        for line in source("R12").splitlines(keepends=True)
        if not line.startswith(f"{animal},{group},{time},".encode())
    )
    (report,) = checked(lab.preview(template["id"], [data]))["panels"]
    counts = {
        (row["group"], row["level"]): row["change"]
        for row in rows_of(report["difference"], "summary", "n")
    }
    assert counts.pop((group, float(time))) == -1
    assert counts and set(counts.values()) == {0}
    means = rows_of(report["difference"], "summary", "mean_sem")
    assert len(means) == len(counts) + 1
    assert [row["group"] for row in means if row["change"]] == [group]


@pytest.mark.parametrize(
    ("count", "extra"),
    [
        (1, {"fontFamily": "Arial", "categoryCounts": False}),
        (2, {"provenanceOnFigure": True, "canvas": {"sizePreset": "journal_89"}}),
        (3, {"layout": {"rows": 1, "cols": 3}, "axisMode": "shared_y"}),
        (5, {"layout": {"rows": 2, "cols": 3}, "canvas": {"grayscale": True}}),
        (6, {"layout": {"kind": "mosaic", "rows": 3, "cols": 3, "mosaic": MOSAIC}}),
    ],
)
def test_panels_of_one_table_come_back_on_one_revision(
    lab: Lab, count: int, extra: dict[str, Any]
) -> None:
    kinds: list[dict[str, Any]] = [{}, {"kind": "violin", "test": None}, {"kind": "box_points"}]
    revision = applied(lab.client, lab.project, source("R01"), plan_of("R01"))
    charts = [
        lab.post("/charts", {"revisionId": revision, "spec": {**DESIGNS["R01"][2], **kinds[i % 3]}})
        for i in range(count)
    ]
    saved = lab.board(charts, **extra)
    template = lab.template(saved)
    (table,) = template["sources"]
    assert table["panels"] == list("ABCDEF"[:count])
    # The same data again gives the same figure.
    made = lab.apply(checked(lab.preview(template["id"], [source("R01")])))
    content = lab.content(made["boardId"])
    assert content == lab.content(saved)
    assert "revision-1" not in json.dumps(content)


def test_layers_notes_and_a_fit_table_are_kept(lab: Lab) -> None:
    revision = applied(lab.client, lab.project, source("R01"), plan_of("R01"))
    spec = DESIGNS["R01"][2]
    boxes, dots = (
        lab.post("/charts", {"revisionId": revision, "spec": {**spec, **kind}})
        for kind in ({"kind": "box_points"}, {})
    )
    fit = lab.chart("R13", source("R13"))
    body = figure([boxes["id"], fit["id"]], "AB", layout={"rows": 1, "cols": 2}, fitTable="below")
    body["panels"][0]["layers"].append({"kind": "chart", "chartId": dots["id"]})
    body["panels"][0]["annotations"] = [
        {"kind": "hline", "value": 1.2, "label": "Limit"},
        {"kind": "text", "x": 0.2, "y": 1.1, "text": "峰值"},
    ]
    saved = lab.post("/figure-boards", body)["id"]
    template = lab.template(saved)
    assert [table["panels"] for table in template["sources"]] == [["A"], ["B"]]
    tables = [{"file": 0, "fields": {}}, {"file": 1, "fields": {}}]
    check = checked(lab.preview(template["id"], [source("R01"), source("R13")], tables))
    assert lab.content(lab.apply(check)["boardId"]) == lab.content(saved)


def test_new_and_missing_groups_have_one_side_only(lab: Lab) -> None:
    template = lab.template(lab.board([lab.chart("R05", source("R05"))]))
    names = sorted({line.split(",")[1] for line in source("R05").decode().splitlines()[1:]})
    renamed = next(name for name in names if name != "Untreated")
    new = second_batch("R05").replace(b"," + renamed.encode() + b",", b",Extra,")
    (report,) = checked(lab.preview(template["id"], [new]))["panels"]
    counts = {row["group"]: row for row in rows_of(report["difference"], "n")}
    assert counts[renamed]["after"] is None and counts[renamed]["change"] is None
    assert counts["Extra"]["before"] is None and counts["Extra"]["change"] is None
    assert counts["Untreated"]["change"] == 0


def test_a_rank_test_has_comparisons_without_an_estimate(lab: Lab) -> None:
    test = {"method": "kruskal_wallis", "comparisons": "dunn"}
    template = lab.template(lab.board([lab.chart("R05", source("R05"), test=test)]))
    (report,) = checked(lab.preview(template["id"], [second_batch("R05")]))["panels"]
    difference = report["difference"]
    assert rows_of(difference, "p", "comparison")
    assert not rows_of(difference, "estimate", "comparison")


def test_the_snapshot_stays_in_its_project(lab: Lab) -> None:
    template = lab.template(lab.board([lab.chart("R01", source("R01"))]))
    assert template["hasResults"]
    url = f"{lab.base}/templates/{template['id']}"
    recipe = lab.client.get(url).json()
    assert "snapshot" not in recipe
    check = checked(lab.preview(template["id"], [second_batch("R01")]))
    for name in ("imageBefore", "imageAfter"):
        with Image.open(io.BytesIO(base64.b64decode(check[name]))) as image:
            assert image.format == "PNG" and image.width <= 960
    # A file says nothing about old results, and one that claims to is refused.
    imported = lab.post("/templates/import", recipe)
    assert not imported["hasResults"]
    check = checked(lab.preview(imported["id"], [second_batch("R01")]))
    assert check["panels"][0]["difference"] is None and check["imageBefore"] is None
    forged = {**recipe, "snapshot": {"charts": [None], "image": ""}}
    assert lab.client.post(lab.base + "/templates/import", json=forged).status_code == 422


@pytest.mark.parametrize(
    "change",
    [
        {"charts": []},
        {"sources": []},
        {"schemaVersion": 3},
        {"script": "x"},
        {"name": "n" * 101},
        {"stylesEveryGroup": True},
    ],
)
def test_malformed_template_files_are_refused(lab: Lab, change: dict[str, Any]) -> None:
    template = lab.template(lab.board([lab.chart("R01", source("R01"))]))
    recipe = lab.client.get(f"{lab.base}/templates/{template['id']}").json()
    response = lab.client.post(lab.base + "/templates/import", json={**recipe, **change})
    assert response.status_code == 422, response.text
    recipe["charts"][0]["source"] = 4
    assert lab.client.post(lab.base + "/templates/import", json=recipe).status_code == 422


@pytest.mark.parametrize(
    ("files", "tables"),
    [
        (1, [{"file": 0, "fields": {}}]),
        (2, [{"file": 0, "fields": {}}, {"file": 0, "fields": {}}]),
        (1, [{"file": 0, "fields": {}}, {"file": 1, "fields": {}}]),
        (1, [{"file": 0, "fields": {"no such column": "x"}}, {"file": 0, "fields": {}}]),
    ],
)
def test_files_must_fit_the_tables(lab: Lab, files: int, tables: list[dict[str, Any]]) -> None:
    charts = [lab.chart(name, source(name)) for name in ("R01", "R05")]
    template = lab.template(lab.board(charts))
    response = lab.preview(template["id"], [source("R01")] * files, tables)
    assert response.status_code == 422 and response.json()["code"] == "template-mapping"


def test_a_large_picture_is_made_small_enough() -> None:
    noise = np.random.default_rng(SEED).integers(0, 256, (3000, 2400, 3), dtype=np.uint8)
    stream = io.BytesIO()
    Image.fromarray(noise).save(stream, format="PNG")
    assert len(small_image(stream.getvalue())) <= MAX_IMAGE
