"""Count charts held by a figure, and what a counts table cannot do."""

from __future__ import annotations

import csv
import io
import itertools
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from openpyxl import load_workbook
from test_figure_exports import groups
from test_figure_exports import source as measured
from test_figure_layout import figure
from test_research_api import project, settings, unlock

from labviz_api.figure_spec import FigureSpec
from labviz_api.main import create_app
from labviz_api.preflight import inspect_chart, inspect_figure
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_count_chart import CountChartRequest, count_chart, count_source
from labviz_api.research_figure_render import figure_inches, render_board
from labviz_api.research_survival_chart import SurvivalChartRequest, survival_chart
from labviz_api.table_charts import count_method

CELLS = [["Outcome", "Control", "Drug"], ["Alive", "12", "20"], ["Dead", "18", "10"]]


def board(sources: list[Any], **extra: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = "ABCD"[: len(sources)]
    spec = FigureSpec.model_validate(figure(["c"], labels, layout={"cols": len(labels)}, **extra))
    artifacts, scene = render_board(sources, spec)
    plans = {label: json.loads(artifacts[f"plan:{label}"]) for label in labels}
    report = inspect_figure(
        native=figure_inches(spec),
        labels=list(labels),
        plans=plans,
        sources={},
        provenance=spec.provenance_on_figure,
        width_mm=None,
        tiff_dpi=600,
        svg=artifacts["svg"],
        png=artifacts["png"],
        pdf=artifacts["pdf"],
    )
    return plans, {
        "png": artifacts["png"],
        "scene": scene,
        "codes": {item.code for item in report.findings},
    }


@pytest.mark.parametrize("style", ["stacked", "percent_stacked"])
def test_a_count_panel_keeps_the_bars_of_its_own_chart(style: Any) -> None:
    request = CountChartRequest(cells=CELLS, style=style)
    alone = count_chart(request)["plan"]["panels"][0]
    plans, drawn = board(
        [measured(groups(["Control", "Drug"])), count_source(request)],
        canvas={"sizePreset": "journal_183"},
        provenanceOnFigure=True,
    )
    panel = plans["B"]["panels"][0]
    for kept, first in zip(panel["marks"], alone["marks"], strict=True):
        assert {k: kept[k] for k in ("id", "x0", "x1", "y0", "y1")} == {
            k: first[k] for k in ("id", "x0", "x1", "y0", "y1")
        }
    assert [note["text"] for note in panel["notes"]] == ["12 / 18", "20 / 10"]
    assert "Counted observations=60" in plans["B"]["disclosures"]
    assert "Counts above each bar follow the legend order." in plans["B"]["disclosures"]
    assert not drawn["codes"] & {"text-outside-page", "category-text-overlap"}
    targets = [mark for mark in drawn["scene"]["marks"] if mark["panel"] == "B"]
    assert {mark["label"] for mark in targets} >= {"Control / Alive: 12", "Drug / Dead: 10"}


TITANIC = [
    ["Class", "Died", "Survived"],
    ["1st", "122", "203"],
    ["2nd", "167", "118"],
    ["3rd", "528", "178"],
    ["Crew", "673", "212"],
]


@pytest.mark.parametrize("bars", [None, "rows"])
def test_bars_stand_for_the_columns_or_the_rows_of_the_table(bars: Any) -> None:
    """How many of each class survived: only bars of the rows can say it."""
    request = CountChartRequest(cells=TITANIC, style="percent_stacked", bars=bars)
    chart = count_chart(request)
    panel = chart["plan"]["panels"][0]
    assert [tick["label"] for tick in panel["axes"]["x"]["ticks"]] == (
        ["1st", "2nd", "3rd", "Crew"] if bars else ["Died", "Survived"]
    )
    first = [round(mark["y1"][0], 1) for mark in panel["marks"]]
    assert first == ([37.5, 100] if bars else [8.2, 19.4, 54.8, 100])
    # chisq.test(apply(Titanic, c(1, 4), sum)) in R: X-squared = 190.4, df = 3.
    assert chart["analysis"]["statistic"]["value"] == pytest.approx(190.4, abs=0.05)
    rows = count_source(request)["rows"]
    assert sum(row["values"]["count"] for row in rows) == 2201
    assert {row["values"]["group"] for row in rows} == set(
        (row[0] for row in TITANIC[1:]) if bars else TITANIC[0][1:]
    )


@pytest.mark.parametrize(
    ("method", "locale", "said"),
    [
        ("chi_square", "zh", "Pearson 卡方检验：χ²(3) = 190.4，p < 0.0001"),
        ("chi_square", "en", "Pearson's chi-square test: χ²(3) = 190.4, p < 0.0001"),
        ("fisher_exact", "en", "Fisher's exact test: p = 0.0692"),
    ],
)
def test_a_new_count_chart_says_its_test_and_a_stored_one_does_not(
    method: Any, locale: Any, said: str
) -> None:
    cells = CELLS if method == "fisher_exact" else TITANIC
    stored = CountChartRequest(cells=cells, method=method, locale=locale, palette="distinct_12")
    assert "notes" not in stored.model_dump() and "bars" not in stored.model_dump()
    assert len(count_chart(stored.new())["plan"]["disclosures"]) == 1
    asked = CountChartRequest(cells=cells, method=method, locale=locale)
    assert count_chart(asked.new())["plan"]["disclosures"][1:] == [said]


def test_axis_controls_leave_the_counts_above_their_bars() -> None:
    source = count_source(CountChartRequest(cells=CELLS))
    spec = figure(["c"], "A")
    spec["panels"][0]["axes"] = {"y": {"domain": [0, 50]}}
    artifacts, _ = render_board([source], FigureSpec.model_validate(spec))
    panel = json.loads(artifacts["plan:A"])["panels"][0]
    assert panel["axes"]["y"]["domain"] == [0, 50]
    assert [note["x"] for note in panel["notes"]] == [0, 1]


def test_a_count_chart_is_captured_saved_exported_and_refused_as_a_template(
    tmp_path: Path,
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        captured = client.post(base + "/figure-sources/counts", json={"cells": CELLS})
        assert captured.status_code == 200, captured.text
        refused = client.post(base + "/figure-sources/counts", json={"cells": [["a"]]})
        assert refused.json()["code"] == "contingency-empty"
        (listed,) = client.get(base + "/figure-sources").json()["charts"]
        # Named by what it counts: two count charts of one project can be told apart.
        title = "Alive / Dead (Control, Drug)"
        assert (listed["spec"]["kind"], listed["spec"]["title"]) == ("contingency", title)
        saved = client.post(base + "/figure-boards", json=figure([captured.json()["id"]], "A"))
        assert saved.status_code == 200, saved.text
        shown = client.get(base + "/figure-boards/" + saved.json()["id"]).json()
        assert (shown["artifactState"], shown["panels"][0]["observations"]) == ("ready", 60)
        linked = client.get(base + f"/figure-boards/{saved.json()['id']}/interaction").json()
        # The fields the linked table of the browser reads on every row.
        assert {row["sampleLabel"]: (row["value"], row["unit"]) for row in linked["rows"]} == {
            "Control / Alive": (12, "count"),
            "Control / Dead": (18, "count"),
            "Drug / Alive": (20, "count"),
            "Drug / Dead": (10, "count"),
        }
        template = client.post(
            base + "/templates", json={"boardId": saved.json()["id"], "name": "Counts"}
        )
        assert template.json()["code"] == "template-count-table"
        again = client.post(base + "/figure-sources/counts", json={"cells": CELLS})
        assert again.json() == captured.json()
        # Counts are the reason given even where the grid could not be a template either.
        wide = client.post(
            base + "/figure-boards",
            json=figure([captured.json()["id"]] * 3, "ABC", layout={"rows": 1, "cols": 3}),
        )
        assert wide.status_code == 200, wide.text
        template = client.post(
            base + "/templates", json={"boardId": wide.json()["id"], "name": "Counts"}
        )
        assert template.json()["code"] == "template-count-table"
        drafted = client.post(
            base + "/outputs/preview?dpi=300", json={"boardId": saved.json()["id"]}
        )
        assert drafted.status_code == 200, drafted.text
        manifest = drafted.json()["manifest"]
        assert manifest["panels"][0]["observations"] == 60
        notes = drafted.json()["notes"]
        assert "Control (n = 30), Drug (n = 30)" in notes["legendEn"]
        assert "Pearson's chi-square test" in notes["methodsEn"]
        assert "Pearson 卡方检验" in notes["methodsZh"]
        (annotation,) = manifest["panels"][0]["statisticalAnnotations"]
        assert (annotation["method"], annotation["source"]) == (
            "chi_square",
            "panels/A-analysis.json",
        )
        assert annotation["textEn"].startswith("We compared the counts using Pearson's chi-square")
        kept = client.post(
            base + "/outputs",
            json={"token": drafted.json()["token"], "notes": notes, "reviewedIncludedData": True},
        )
        assert kept.status_code == 200, kept.text
        package = client.get(base + f"/outputs/{kept.json()['id']}/download")
        with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
            text = archive.read("panels/A-source.csv").decode("utf-8-sig")
            workbook = load_workbook(io.BytesIO(archive.read("Source Data.xlsx")), read_only=True)
            (_, stored) = list(workbook["Stored analyses"].values)
            assert "chi_square" in stored
        cells = {(r["group"], r["outcome"]): r["count"] for r in csv.DictReader(io.StringIO(text))}
        assert cells[("Drug", "Alive")] == "20"


@pytest.mark.parametrize("method", ["chi_square", "fisher_exact"])
def test_methods_text_of_small_counts(method: str) -> None:
    request = CountChartRequest.model_validate(
        {"cells": [["O", "A", "B"], ["x", "3", "2"], ["y", "2", "3"]], "method": method}
    )
    analysis = count_chart(request)["analysis"]
    en, zh = count_method(analysis, "en"), count_method(analysis, "zh")
    assert ("Small expected counts" in en) == ("期望计数偏小" in zh) == (method == "chi_square")
    assert zh.startswith("对计数采用 ") and ", p" not in zh


def test_a_template_of_a_counts_or_survival_table_is_not_saved(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        base = f"/api/v1/projects/{project(client)}/research"
        chart_table = {
            "schemaVersion": 1,
            "mapping": {"value": "Alive"},
            "steps": [
                {
                    "kind": "chart_table",
                    "tableType": "contingency",
                    "headers": CELLS[0],
                }
            ],
        }
        body = {
            "name": "Counts",
            "figure": {"panelChartIds": ["panel-0"]},
            "panels": [
                {
                    "kind": "scientific",
                    "sourceColumns": ["Outcome"],
                    "plan": chart_table,
                    "chart": {"kind": "grouped_strip"},
                    "expectedUnit": "count",
                }
            ],
        }
        refused = client.post(base + "/templates/import", json=body)
        assert refused.json()["code"] == "template-count-table", refused.text
        assert client.get(base + "/templates").json()["templates"] == []


def test_count_and_survival_charts_are_inspected_before_export(tmp_path: Path) -> None:
    many = [["Outcome", *(f"Very long group name {i}" for i in range(12))], ["Alive", *["3"] * 12]]
    many.append(["Dead", *["4"] * 12])
    survival = [["time", "event", "group"], ["3", "1", "A"], ["5", "0", "A"], ["4", "1", "B"]]
    for chart in (
        count_chart(CountChartRequest(cells=CELLS)),
        survival_chart(SurvivalChartRequest(table_type="survival", cells=survival)),
    ):
        report = inspect_chart(
            plan=chart["plan"], sources={}, **draw_plan(chart["plan"]), width_mm=None, tiff_dpi=600
        )
        assert "text-outside-page" not in {item.code for item in report.findings}
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        path = f"/api/v1/projects/{project(client)}/research/table/chart/preflight"
        crowded = client.post(path, json={"cells": many})
        assert crowded.status_code == 200, crowded.text
        assert "text-outside-page" not in {item["code"] for item in crowded.json()["findings"]}
        assert (
            client.post(path, json={"cells": survival, "tableType": "survival"}).json()[
                "unavailablePanels"
            ]
            == []
        )


@pytest.mark.parametrize("beside", [1, 2, 0])
@pytest.mark.parametrize(
    ("locale", "outcomes", "count"),
    [
        (
            "en",
            ["Complete response", "Partial response", "Stable disease", "Progressive disease"],
            15,
        ),
        ("en", ["a", "b", "c"], 104),
        ("zh", ["肿瘤完全缓解且未见复发", "肿瘤部分缓解且病情稳定", "疾病进展"], 15),
    ],
)
def test_counts_and_outcome_names_are_drawn_whole(
    monkeypatch: pytest.MonkeyPatch, locale: str, outcomes: list[str], count: int, beside: int
) -> None:
    names = ["Control", "Low dose", "High dose"][: 3 if len(outcomes) == 3 else 2]
    cells = [["Outcome", *names], *([name, *[str(count)] * len(names)] for name in outcomes)]
    request = CountChartRequest.model_validate({"cells": cells, "locale": locale})
    original = Figure.savefig
    checked: list[int] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not checked:
            self.draw_without_rendering()
            renderer = self.canvas.get_renderer()
            ax = self.axes[-1]
            counts = [t for t in ax.texts if (t.get_gid() or "").startswith("count-label-")]
            whole = " / ".join([str(count)] * len(outcomes))
            assert [t.get_text().replace("\n", " ") for t in counts] == [whole] * len(names)
            assert not any(t.get_clip_on() for t in counts)
            boxes = [t.get_window_extent(renderer) for t in (*counts, ax.title)]
            # Three in a row are 48 mm high; what passes the top there is reported before export.
            top = self.bbox.height if beside < 2 else math.inf
            for i, box in enumerate(boxes):
                assert box.x0 >= 0 and box.x1 <= self.bbox.width and box.y1 <= top
                assert not any(box.overlaps(other) for other in boxes[i + 1 :])
            legend = ax.get_legend()
            frame = legend.get_window_extent(renderer)
            left = self.axes[-2].bbox.x1 if beside else 0
            assert frame.x0 >= left and frame.x1 <= self.bbox.width and frame.y0 >= 0
            shown = ["".join(t.get_text().split()) for t in legend.get_texts()]
            assert shown == ["".join(name.split()) for name in outcomes]
            checked.append(len(counts))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    if beside:
        sources = [*[measured(groups(["Control", "Drug"]))] * beside, count_source(request)]
        _, drawn = board(sources, canvas={"sizePreset": "journal_183"})
        assert "category-text-overlap" not in drawn["codes"]
        assert beside == 2 or "text-outside-page" not in drawn["codes"]
    else:
        draw_plan(count_chart(request)["plan"])
    assert checked == [len(names)]


def test_a_tall_legend_leaves_the_neighbours_axis_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = [["Outcome", "A", "B"], *([f"A longer outcome name {k}", "12", "15"] for k in range(6))]
    original = Figure.savefig
    overlapping: list[bool] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not overlapping:
            self.draw_without_rendering()
            renderer = self.canvas.get_renderer()
            shown = [t for t in self.axes[0].get_yticklabels() if t.get_visible() and t.get_text()]
            # Two labels may touch by their empty ascent, as on every thinned axis.
            middles = sorted((b.y0 + b.y1) / 2 for b in (t.get_window_extent() for t in shown))
            line = renderer.points_to_pixels(shown[0].get_fontsize())
            overlapping.append(
                len(shown) < 2 or any(b - a < line for a, b in itertools.pairwise(middles))
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    sources = [
        measured(groups(["Control", "Drug"])),
        count_source(CountChartRequest(cells=cells)),
    ]
    board(sources, canvas={"sizePreset": "journal_183"})
    assert overlapping == [False]


def test_preflight_reports_counts_that_run_together() -> None:
    names = [f"G{i}" for i in range(12)]
    cells = [["Outcome", *names], *([f"out {k}", *["111"] * 12] for k in range(5))]
    source = count_source(CountChartRequest(cells=cells))
    _, drawn = board([source, source, source], canvas={"sizePreset": "journal_183"})
    assert "category-text-overlap" in drawn["codes"]


@pytest.mark.parametrize("beside", [False, True])
def test_the_legend_stays_below_long_group_names(
    monkeypatch: pytest.MonkeyPatch, beside: bool
) -> None:
    names = [f"Very long group name {i}" for i in range(5 if beside else 12)]
    cells = [["Outcome", *names], ["Alive", *["3"] * len(names)], ["Dead", *["4"] * len(names)]]
    request = CountChartRequest(cells=cells)
    original = Figure.savefig
    checked: list[bool] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not checked:
            self.draw_without_rendering()
            renderer = self.canvas.get_renderer()
            ax = self.axes[-1]
            legend = ax.get_legend().get_window_extent(renderer)
            names = [*ax.get_xticklabels(), ax.xaxis.label, *self.texts]
            footers = [text for text in ax.texts if text.get_text().startswith("Input rows=")]
            boxes = [text.get_window_extent(renderer) for text in (*names, *footers)]
            checked.append(any(legend.overlaps(box) for box in boxes) or legend.y0 < 0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    if beside:
        sources = [measured(groups(["Control", "Drug"])), count_source(request)]
        board(sources, canvas={"sizePreset": "journal_183"}, provenanceOnFigure=True)
    else:
        draw_plan(count_chart(request)["plan"])
    assert checked == [False]
