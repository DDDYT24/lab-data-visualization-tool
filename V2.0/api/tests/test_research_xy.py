from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_research_reuse import preview

from labviz_api.engine.stats.methods import association
from labviz_api.figure_spec import FigurePanel, FigureSpec
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, result_fingerprint
from labviz_api.research_figure_render import adjusted, render_board

CSV = "s,g,x,v\na,B,10,7\nb,B,10,9\nc,B,2,2\nd,B,2,4\ne,A,10,4\nf,A,10,8\ng,A,2,1\nh,A,2,3\n"
MAPPING = {"sample": "s", "experimentalUnit": "s", "group": "g", "x": "x"}
PEARSON = {"method": "pearson", "groups": ["A"]}
VARIANTS: dict[str, dict[str, Any]] = {
    "xy-scatter": {},
    "xy-mean-error": {"summary": "mean_sd", "showPoints": False},
    "xy-regression": {"test": PEARSON},
}
FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v25-research-plans.json"


def chart(**options: Any) -> dict[str, Any]:
    return compute_chart(
        prepared_csv(CSV, **MAPPING), ScientificChartSpec.model_validate({"kind": "xy", **options})
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_xy_plan_fixture(variant: str) -> None:
    plan = build_research_plan(chart(**VARIANTS[variant]))
    assert RenderPlan.model_validate_json(json.dumps(plan)).plan_hash == plan["planHash"]
    assert json.loads(FIXTURE.read_text(encoding="utf-8"))[variant] == plan


def test_xy_pearson_plan_is_stable_for_one_ulp_p_value_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tail = 0.2155354594472639
    monkeypatch.setattr(association, "_tail", lambda *_: tail)
    plan = build_research_plan(chart(test=PEARSON))
    monkeypatch.setattr(association, "_tail", lambda *_: math.nextafter(tail, math.inf))
    assert build_research_plan(chart(test=PEARSON)) == plan


@pytest.mark.parametrize(
    ("method", "error"),
    [("mean_sd", 2**0.5), ("mean_sem", 1.0), ("mean_ci95", 12.7062047364)],
)
def test_xy_summaries_join_numeric_x_order_within_each_group(method: str, error: float) -> None:
    result = chart(summary=method, showPoints=False)
    groups = result["groups"]
    assert [g["label"] for g in groups] == ["A", "B"]
    assert [[(c["x"], c["summary"], c["summaryN"]) for c in g["xySummaries"]] for g in groups] == [
        [(2.0, 2.0, 2), (10.0, 6.0, 2)],
        [(2.0, 3.0, 2), (10.0, 8.0, 2)],
    ]
    assert groups[0]["xySummaries"][0]["interval"] == pytest.approx([2 - error, 2 + error])
    panel = build_research_plan(result)["panels"][0]
    assert panel["axes"]["x"]["scale"] == "linear"
    assert [(m["kind"], m["group"], m["x"]) for m in panel["marks"]] == [
        (kind, label, [2.0, 10.0]) for label in ("A", "B") for kind in ("polyline", "errorbar")
    ]


@pytest.mark.parametrize(
    ("data", "options", "code"),
    [
        (lambda: prepared_csv("v\n1\n2\n"), {}, "chart-xy-x-missing"),
        (lambda: prepared_csv("x,v\n1,1\n1,2\n", x="x"), {}, "chart-xy-x-distinct"),
        (lambda: prepared_csv(CSV, **MAPPING), {"showPoints": False}, "chart-xy-empty"),
        (lambda: prepared_csv(CSV, **MAPPING), {"summary": "median"}, "chart-xy-summary"),
    ],
)
def test_xy_refusals(data: Any, options: dict[str, Any], code: str) -> None:
    with pytest.raises(PreparationError) as caught:
        compute_chart(data(), ScientificChartSpec.model_validate({"kind": "xy", **options}))
    assert caught.value.code == code


def test_pearson_overlay_uses_saved_estimate_and_selected_input_observations() -> None:
    result = chart(test=PEARSON)
    assert all(p["x"] == p["observation"]["xValue"] for p in result["points"])
    analysis = result["analysis"]
    assert set(analysis["inputObservationIds"]) == {
        p["observation"]["id"] for p in result["points"] if p["observation"]["group"] == "A"
    }
    a = result["analysis"]["result"]["estimate"]
    original = build_research_plan(result)
    panel = original["panels"][0]
    line = next(mark for mark in panel["marks"] if mark["id"] == "xy-regression")
    assert line["x"] == [2.0, 10.0] and line["y"] == pytest.approx([2.0, 6.0])
    assert panel["notes"][0]["text"] == (
        f"Pearson r = {a['value']:.4g} (95% CI [{a['lower']:.4g}, {a['upper']:.4g}])"
    )
    a.update(value=0.25, lower=-0.2, upper=0.7)
    result["resultSha256"] = result_fingerprint(result)
    replanned = build_research_plan(result)
    assert replanned["source"]["resultSha256"] == result["resultSha256"]
    assert replanned["planHash"] != original["planHash"]
    assert replanned["panels"][0]["notes"][0]["text"] == "Pearson r = 0.25 (95% CI [-0.2, 0.7])"


def test_bound_pearson_text_stays_in_view_when_figure_axes_change() -> None:
    plan = build_research_plan(chart(test=PEARSON))
    panel = FigurePanel.model_validate(
        {
            "id": "panel",
            "label": "A",
            "layers": [{"kind": "chart", "chartId": "chart"}],
            "axes": {"x": {"scale": "log10", "domain": [3, 9]}, "y": {"domain": [2, 4]}},
            "annotations": [{"kind": "hline", "value": 3}],
        }
    )
    actual = adjusted(plan, panel)
    assert actual is not None
    text, reference = actual["panels"][0]["notes"]
    assert text["text"] == plan["panels"][0]["notes"][0]["text"]
    assert 3 < text["x"] < 9 and 2 < text["y"] < 4
    assert reference["kind"] == "hline"


@pytest.mark.parametrize("on_a_board", [False, True])
def test_a_result_wider_than_the_plot_breaks_inside_it(
    monkeypatch: pytest.MonkeyPatch, on_a_board: bool
) -> None:
    result = chart(test=PEARSON)
    expected = build_research_plan(result)["panels"][0]["notes"][0]["text"]
    original = Figure.savefig
    drawn: list[tuple[str, bool]] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not drawn:
            self.draw_without_rendering()
            renderer = self.canvas.get_renderer()
            for ax in self.axes:
                for text in ax.texts:
                    if text.get_text().startswith("Pearson"):
                        box, plot = text.get_window_extent(renderer), ax.bbox
                        inside = plot.x0 <= box.x0 and box.x1 <= plot.x1
                        drawn.append((text.get_text(), inside and box.y1 <= plot.y1))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    if on_a_board:
        spec = figure(["a", "b"], "AB", layout={"rows": 1, "cols": 2})
        spec["canvas"] = {"sizePreset": "journal_183"}
        source = {
            "revisionId": "revision",
            "kind": "xy",
            "title": "XY",
            "scientific": result,
            "rows": [point["observation"] for point in result["points"]],
            "marks": [],
            "sampled": False,
            "resultSha256": result["resultSha256"],
            "xSignature": ["numeric"],
            "ySignature": ["numeric"],
        }
        render_board([source, source], FigureSpec.model_validate(spec))
    else:
        draw_plan(build_research_plan(result))
    assert all(inside for _, inside in drawn) and len(drawn) == (2 if on_a_board else 1)
    for text, _ in drawn:
        assert text.replace("\n", " ") == expected and ("\n" in text) == on_a_board


def test_xy_template_round_trip_recomputes_overlay_on_remapped_data(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        key = project(client)
        base = f"/api/v1/projects/{key}/research"
        one_group = CSV.splitlines()
        initial = "\n".join([one_group[0], *(row for row in one_group[1:] if ",A," in row)])
        revision = applied(client, key, initial.encode(), {"mapping": {"value": "v", **MAPPING}})
        response = client.post(
            base + "/charts",
            json={
                "revisionId": revision,
                "spec": {
                    "kind": "xy",
                    "summary": "mean_sd",
                    "showPoints": False,
                    "test": {"method": "pearson"},
                },
            },
        )
        assert response.status_code == 200, response.text
        chart_id = response.json()["id"]
        saved_plan = client.get(base + f"/charts/{chart_id}/plan").json()
        board = client.post(base + "/figure-boards", json={"panelChartIds": [chart_id]})
        assert board.status_code == 200, board.text
        template = client.post(
            base + "/templates", json={"boardId": board.json()["id"], "name": "XY template"}
        )
        assert template.status_code == 200, template.text
        template_id = template.json()["id"]
        recipe = client.get(base + f"/templates/{template_id}").json()
        assert recipe["sources"][0]["plan"]["mapping"]["x"] == "x"
        recipe = recipe["charts"][0]
        assert recipe["chart"]["test"]["groups"] == []
        assert recipe["comparedGroups"] == ["A"]
        assert {name: recipe["chart"][name] for name in ("kind", "summary", "showPoints")} == {
            "kind": "xy",
            "summary": "mean_sd",
            "showPoints": False,
        }
        replacement = CSV.replace(",x,", ",dose,").replace("f,A,10,8", "f,A,10,12")
        check = preview(client, base, template_id, revision, replacement.encode(), {"x": "dose"})
        assert check["readyCount"] == 1 and check["figureReady"]
        created = client.post(
            base + "/template-apply", json={"token": check["token"], "expectedRevision": revision}
        )
        assert created.status_code == 200, created.text
        new_id = created.json()["chartIds"][0]
        new_plan = client.get(base + f"/charts/{new_id}/plan").json()
        assert new_plan["panels"][0]["axes"]["x"]["title"] == "dose"
        assert new_plan["panels"][0]["notes"] != saved_plan["panels"][0]["notes"]
        assert new_plan["source"]["resultSha256"] != saved_plan["source"]["resultSha256"]


def test_observations_without_a_group_are_one_more_curve() -> None:
    """The browser counts groups the same way before it offers the comparison of two curves."""
    rows = [f"{x},{v},{g}" for g in ("A", "") for x, v in ((1, 9), (2, 8), (4, 5), (8, 2), (16, 1))]
    result = compute_chart(
        prepared_csv("x,v,g\n" + "\n".join(rows) + "\n", x="x", group="g"),
        ScientificChartSpec(kind="xy"),
    )
    assert sorted(str(group["label"]) for group in result["groups"]) == ["A", "None"]
