from __future__ import annotations

import io
import json
import zipfile
from html import unescape
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from matplotlib.figure import Figure
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_research_reuse import preview, version_one
from test_research_tables import COLUMN, table
from test_research_tests import R09, R12, chart, r01, r12_by_reading, reference

from labviz_api.chart_notes import bracket_label
from labviz_api.figure_spec import (
    BoundBracket,
    BracketNote,
    FigureBoardSpec,
    FigureSpec,
    upgrade_board,
)
from labviz_api.main import create_app
from labviz_api.plan_notes import STAR_LEGEND, apply_notes, comparison
from labviz_api.plan_ticks import axis_position
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_figure_render import adjusted, render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_reuse import NewTable, preview_template, template_from_board
from labviz_api.research_store import ResearchStore
from labviz_api.workflow_template import StoredTemplate, WorkflowTemplate, upgrade_template


def bracket(**fields: Any) -> BoundBracket:
    return BoundBracket.model_validate(
        {
            "chartId": "chart",
            "method": "welch_t",
            "pair": ["Control", "Treated"],
            "labelStyle": "stars",
        }
        | fields
    )


@pytest.mark.parametrize(
    ("style", "expected", "floor"),
    [
        ("decimal", "0.0255", "< 0.0001"),
        ("compact", ".0255", "< .0001"),
        ("p", "p = 0.0255", "p < 0.0001"),
        ("stars", "*", "****"),
    ],
)
def test_format(style: str, expected: str, floor: str) -> None:
    assert bracket_label(0.02549, style) == expected
    assert bracket_label(0.00009999, style) == floor


@pytest.mark.parametrize(
    ("p", "label"),
    [
        (0.050001, "ns"),
        (0.05, "*"),
        (0.010001, "*"),
        (0.01, "**"),
        (0.001001, "**"),
        (0.001, "***"),
        (0.00010001, "***"),
        (0.0001, "****"),
        (0, "****"),
    ],
)
def test_star_boundaries(p: float, label: str) -> None:
    assert bracket_label(p, "stars") == label


@pytest.mark.parametrize("scale", ["linear", "log10", "symlog"])
def test_stack_above_data_and_interval(scale: Literal["linear", "log10", "symlog"]) -> None:
    result = chart(r01(), test={"method": "welch_t"}, summary="mean_ci95")
    plan = build_research_plan(result)
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    assert adjusted(plan, panel) is plan
    panel.axes.y.scale = scale
    panel.annotations = [bracket(), bracket(labelStyle="decimal"), bracket()]
    built = adjusted(plan, panel, {"chart": result})
    assert built is not None
    drawn = built["panels"][0]
    assert drawn["legendCaption"] == STAR_LEGEND
    first, second, third = drawn["notes"]
    assert first["x"] == [0, 1]
    assert first["foot"] > max(p["observation"]["value"] for p in result["points"])
    assert first["foot"] > max(g["interval"][1] for g in result["groups"])
    assert (
        first["y"]
        < second["foot"]
        < second["y"]
        < third["foot"]
        < third["y"]
        < drawn["axes"]["y"]["domain"][1]
    )
    heights = [axis_position(scale, n["y"]) for n in drawn["notes"]]
    assert heights[2] - heights[1] == pytest.approx(heights[1] - heights[0])
    panel.axes.y.domain = list(plan["panels"][0]["axes"]["y"]["domain"])
    with pytest.raises(PreparationError) as refused:
        adjusted(plan, panel, {"chart": result})
    assert refused.value.code == "annotation-outside"


@pytest.mark.parametrize(
    ("method", "follow"),
    [
        ("two_way_anova", "within_group"),
        ("repeated_anova", "per_time"),
        ("repeated_anova", "levels_first"),
        ("mixed_model", "per_time"),
        ("mixed_model", "levels_all"),
    ],
)
def test_factor_positions_and_adjusted_p(method: str, follow: str) -> None:
    data = (
        reference("R09_two_factor", R09)
        if follow == "within_group"
        else prepare(
            parse_sources("test", [("test.csv", r12_by_reading())]),
            PreparationPlan.model_validate(
                {"mapping": R12 | {"sample": "reading", "factorB": "time_min"}}
            ),
        )
    )
    result = chart(data, kind="factor_strip", test={"method": method, "comparisons": follow})
    row = result["analysis"]["result"]["comparisons"]["rows"][0]
    note = bracket(method=method, comparisonMethod=follow, pair=row["groups"], at=row["at"])
    xs, p = comparison(note, {"chart": result})
    cells = {(g["label"], c["label"]): c["position"] for g in result["groups"] for c in g["cells"]}
    keys = [(v, row["at"]) if follow == "per_time" else (row["at"], v) for v in row["groups"]]
    assert xs == sorted(cells[key] for key in keys)
    assert p == row["p"]
    plain = chart(data, test={"method": method, "comparisons": follow})
    with pytest.raises(PreparationError) as refused:
        comparison(note, {"chart": plain})
    assert refused.value.code == "bracket-unplaceable"


def test_refusals_distinguish_binding_analysis_method_and_pair() -> None:
    result = chart(r01(), test={"method": "welch_t"})
    reversed_pair = bracket(pair=["Treated", "Control"])
    assert comparison(reversed_pair, {"chart": result}) == comparison(bracket(), {"chart": result})
    directional = chart(r01(), test={"method": "welch_t", "alternative": "less"})
    for charts, note, code in [
        ({}, bracket(), "bracket-chart"),
        ({"chart": chart(r01())}, bracket(), "bracket-no-analysis"),
        # Also a template whose new data have readings missing: the ANOVA became a mixed model.
        ({"chart": result}, bracket(method="paired_t"), "bracket-method"),
        ({"chart": result}, bracket(pair=["Control", "Gone"]), "bracket-result-gone"),
        ({"chart": directional}, reversed_pair, "bracket-result-gone"),
    ]:
        with pytest.raises(PreparationError) as refused:
            comparison(note, charts)
        assert refused.value.code == code


def test_grouped_comparison_uses_its_adjusted_p_and_group_positions() -> None:
    data = reference(
        "R06_all_pairs",
        {"value": "value", "group": "treatment", "sample": "sample", "experimentalUnit": "sample"},
    )
    result = chart(data, test={"method": "one_way_anova", "comparisons": "tukey"})
    row = result["analysis"]["result"]["comparisons"]["rows"][0]
    note = bracket(method="one_way_anova", comparisonMethod="tukey", pair=row["groups"][::-1])
    by_group = {group["label"]: group["position"] for group in result["groups"]}
    assert comparison(note, {"chart": result}) == (
        sorted(by_group[group] for group in row["groups"]),
        row["p"],
    )
    note.comparison_method = "dunnett"
    with pytest.raises(PreparationError) as refused:
        comparison(note, {"chart": result})
    assert refused.value.code == "bracket-method"


def test_paired_result_is_bound_to_its_times_and_group() -> None:
    data = reference(
        "R03_paired",
        {
            "value": "value",
            "sample": "slice",
            "experimentalUnit": "slice",
            "pair": "slice",
            "time": "condition",
        },
    )
    result = chart(data, kind="paired", pairTimes=["Before", "After"], test={"method": "paired_t"})
    ends, p = comparison(bracket(method="paired_t", pair=["Before", "After"]), {"chart": result})
    assert ends == [0, 1] and p == result["analysis"]["result"]["p"]


def test_build_reads_replacement_result_and_preserves_free_text() -> None:
    panel = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"])).panels[0]
    original = chart(r01(), test={"method": "welch_t"})
    replacement = chart(
        prepared_csv(
            "g,v\nControl,0.5\nControl,1.4\nControl,3\nTreated,1\nTreated,1.8\nTreated,2.1\n",
            group="g",
        ),
        test={"method": "welch_t", "unit": "observation"},
    )
    base = build_research_plan(original)
    free = BracketNote(x=[0, 1], y=max(p["y"] for p in original["points"]), label="manual")
    panel.annotations = [free]
    assert adjusted(base, panel) == apply_notes(base, [[free.model_dump()]])

    panel.annotations = [free, bracket(labelStyle="decimal"), bracket()]
    before = adjusted(base, panel, {"chart": original})
    after = adjusted(build_research_plan(replacement), panel, {"chart": replacement})
    assert before is not None and after is not None
    first, new, stars = after["panels"][0]["notes"]
    assert first["label"] == "manual" and first["y"] == free.y
    assert new["label"] == bracket_label(replacement["analysis"]["result"]["p"], "decimal")
    assert new["label"] != before["panels"][0]["notes"][1]["label"]
    assert stars["label"] == "ns"
    figure = Figure()
    ax = figure.subplots()
    draw_plan(after, target_figure=figure, target_axis=ax)
    legend = ax.get_legend()
    assert legend is not None and legend.get_title().get_text() == STAR_LEGEND


def test_template_serializes_recipe_brackets_and_binds_new_chart_ids() -> None:
    value = {
        "name": "Comparison",
        "figure": {"panelChartIds": ["panel-0"]},
        "panels": [
            {
                "kind": "scientific",
                "expectedUnit": "V",
                "sourceColumns": ["group", "value"],
                "plan": {"mapping": {"group": "group", "value": "value"}},
                "chart": {"kind": "box_points", "summary": "median_iqr"},
            }
        ],
    }
    plain = WorkflowTemplate.model_validate(value)
    assert "boundBrackets" not in plain.model_dump()["panels"][0]
    assert isinstance(upgrade_template(plain).bind_figure(["new"]), FigureBoardSpec)

    plain.panels[0].bound_brackets = [bracket(chartId="panel-0")]
    restored = WorkflowTemplate.model_validate_json(plain.model_dump_json())
    assert restored == plain
    chart_spec = restored.panels[0].chart
    assert chart_spec is not None
    assert (chart_spec.kind, chart_spec.summary) == ("box_points", "median_iqr")
    bound = upgrade_template(restored).bind_figure(["new"])
    assert isinstance(bound, FigureSpec)
    assert bound.panels[0].annotations == [bracket(chartId="new")]
    assert restored.panels[0].bound_brackets == [bracket(chartId="panel-0")]


def test_template_preview_rebinds_renamed_groups_and_reports_a_gone_result() -> None:
    recipe = table("column", COLUMN)
    plan = PreparationPlan.model_validate(recipe["plan"])
    source = parse_sources("project", [("original.tsv", recipe["text"].encode())])
    original = chart(
        prepare(source, plan),
        kind="bar_points",
        summary="mean_sem",
        test={"method": "welch_t", "alternative": "less"},
    )
    figure = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart"]))
    figure.panels[0].annotations = [bracket()]
    store = MagicMock(spec=ResearchStore)
    connection = store.connect.return_value.__enter__.return_value
    connection.execute.return_value.fetchone.side_effect = [
        {"spec_json": figure.model_dump_json()},
        {"revision_id": "source", "packed_sha256": "digest"},
        {"png": "digest"},
    ]
    picture = io.BytesIO()
    Figure(figsize=(2, 1)).savefig(picture, format="png")
    store.artifacts = MagicMock()
    store.artifacts.read.return_value = picture.getvalue()
    store.read_revision.return_value = {"plan_json": plan.model_dump_json()}
    store.read_raw.return_value = source
    store.text.return_value = json.dumps(original)
    template = template_from_board(store, "project", "figure", "Comparison")
    (note,) = template.figure.panels[0].annotations
    assert isinstance(note, BoundBracket) and note.chart_id == "chart-0"

    raw = parse_sources("project", [("replacement.csv", b"Zulu,Treated\n1,1.2\n2,3\n3,4\n")])
    mapping = {"Control": "Zulu"}
    tables = [NewTable(raw, mapping)]
    check = preview_template(store, "project", template, tables, None)
    assert check["figureReady"], check
    payload = json.loads(connection.execute.call_args.args[1][3])
    rebound = StoredTemplate.model_validate(payload["template"]).figure.panels[0].annotations[0]
    assert isinstance(rebound, BoundBracket) and rebound.pair == ["Zulu", "Treated"]
    result = payload["ready"][0]["result"]
    assert result["analysis"]["parameters"]["groups"] == ["Zulu", "Treated"]
    assert result["analysis"]["result"]["p"] != original["analysis"]["result"]["p"]
    note.pair = ["Control", "Missing"]
    check = preview_template(store, "project", template, tables, None)
    assert not check["figureReady"] and check["figureRefusal"]["code"] == "bracket-result-gone"


def test_template_levels_follow_the_columns_they_were_made_from() -> None:
    template = WorkflowTemplate.model_validate(
        {
            "name": "Days",
            "figure": {"panelChartIds": ["panel-0"]},
            "panels": [
                {
                    "kind": "scientific",
                    "expectedUnit": "unspecified",
                    "sourceColumns": ["g", "Day 0", "Day 7", "Day 14"],
                    "plan": {
                        "mapping": {"group": "g", "value": "v", "factorB": "day"},
                        "steps": [
                            {
                                "kind": "wide_to_long",
                                "fields": ["Day 0", "Day 7", "Day 14"],
                                "nameField": "day",
                                "valueField": "v",
                            }
                        ],
                    },
                    "chart": {
                        "kind": "factor_strip",
                        "levelOrder": ["Day 7", "Day 0"],
                        "test": {
                            "method": "two_way_anova",
                            "comparisons": "within_group",
                            "unit": "observation",
                        },
                    },
                }
            ],
        }
    )
    template.panels[0].bound_brackets = [
        bracket(
            chartId="panel-0",
            method="two_way_anova",
            comparisonMethod="within_group",
            pair=["Day 7", "Day 0"],
            at="A",
        )
    ]
    source = b"g,Baseline,D7,Day 14\nA,1,3,5\nA,2,5,6\nA,3,4,9\nB,2,4,4\nB,3,3,6\nB,5,6,7\n"
    raw = parse_sources("project", [("replacement.csv", source)])
    store = MagicMock(spec=ResearchStore)
    connection = store.connect.return_value.__enter__.return_value
    mapping = {"Day 0": "Baseline", "Day 7": "D7"}
    check = preview_template(
        store, "project", upgrade_template(template), [NewTable(raw, mapping)], None
    )
    assert check["figureReady"], check
    payload = json.loads(connection.execute.call_args.args[1][3])
    result = payload["ready"][0]["result"]
    assert result["spec"]["levelOrder"] == ["D7", "Baseline"]
    assert result["factorLevels"] == ["D7", "Baseline", "Day 14"]
    (rebound,) = StoredTemplate.model_validate(payload["template"]).figure.panels[0].annotations
    assert isinstance(rebound, BoundBracket) and rebound.pair == ["D7", "Baseline"]


def test_shared_axis_preserves_bracket_spacing_in_the_frozen_plan() -> None:
    original = chart(r01(), test={"method": "welch_t"})
    wide = chart(prepared_csv("g,v\nControl,0.5\nControl,3\nTreated,1\nTreated,500\n", group="g"))
    figure = upgrade_board(FigureBoardSpec(panel_chart_ids=["chart", "wide"], axis_mode="shared_y"))
    figure.panels[0].annotations = [bracket(), bracket(), bracket()]
    sources = [scientific_source(original, "original"), scientific_source(wide, "wide")]
    artifacts, _ = render_board(sources, figure)
    first, second = [json.loads(artifacts[f"plan:{label}"])["panels"][0] for label in "AB"]
    low, high = first["axes"]["y"]["domain"]
    assert high > 500 and [low, high] == second["axes"]["y"]["domain"]
    notes = first["notes"]
    for lower, upper in zip(notes, notes[1:], strict=False):
        assert upper["foot"] > lower["y"]
        assert upper["y"] - lower["y"] == pytest.approx((high - low) * 0.04)
    assert STAR_LEGEND in unescape(artifacts["svg"].decode())


def test_reuse_recomputes_after_column_rename_and_refuses_missing_pair(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        recipe = table("column", COLUMN)
        revision = applied(
            client, identifier, recipe["text"].replace("\t", ",").encode(), recipe["plan"]
        )
        url = f"/api/v1/projects/{identifier}/research"
        result = client.post(
            url + "/charts",
            json={
                "revisionId": revision,
                "spec": {
                    "kind": "bar_points",
                    "summary": "mean_sem",
                    "test": {"method": "welch_t", "groups": ["Control", "Treated"]},
                },
            },
        )
        assert result.status_code == 200, result.text
        key = result.json()["id"]
        figure = upgrade_board(FigureBoardSpec(panel_chart_ids=[key]))
        figure.panels[0].annotations = [bracket(chartId=key, labelStyle="decimal")]
        board = client.post(url + "/figure-boards", json=figure.model_dump())
        assert board.status_code == 200, board.text
        boards = url + "/figure-boards/"
        original = client.get(boards + board.json()["id"] + "/plans/A").json()["panels"][0][
            "notes"
        ][0]
        template = client.post(
            url + "/templates", json={"boardId": board.json()["id"], "name": "Comparison"}
        )
        assert template.status_code == 200, template.text
        stored = version_one(client.get(url + f"/templates/{template.json()['id']}").json())
        assert stored["panels"][0]["boundBrackets"][0]["chartId"] == "panel-0"
        imported = client.post(url + "/templates/import", json=stored).json()["id"]
        replacement = b"Baseline,Treated\n1,1.2\n2,3\n3,4\n"
        mapped = {"Control": "Baseline"}
        check = preview(client, url, imported, revision, replacement, mapped)
        assert check["figureReady"], check
        saved = client.post(
            url + "/template-apply", json={"token": check["token"], "expectedRevision": revision}
        ).json()
        new_key = saved["chartIds"][0]
        panel = client.get(boards + saved["boardId"]).json()["spec"]["panels"][0]
        note = panel["annotations"][0]
        assert note["chartId"] == new_key != key and note["pair"] == ["Baseline", "Treated"]
        new_chart = client.get(url + "/charts/" + new_key).json()
        assert (
            new_chart["spec"]["summary"] == "mean_sem" and new_chart["spec"]["kind"] == "bar_points"
        )
        new_note = client.get(boards + saved["boardId"] + "/plans/A").json()["panels"][0]["notes"][
            0
        ]
        assert (
            new_note["label"]
            == bracket_label(new_chart["analysis"]["result"]["p"], "decimal")
            != original["label"]
        )
        stored["panels"][0]["boundBrackets"][0]["pair"][1] = "Missing"
        gone = client.post(url + "/templates/import", json=stored).json()["id"]
        blocked = preview(client, url, gone, saved["revisionId"], replacement, mapped)
        assert (
            not blocked["figureReady"] and blocked["figureRefusal"]["code"] == "bracket-result-gone"
        )


def test_duplicate_preserves_bound_bracket_for_export_save_and_reuse(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        recipe = table("column", COLUMN)
        revision = applied(
            client, identifier, recipe["text"].replace("\t", ",").encode(), recipe["plan"]
        )
        base = f"/api/v1/projects/{identifier}/research"
        chart_response = client.post(
            base + "/charts", json={"revisionId": revision, "spec": {"test": {"method": "welch_t"}}}
        )
        assert chart_response.status_code == 200, chart_response.text
        key = chart_response.json()["id"]
        figure = upgrade_board(FigureBoardSpec(panel_chart_ids=[key]))
        figure.panels[0].annotations = [bracket(chartId=key)]
        board = client.post(base + "/figure-boards", json=figure.model_dump())
        assert board.status_code == 200, board.text
        duplicate = client.post(f"/api/v1/projects/{identifier}/duplicate")
        assert duplicate.status_code == 200, duplicate.text
        copied_base = f"/api/v1/projects/{duplicate.json()['projectId']}/research"
        boards = copied_base + "/figure-boards"
        (copied,) = client.get(boards).json()["boards"]
        tiff = client.get(f"{boards}/{copied['id']}/artifact/tiff?dpi=300")
        assert tiff.status_code == 200, tiff.text
        panel = copied["spec"]["panels"][0]
        assert panel["annotations"][0]["chartId"] == panel["layers"][0]["chartId"] != key
        saved = client.post(boards, json=copied["spec"])
        assert saved.status_code == 200, saved.text
        template = client.post(
            copied_base + "/templates", json={"boardId": copied["id"], "name": "Comparison"}
        )
        assert template.status_code == 200, template.text
        outputs = copied_base + "/outputs"
        check = client.post(outputs + "/preview?dpi=300", json={"boardId": copied["id"]})
        assert check.status_code == 200, check.text
        draft = check.json()
        output = client.post(
            outputs,
            json={"token": draft["token"], "notes": draft["notes"], "reviewedIncludedData": True},
        )
        assert output.status_code == 200, output.text
        download = client.get(f"{outputs}/{output.json()['id']}/download")
        assert download.status_code == 200
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            assert archive.read("figure.tiff") == tiff.content
