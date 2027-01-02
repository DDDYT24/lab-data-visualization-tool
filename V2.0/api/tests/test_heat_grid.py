"""The heat map: its cells against R, what it draws and states, and what it refuses."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from openpyxl import load_workbook
from test_figure_layout import figure
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_charts import prepared_csv
from test_research_outputs import preview_output, save_chart

from labviz_api.engine.layers.heat_grid import rows_of as rows_of_table
from labviz_api.main import create_app
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import RenderPlan, build_research_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_outputs import chart_caption

KEY = Path(__file__).parent / "fixtures/answer_keys/heat_grid.json"
FIXTURE = Path(__file__).resolve().parents[2] / "contracts/fixtures/v29-heat-grid-plan.json"
CASES: list[dict[str, Any]] = json.loads(KEY.read_text(encoding="utf-8"))["cases"]
Rows = list[tuple[float, str, str]]


def chart(rows: Rows, show: str = "mean", **spec: Any) -> dict[str, Any]:
    prepared = prepared_csv(
        "\n".join(["v,g,f", *(f"{v!r},{g},{f}" for v, g, f in rows)]), group="g", factorB="f"
    )
    chosen = {"kind": "heat_grid", "locale": "en", "heat": {"show": show}, **spec}
    return compute_chart(
        prepared, new_chart_spec(prepared, ScientificChartSpec.model_validate(chosen))
    )


def rows_of(case: dict[str, Any]) -> Rows:
    return list(zip(map(float, case["value"]), case["column"], case["row"], strict=True))


def marks(result: dict[str, Any], **options: Any) -> dict[str, dict[str, Any]]:
    plan = build_research_plan(result, **options)
    RenderPlan.model_validate_json(json.dumps(plan))
    return {mark["id"]: mark for mark in plan["panels"][0]["marks"]}


@pytest.mark.parametrize("case", CASES, ids=[case["case"] for case in CASES])
def test_the_cells_are_those_of_r(case: dict[str, Any]) -> None:
    result = chart(rows_of(case), case["show"])
    heat = result["heat"]
    assert heat["columns"] == case["columns"]
    assert heat["rows"] == (case["rows"] if case["show"] == "mean" else case["columns"])
    for ours, theirs in zip(heat["values"], case["cells"], strict=True):
        assert ours == [
            None if cell is None else pytest.approx(cell, rel=1e-9, abs=1e-12) for cell in theirs
        ]
    assert marks(result)["cells"]["values"] == heat["values"]


def test_the_plan_is_the_one_that_the_preview_is_tested_with() -> None:
    assert build_research_plan(chart(rows_of(CASES[1]))) == json.loads(FIXTURE.read_text("utf-8"))


def test_the_rows_follow_the_table_unless_an_order_is_chosen() -> None:
    # The first group lacks the level that comes second in the table.
    rows = [(1.0, "b", "z"), (2.0, "a", "m"), (3.0, "b", "k"), (4.0, "a", "z")]
    assert chart(rows)["heat"]["rows"] == ["z", "m", "k"]
    assert chart(rows, levelOrder=["k", "gone"])["heat"]["rows"] == ["k", "z", "m"]
    assert chart(rows, levelOrder="natural")["heat"]["rows"] == ["k", "m", "z"]
    y = build_research_plan(chart(rows))["panels"][0]["axes"]["y"]
    assert (y["domain"], [tick["label"] for tick in y["ticks"]]) == ([2.5, -0.5], ["z", "m", "k"])


def test_a_cell_without_a_value_is_crossed_out_and_told() -> None:
    result = chart([(1.0, "a", "x"), (2.0, "a", "y"), (3.0, "b", "x")])
    assert result["heat"]["values"] == [[1.0, 3.0], [2.0, None]]
    drawn = marks(result)
    assert drawn["cells"]["values"][1][1] is None
    centre = [(a + b) / 2 for a, b in zip(drawn["gaps"]["x0"], drawn["gaps"]["x1"], strict=True)]
    assert centre == [1.0, 1.0]
    assert (
        build_research_plan(result)["disclosures"][0]
        == "Each cell is one value; crossed cells have no value"
    )
    assert "gaps" not in marks(chart([(1.0, "a", "x"), (2.0, "b", "x")]))


def test_no_correlation_is_given_for_two_pairs_or_a_group_that_does_not_vary() -> None:
    flat = [(5.0, "flat", str(i)) for i in range(4)]
    rising = [(float(i), "a", str(i)) for i in range(4)]
    short = [(float(i * i), "short", str(i)) for i in range(2)]
    heat = chart([*rising, *flat, *short], "pearson")["heat"]
    assert heat["values"] == [[1.0, None, None], [None, None, None], [None, None, None]]
    assert heat["n"] == [[4, 4, 2], [4, 4, 2], [2, 2, 2]]


@pytest.mark.parametrize(
    ("values", "domain", "middle"),
    [
        ((-1.0, 4.0), [-4.0, 4.0], True),
        ((2.0, 4.0), [2.0, 4.0], False),
        ((0.0, 4.0), [0.0, 4.0], False),
        ((5.0, 5.0), [4.5, 5.5], False),
        ((0.0, 0.0), [-1.0, 1.0], False),
    ],
)
def test_the_colours_turn_at_zero_only_where_values_lie_on_both_sides(
    values: tuple[float, float], domain: list[float], middle: bool
) -> None:
    cells = marks(chart([(values[0], "a", "x"), (values[1], "b", "x")]))["cells"]
    assert cells["colorDomain"] == domain
    assert ("#dddddd" in cells["palette"]) is middle


def test_the_values_stand_in_the_cells_of_a_small_new_heat_map() -> None:
    rows = [(0.0, "a", "x"), (-1.234, "a", "y"), (40.0, "b", "x")]
    result = chart(rows)
    panel = build_research_plan(result)["panels"][0]
    # Three digits of the largest, all with the same decimals; the empty cell has its cross only.
    assert [(note["x"], note["y"], note["text"]) for note in panel["notes"]] == [
        (0.0, 0.0, "0.0"),
        (1.0, 0.0, "40.0"),
        (0.0, 1.0, "−1.2"),
    ]
    # Pale grey in the middle of the colours, dark red at their end.
    assert [note.get("tone") for note in panel["notes"]] == [None, "light", None]
    assert marks(result)["cells"]["colorTitle"] == "v"
    related = chart([(float(i * i % 7), g, str(i)) for i in range(5) for g in "ab"], "pearson")
    texts = [note["text"] for note in build_research_plan(related)["panels"][0]["notes"]]
    assert texts == ["1.00"] * 4
    # One saved before has none, and neither has one that is too fine for them.
    result["spec"].pop("notes")
    assert "notes" not in build_research_plan(result)["panels"][0]
    for fine in (
        [(float(i), "a", f"g{i}") for i in range(21)],
        [(float(i), f"s{i}", "g") for i in range(25)],
    ):
        assert "notes" not in build_research_plan(chart(fine))["panels"][0]


@pytest.mark.parametrize("grayscale", [False, True])
def test_the_letters_stand_out_from_every_colour_of_a_cell(grayscale: bool) -> None:
    def luminance(color: Any) -> float:
        parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color]
        return float(sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), parts, strict=True)))

    for values in ([float(i) for i in range(1, 21)], [float(i - 10) for i in range(20)]):
        result = chart([(v, "a", f"g{i}") for i, v in enumerate(values)])
        plan = build_research_plan(result, use_grayscale=grayscale)
        cells, notes = plan["panels"][0]["marks"][0], plan["panels"][0]["notes"]
        low, high = cells["colorDomain"]
        colours = LinearSegmentedColormap.from_list("cells", cells["palette"], N=1024)
        for value, note in zip(values, notes, strict=True):
            ground = luminance(colours((value - low) / (high - low))[:3])
            letters = luminance(to_rgb("#ffffff" if note.get("tone") else "#20252D"))
            dark, light = sorted((ground, letters))
            assert (light + 0.05) / (dark + 0.05) >= 3.9


def test_what_a_heat_map_refuses() -> None:
    one = [(1.0, "a", str(i)) for i in range(3)]
    with pytest.raises(PreparationError) as refused:
        chart(one, "pearson")
    assert refused.value.code == "heat-one-group"
    many = [(float(i), "a", f"g{i}") for i in range(101)]
    with pytest.raises(PreparationError) as refused:
        chart(many)
    assert refused.value.code == "chart-many-levels"
    # The rows of a correlation are not drawn, so there may be any number of them.
    other = [(float(-i), "b", f"g{i}") for i in range(101)]
    assert chart([*many, *other], "spearman")["heat"]["values"][0][1] == pytest.approx(-1)
    prepared = prepared_csv("v,g\n1,a\n2,b", group="g")
    with pytest.raises(PreparationError) as refused:
        compute_chart(prepared, ScientificChartSpec(kind="heat_grid"))
    assert refused.value.code == "chart-missing-factor"


def test_other_kinds_and_older_specs_have_no_heat_field() -> None:
    assert "heat" not in ScientificChartSpec(kind="violin").model_dump(by_alias=True)
    with pytest.raises(ValueError, match="does not apply"):
        ScientificChartSpec.model_validate({"kind": "violin", "heat": {"show": "mean"}})


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize("show", ["mean", "pearson"])
def test_it_is_drawn_and_described(show: str, locale: str) -> None:
    result = chart(rows_of(CASES[1 if show == "mean" else 5]), show, locale=locale)
    drawn = draw_plan(build_research_plan(result), formats=("png", "svg", "pdf"))
    assert all(drawn.values())
    said = "每格为" if locale == "zh" else "Each cell is"
    assert said in chart_caption(scientific_source(result, "r"), locale)
    assert marks(result, use_grayscale=True)["cells"]["palette"] == ["#ffffff", "#000000"]


def test_a_figure_and_its_output_carry_the_cells(tmp_path: Path) -> None:
    rows = ["value,group,gene"]
    rows += [f"{(i * 7 + j * 3) % 11 - 5},S{j},G{i}" for i in range(6) for j in range(3) if i + j]
    mapping = {"value": "value", "group": "group", "factorB": "gene"}
    specs: list[dict[str, Any]] = [
        {"kind": "heat_grid"},
        {"kind": "heat_grid", "heat": {"show": "spearman"}},
        {"kind": "frequency"},
    ]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        revision = applied(client, identifier, "\n".join(rows).encode(), {"mapping": mapping})
        charts = [save_chart(client, base, revision, spec) for spec in specs]
        assert charts[0]["heat"] == {"rows": [f"G{i}" for i in (0, 1, 2, 3, 4, 5)], "gaps": 1}
        spec = figure([one["id"] for one in charts], "ABC", layout={"rows": 1, "cols": 3})
        response = client.post(base + "/figure-boards", json=spec)
        assert response.status_code == 200, response.text
        board = response.json()["id"]
        plans = [
            client.get(base + f"/figure-boards/{board}/plans/{label}").json()["panels"][0]
            for label in "ABC"
        ]
        # The lines of the figure stay off the cells.
        assert [plan["axes"]["y"]["grid"] for plan in plans] == [False, False, True]
        output = preview_output(client, base, board)
        saved = client.post(
            base + "/outputs",
            json={"token": output["token"], "notes": output["notes"], "reviewedIncludedData": True},
        )
        assert saved.status_code == 200, saved.text
        download = client.get(base + f"/outputs/{saved.json()['id']}/download")
    assert "Spearman" in output["notes"]["methodsEn"]
    assert "Each cell is one value; crossed cells have no value" in output["notes"]["methodsEn"]
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        book = load_workbook(io.BytesIO(archive.read("Source Data.xlsx")), read_only=True)
    sheet = [list(row) for row in book["A"].iter_rows(values_only=True)]
    assert sheet[1].index("factorB") > 0
    assert sheet[2][sheet[1].index("factorB")] == "G0"
    head = next(row for row in sheet if "markId" in row)
    told = [dict(zip(head, row, strict=False)) for row in sheet if "mesh" in row]
    cells = {(cell["x"], cell["y"]): cell.get("value") for cell in told}
    assert len(cells) == 18
    assert (cells["S0", "G0"], cells["S1", "G0"], cells["S2", "G5"]) == (None, -2, 3)


def repeated(lines: list[str], show: str = "mean", **spec: Any) -> str:
    prepared = prepared_csv(
        "\n".join(["v,g,f,u,r", *lines]),
        group="g",
        factorB="f",
        sample="u",
        experimentalUnit="u",
        technicalRepeat="r",
    )
    chosen = {"kind": "heat_grid", "locale": "en", "heat": {"show": show}, **spec}
    result = compute_chart(
        prepared, new_chart_spec(prepared, ScientificChartSpec.model_validate(chosen))
    )
    return str(build_research_plan(result)["disclosures"][-1])


def test_a_mean_of_repeats_is_not_called_one_value() -> None:
    cells = [(g, f) for g in "ab" for f in "xyz"]
    lines = [f"{i + r},{g},{f},u{i},{r}" for i, (g, f) in enumerate(cells) for r in (1, 2, 3)]
    averaged = "repeated readings of a unit are averaged first"
    assert repeated(lines) == f"Each cell is a mean (n = 1); {averaged}"
    assert repeated(lines, summaryUnit="observation") == "Each cell is a mean (n = 3)"
    assert repeated(lines, "pearson").endswith("; the readings of a cell are averaged first")
    assert repeated([line for line in lines if line.endswith("1")]) == "Each cell is one value"


def test_a_column_beside_itself_is_no_pair() -> None:
    a = [(float(i), "a", f"r{i}") for i in range(20)]
    b = [(float(i * i), "b", f"r{i}") for i in range(15, 30)]
    said = build_research_plan(chart([*a, *b], "pearson"))["disclosures"][-1]
    assert said.endswith("(n = 5)")


def test_equal_columns_correlate_as_1_whatever_the_processor() -> None:
    rows = [(0.1 * i * i, group, f"r{i}") for i in range(9) for group in "ab"]
    assert chart(rows, "pearson")["heat"]["values"] == [[1.0, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize("size", [1e-200, 1e-160, 1.0, 1e150, 1e200])
def test_a_correlation_does_not_depend_on_the_size_of_the_values(size: float) -> None:
    columns = {"a": [1.0, 2.0, 4.0, 3.0], "b": [2.0, 1.0, 5.0, 4.0]}
    rows = [(v * size, g, f"r{i}") for g, values in columns.items() for i, v in enumerate(values)]
    # R: cor(c(1, 2, 4, 3), c(2, 1, 5, 4))
    assert chart(rows, "pearson")["heat"]["values"][0][1] == pytest.approx(0.8485281374, rel=1e-9)


def test_the_rows_of_a_second_file_follow_those_of_the_first() -> None:
    def item(source: str, row: int, level: str) -> dict[str, Any]:
        return {"factorB": level, "lineage": [{"sourceId": source, "row": row}]}

    groups: dict[str | None, list[dict[str, Any]]] = {
        "a": [item("1", 2, "r1"), item("1", 3, "r2"), item("2", 2, "r3"), item("2", 3, "r4")],
        "b": [item("1", 4, "late")],
    }
    assert rows_of_table(groups, None) == ["r1", "r2", "late", "r3", "r4"]
