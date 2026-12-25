"""Results LabViz 2.6 stored keep their numbers, their look and their plan hashes.

The fixture holds what 2.6 computed and the hashes of what it drew: from label order, with the
colours each name was given, and without a list of chosen styles. Nothing in the results says so,
so later defaults must never be read into them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from labviz_api.figure_spec import FigureSpec
from labviz_api.render_plan import build_research_plan
from labviz_api.reproduce import random_dunnett
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_figure_render import render_board
from labviz_api.research_figure_sources import scientific_source
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

FIXTURES = Path(__file__).resolve().parents[2] / "contracts/fixtures"
STORED: dict[str, dict[str, Any]] = json.loads(
    (FIXTURES / "v26/stored-results.json").read_text(encoding="utf-8")
)["results"]
FIGURE = FigureSpec.model_validate(
    {
        "schemaVersion": 2,
        "panels": [{"id": "p1", "label": "A", "layers": [{"kind": "chart", "chartId": "c"}]}],
    }
)


def recompute(entry: dict[str, Any]) -> dict[str, Any]:
    (path,) = (FIXTURES / "v25").glob(f"{entry['data']}_*.csv")
    prepared = prepare(
        parse_sources("frozen", [(path.name, path.read_bytes())]),
        PreparationPlan.model_validate({"mapping": entry["mapping"]}),
    )
    return compute_chart(prepared, ScientificChartSpec.model_validate(entry["spec"]))


def same(stored: Any, computed: Any, at: str = "result") -> None:
    """Equal but for the digests and the last digits, which processors and SciPy builds round."""
    if isinstance(stored, dict):
        assert stored.keys() == computed.keys(), at
        for key in stored.keys() - {"resultSha256"}:
            same(stored[key], computed[key], f"{at}.{key}")
    elif isinstance(stored, list):
        assert len(stored) == len(computed), at
        for index, (was, now) in enumerate(zip(stored, computed, strict=True)):
            same(was, now, f"{at}[{index}]")
    elif isinstance(stored, float):
        assert computed == pytest.approx(stored, rel=1e-6, abs=1e-9), at
    else:
        assert computed == stored, at


@pytest.mark.parametrize("name", STORED)
def test_a_stored_result_is_drawn_as_it_was(name: str) -> None:
    entry = copy.deepcopy(STORED[name])
    assert build_research_plan(entry["result"])["planHash"] == entry["planHash"]
    source = scientific_source(entry["result"], "r" * 32)
    artifacts, _ = render_board([source], FIGURE, layers=[[source]])
    assert json.loads(artifacts["plan:A"])["planHash"] == entry["figurePlanHash"]


# Pooled curves are no longer tested against each other; what was stored of that stays as it is.
@pytest.mark.parametrize("name", [name for name in STORED if name != "pooled EC50"])
def test_a_recipe_of_2_6_still_gives_its_result(name: str) -> None:
    stored, computed = STORED[name]["result"], json.loads(json.dumps(recompute(STORED[name])))
    # Dunnett's p-values and intervals were integrated at random; the first must still be near.
    assert (random_dunnett(stored, computed) is not None) == (name == "default control")
    same(stored, computed)


def test_the_fixture_holds_results_without_chosen_styles() -> None:
    assert "categoryStyleOverrides" not in STORED["default control"]["result"]
    assert "categoryStyleOverrides" in STORED["every pair"]["result"]
