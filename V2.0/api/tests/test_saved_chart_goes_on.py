"""A saved chart that is changed stays itself: what its version left open keeps its old meaning."""

from __future__ import annotations

from typing import Any

import pytest
from test_group_order import GROUPS, TUMOUR, drawn, prepared, tumour

from labviz_api.render_plan import build_research_plan
from labviz_api.research_chart_store import result_view
from labviz_api.research_charts import ScientificChartSpec, compute_chart, new_chart_spec

DATA = prepared(tumour(), TUMOUR)
RED = {"group": "Drug 1", "color": "#c00000", "marker": "s"}
#: What the workspace sends for the fields a chart saved before 2.7 has not.
AS_BEFORE = dict.fromkeys(
    (
        "groupOrder",
        "levelOrder",
        "palette",
        "valueTitle",
        "errorLabel",
        "jitterMethod",
        "marks",
        "countLabels",
        "wording",
        "notes",
    )
)


def saved(**spec: Any) -> dict[str, Any]:
    """A chart as V2.5 computed it: nothing is filled in."""
    return compute_chart(DATA, ScientificChartSpec.model_validate(spec))


def gone_on_from(result: dict[str, Any], **changes: Any) -> dict[str, Any]:
    view = result_view(result)
    spec = {**view["spec"], "categoryStyles": view["chosenStyles"], **AS_BEFORE, **changes}
    return compute_chart(DATA, new_chart_spec(DATA, ScientificChartSpec.model_validate(spec)))


@pytest.mark.parametrize("kind", ["grouped_strip", "bar_points", "box_points", "violin"])
@pytest.mark.parametrize("styles", [[], [RED]])
def test_another_title_changes_only_the_title(kind: str, styles: list[dict[str, Any]]) -> None:
    before = saved(kind=kind, summary="median_iqr", categoryStyles=styles)
    after = gone_on_from(before, title="Tumour volume")
    old, new = (build_research_plan(result)["panels"][0] for result in (before, after))
    assert new.pop("title") == "Tumour volume" != old.pop("title")
    assert new == old
    assert drawn(after) == sorted(GROUPS)
    # Nothing of today is written into it.
    assert {key: value for key, value in after["spec"].items() if key != "title"} == {
        key: value for key, value in before["spec"].items() if key != "title"
    }


def test_only_chosen_styles_are_named_as_chosen() -> None:
    chart = saved(kind="grouped_strip", categoryStyles=[RED])
    assert len(chart["spec"]["categoryStyles"]) == len(GROUPS)
    assert result_view(chart)["chosenStyles"] == [RED]


def test_ordering_the_groups_of_an_old_chart_turns_no_difference_around() -> None:
    test = {"method": "one_way_anova", "unit": "experimental_unit", "comparisons": "tukey"}
    before = saved(kind="grouped_strip", test=test)
    order = [group["label"] for group in before["groups"]]
    after = gone_on_from(before, groupOrder=GROUPS, comparisonOrder=order)

    def rows(result: dict[str, Any]) -> dict[tuple[str, ...], float]:
        found = result["analysis"]["result"]["comparisons"]["rows"]
        return {tuple(row["groups"]): row["estimate"] for row in found}

    assert drawn(after) == GROUPS
    assert rows(after) == rows(before)


def y_title(data: dict[str, Any], name: str | None) -> str:
    spec = ScientificChartSpec.model_validate({"valueTitle": name})
    plan = build_research_plan(compute_chart(data, new_chart_spec(data, spec)))
    title: str = plan["panels"][0]["axes"]["y"]["title"]
    return title


def test_the_measurement_is_named_with_its_unit() -> None:
    unit = prepared(tumour(), {**TUMOUR, "defaultUnit": "mm³"})
    assert y_title(DATA, "Tumour volume") == "Tumour volume"
    assert y_title(unit, "Tumour volume") == "Tumour volume (mm³)"
    assert y_title(unit, None) == y_title(unit, "") == "mm³"
