"""Dates as X: read as written, never guessed, ticked at places of the calendar."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pytest

from labviz_api.dates import date_domain, date_labels, date_text, date_ticks, read_date
from labviz_api.plan_axes import apply_axis_controls
from labviz_api.refusals import PreparationError
from labviz_api.render_plan import build_research_plan
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_outputs import PLOT_COLUMNS, plot_rows
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare
from labviz_api.research_tables import TableRequest, read_pasted
from labviz_api.research_trace import traced
from labviz_api.result_difference import result_facts
from labviz_api.table_changes import plain
from labviz_api.workbook_files import cell_text


def days(text: str) -> float:
    return float(date.fromisoformat(text).toordinal() - date(1970, 1, 1).toordinal())


@pytest.mark.parametrize(
    ("text", "value"),
    [
        *((text, days("2026-03-04")) for text in ("2026-03-04", "2026/3/4", "2026.3.4")),
        *((text, days("2026-03-04")) for text in ("2026年3月4日", "4/3/2026", " 04.03.2026 ")),
        *((text, days("2026-03-01")) for text in ("2026-03", "2026/3", "2026年3月")),
        ("2024-02-29", days("2024-02-29")),
        ("1900-01-01", days("1900-01-01")),
        # This hour does not exist in Europe, and is read as it stands.
        ("2026-03-29T02:30:00", days("2026-03-29") + 2.5 / 24),
        ("2026-03-04 14:05", days("2026-03-04") + (14 * 60 + 5) / 1440),
        *((text, None) for text in ("2023-02-29", "1900-02-29", "2026-13-01", "2026-04-31")),
        *((text, None) for text in ("14:05", "2026", "2026.3", "3/4/26", "2026-03-04 24:00", "NA")),
        *((text, None) for text in ("2026-03/04", "2026-03-04T14:05Z", "0000-01-01", "1 2 2026")),
    ],
)
def test_a_date_is_read_as_it_is_written(text: str, value: float | None) -> None:
    assert read_date(text, "dmy") == value


@pytest.mark.parametrize(
    ("cell", "text"),
    [
        (datetime(2026, 3, 4), "2026-03-04"),
        (datetime(2026, 3, 4, 14, 5), "2026-03-04 14:05"),
        (datetime(2026, 3, 4, 14, 5, 9, 400000), "2026-03-04 14:05:09.4"),
    ],
)
def test_a_date_of_a_workbook_is_read(cell: datetime, text: str) -> None:
    value = read_date(cell_text(cell))
    assert value is not None and date_text(value) == text


def test_a_date_is_written_back() -> None:
    for text in ("2026-03-04", "1899-12-31", "2026-12-31 23:59", "2026-03-04 14:05:09.25"):
        assert date_text(read_date(text) or 0) == text
    assert date_text(read_date("2026-12-31 23:59:59.9999") or 0) == "2027-01-01"


@pytest.mark.parametrize(
    ("first", "last", "labels"),
    [
        (
            "2026-03-04",
            "2026-03-04",
            "2026-03-02 | 2026-03-03 | 2026-03-04 | 2026-03-05 | 2026-03-06",
        ),
        (
            "2026-03-04 08:00",
            "2026-03-04 16:30",
            "2026-03-04 08:00 | 10:00 | 12:00 | 14:00 | 16:00",
        ),
        (
            "2026-12-31 08:00",
            "2027-01-01 14:00",
            "2026-12-31 12:00 | 18:00 | 2027-01-01 | 06:00 | 12:00",
        ),
        # Mondays.
        ("2026-01-01", "2026-01-20", "2026-01-05 | 2026-01-12 | 2026-01-19"),
        # Months of 28 to 31 days, a leap day, the end of a year.
        ("2023-12-05", "2024-05-20", "2023-12 | 2024-01 | 2024-02 | 2024-03 | 2024-04 | 2024-05"),
        ("2000-01-01", "2026-01-01", "2000 | 2005 | 2010 | 2015 | 2020 | 2025"),
        ("1000-01-01", "9000-01-01", "2000 | 4000 | 6000 | 8000"),
    ],
)
def test_ticks_stand_at_places_of_the_calendar(first: str, last: str, labels: str) -> None:
    low, high = date_domain(read_date(first) or 0, read_date(last) or 0)
    ticks = date_ticks(low, high)
    assert " | ".join(tick["label"] for tick in ticks) == labels
    assert all(low <= tick["value"] <= high for tick in ticks)


def test_every_span_has_from_two_to_eight_ticks() -> None:
    for start in range(0, 800, 7):
        span = 0.001
        while span < 200_000:
            ticks = date_ticks(start + 0.3, start + 0.3 + span)
            assert 2 <= len(ticks) <= 8, (start, span)
            span *= 1.37


def test_ticks_set_by_hand_are_dates() -> None:
    assert date_labels([days("2026-01-01"), days("2026-01-15")]) == ["2026-01-01", "2026-01-15"]


def from_file(text: str, **plan: Any) -> dict[str, Any]:
    raw = parse_sources("project", [("a.csv", text.encode())])
    mapping = {"value": "v", "x": "day"}
    return prepare(raw, PreparationPlan.model_validate({"mapping": mapping, **plan}))


def test_a_column_of_dates_is_x() -> None:
    data = from_file("day,v\n2026-03-01,1\n,2\nNA,2\n2026-03-05,3\n")
    assert data["xKind"] == "date"
    found = [item["xValue"] for item in data["observations"]]
    assert found == [days("2026-03-01"), None, None, days("2026-03-05")]
    # Data without dates keep their snapshot byte for byte.
    assert "xKind" not in from_file("day,v\n1,1\n2,2\n")


@pytest.mark.parametrize(
    ("cells", "code", "params"),
    [
        (["2026-03-01", "2026-02-30"], "invalid-date", {"row": 3, "cell": "2026-02-30"}),
        (["2026-03-01", "2026-03-02", "7"], "invalid-date", {"row": 4, "cell": "7"}),
        (["1", "2", "2026-03-01"], "invalid-number", {"row": 4, "cell": "2026-03-01"}),
        (["03/03/2026", "03/04/2026"], "date-order", {"dmy": "2026-04-03", "mdy": "2026-03-04"}),
        # Each settles the column in its own way, so one of them is no date.
        (["31/12/2026", "12/31/2026"], "invalid-date", {"row": 3, "cell": "12/31/2026"}),
        (["14:05", "14:10"], "invalid-number", {"row": 2, "cell": "14:05"}),
    ],
)
def test_what_is_no_date_is_named(cells: list[str], code: str, params: dict[str, Any]) -> None:
    with pytest.raises(PreparationError) as refused:
        from_file("day,v\n" + "".join(f"{cell},1\n" for cell in cells))
    assert refused.value.code == code
    assert params.items() <= refused.value.params.items()


def test_a_day_that_is_its_month_needs_no_order() -> None:
    data = from_file("day,v\n03/03/2026,1\n04/04/2026,2\n")
    assert data["observations"][0]["xValue"] == days("2026-03-03")


def test_the_order_of_day_and_month_comes_from_a_cell_or_from_the_user() -> None:
    last = from_file("day,v\n03/04/2026,1\n04/04/2026,2\n25/04/2026,3\n")
    assert [item["xValue"] for item in last["observations"]][0] == days("2026-04-03")
    text = "day,v\n03/04/2026,1\n04/04/2026,2\n"
    for order, first in (("dmy", "2026-04-03"), ("mdy", "2026-03-04")):
        data = from_file(text, dateOrder=order)
        assert data["observations"][0]["xValue"] == days(first)
        assert data["plan"]["dateOrder"] == order
    assert "dateOrder" not in last["plan"]


def pasted(cells: list[list[str]], table_type: str = "xy", **request: Any) -> dict[str, Any]:
    asked = {"table_type": table_type, "cells": cells, **request}
    read = read_pasted(TableRequest.model_validate(asked))
    raw = parse_sources("project", [(read["table"]["name"], read["table"]["text"].encode())])
    return prepare(raw, PreparationPlan.model_validate(read["table"]["plan"]))


def test_a_pasted_table_of_dates() -> None:
    cells = [["Day", "WT", "KO"], ["2026-03-04", "1", "2"], ["2026-03-06", "3", ""]]
    with pytest.raises(PreparationError) as refused:
        pasted(cells, "column")
    assert (refused.value.code, refused.value.params["column"]) == ("table-dates-first", "Day")
    data = pasted(cells)
    assert data["xKind"] == "date" and len(data["observations"]) == 3
    # The order is settled among the rows that are used, here as in the chart.
    cells = [["Day", "WT"], ["03/04/2026", "1"], ["04/04/2026", "2"], ["31/12/2026", ""]]
    with pytest.raises(PreparationError) as refused:
        pasted(cells)
    assert refused.value.code == "date-order"
    asked = {"table_type": "xy", "cells": cells, "date_order": "mdy"}
    read = read_pasted(TableRequest.model_validate(asked))
    # What the order does not fit stays as it is, to be told.
    assert [row[0] for row in read["cells"]] == ["Day", "2026-03-04", "2026-04-04", "31/12/2026"]


def test_a_name_with_a_number_is_no_month() -> None:
    for name in ("1001-1", "1001-12", "2024-1", "0099-01"):
        assert read_date(name) is None
    table = [["Subject", "WT"], ["1001-1", "4"], ["1001-2", "5"]]
    with pytest.raises(PreparationError) as refused:
        pasted(table, "column")
    assert refused.value.code == "table-names-first"


@pytest.mark.parametrize(
    ("rows", "offered"),
    [
        # Batches named by month, and values grouped by day.
        ([["2024-01", "4"], ["2024-01", "5"], ["2024-02", "6"], ["2024-02", "7"]], ("", "V")),
        ([["2024-01", "4"], ["2024-02", "5"]], ("yes", "")),
        # One cell that is no date is told as X, with its row.
        ([["2024-01-05", "4"], ["2024-02-30", "5"], ["2024-03-01", "6"]], ("yes", "")),
    ],
)
def test_dates_can_also_be_names_or_groups(rows: list[list[str]], offered: Any) -> None:
    with pytest.raises(PreparationError) as refused:
        pasted([["Day", "V"], *rows], "column")
    params = refused.value.params
    assert (refused.value.code, (params["names"], params["value1"])) == (
        "table-dates-first", offered,
    )  # fmt: skip


def test_a_date_that_is_written_anew_is_no_change() -> None:
    assert plain("2026/4/4") == plain("2026-04-04") != plain("2026-04-05")
    assert plain("04/05/2026") == "04/05/2026"


def test_the_order_holds_for_a_table_in_a_file() -> None:
    read = read_pasted(TableRequest(table_type="xy", cells=[["Day", "V"], ["1", "2"], ["3", "4"]]))
    raw = parse_sources("project", [("b.csv", b"Day,V\n03/04/2026,1\n04/04/2026,2\n")])
    plan = read["table"]["plan"] | {"dateOrder": "mdy"}
    data = prepare(raw, PreparationPlan.model_validate(plan))
    assert data["observations"][0]["xValue"] == days("2026-03-04")


def test_repeated_measures_over_a_factor_beside_dates() -> None:
    rows = [
        f"2026-01-0{level},{level * unit + unit % 3},L{level},s{unit}{level},u{unit}\n"
        for level in (1, 2, 3)
        for unit in range(1, 6)
    ]
    raw = parse_sources("project", [("a.csv", ("day,v,f,s,u\n" + "".join(rows)).encode())])
    mapping = {"value": "v", "x": "day", "factorB": "f", "sample": "s", "experimentalUnit": "u"}
    data = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    test = {"method": "repeated_anova", "unit": "experimental_unit"}
    spec = ScientificChartSpec.model_validate({"kind": "xy", "summary": "mean", "test": test})
    result = compute_chart(data, spec)
    assert result["analysis"]["result"]["levels"] == ["L1", "L2", "L3"]


def test_the_drawn_numbers_of_an_export_say_the_dates() -> None:
    panel = build_research_plan(chart())["panels"][0]
    at = 4 + PLOT_COLUMNS.index("x")
    assert {row[at] for row in plot_rows(panel["marks"], panel["axes"]["x"])} == {
        "2026-01-01", "2026-02-01", "2026-03-01",
    }  # fmt: skip


def chart(**spec: Any) -> dict[str, Any]:
    rows = [
        f"2026-0{month}-01,{month * unit + unit % 3},g{unit % 2},u{unit}\n"
        for month in (1, 2, 3)
        for unit in range(1, 9)
    ]
    mapping = {"value": "v", "x": "day", "group": "g", "sample": "u", "experimentalUnit": "u"}
    raw = parse_sources("project", [("a.csv", ("day,v,g,u\n" + "".join(rows)).encode())])
    data = prepare(raw, PreparationPlan.model_validate({"mapping": mapping}))
    return compute_chart(data, ScientificChartSpec.model_validate({"kind": "xy", **spec}))


def test_a_chart_over_dates_has_an_axis_of_dates() -> None:
    plan = build_research_plan(chart())
    axis = plan["panels"][0]["axes"]["x"]
    assert (axis["dates"], axis["scale"], axis["niceRule"]) == (True, "linear", None)
    assert [tick["label"] for tick in axis["ticks"]] == [
        f"2026-{day}" for day in ("01-05", "01-19", "02-02", "02-16", "03-02")
    ]
    low, high = days("2026-01-01"), days("2026-06-01")

    def controlled(**control: Any) -> dict[str, Any]:
        changed = apply_axis_controls(plan, [{"x": control}])
        axis: dict[str, Any] = changed["panels"][0]["axes"]["x"]
        return axis

    limits = controlled(domain=[low, high])
    assert [tick["label"] for tick in limits["ticks"]] == [f"2026-0{n}" for n in range(1, 7)]
    chosen = controlled(ticks=[low, low + 14])
    assert [tick["label"] for tick in chosen["ticks"]] == ["2026-01-01", "2026-01-15"]
    with pytest.raises(PreparationError) as refused:
        controlled(scale="log10")
    assert refused.value.code == "axis-date-scale"
    with pytest.raises(PreparationError) as refused:
        chart(fit={"model": "one_phase_decay"})
    assert refused.value.code == "fit-dates"


def test_repeated_measures_over_dates_name_the_dates() -> None:
    test = {"method": "repeated_anova", "unit": "experimental_unit"}
    result = chart(summary="mean", test=test | {"comparisons": "per_time"})
    rows = result["analysis"]["result"]["comparisons"]["rows"]
    assert {row["at"] for row in rows} == {"2026-01-01", "2026-02-01", "2026-03-01"}
    cells = {point["observation"]["id"]: [0, 0, 0] for point in result["points"]}
    told = [row for row in traced(result, cells) if row["kind"] == "summary"]
    assert {row["at"] for row in told} == {"2026-01-01", "2026-02-01", "2026-03-01"}
    assert {fact.level for fact in result_facts(result).facts if fact.kind == "summary"} == {
        "2026-01-01", "2026-02-01", "2026-03-01",
    }  # fmt: skip


def test_an_area_over_dates_says_its_unit() -> None:
    plan = build_research_plan(chart(auc={"baseline": "zero"}))
    assert any("in days" in line for line in plan["disclosures"])
