"""How a table is read: the cases the browser's quick copies are held to as well."""

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from labviz_api.refusals import PreparationError
from labviz_api.research_charts import ScientificChartSpec, compute_chart
from labviz_api.research_preparation import (
    PreparationPlan,
    parse_sources,
    prepare,
    source_reader,
)
from labviz_api.research_reuse import Renames, renamed_chart
from labviz_api.research_store import _listed_groups, listed_labels, present
from labviz_api.research_tables import TableRequest, read_pasted, saved_table
from labviz_api.table_rules import (
    LINE_BREAK,
    NUMERIC_HEADER,
    by_group,
    canonical,
    refuse_cell,
    shown_number,
)
from labviz_api.workbook_changes import read_version

CASES = json.loads(
    (Path(__file__).parents[2] / "contracts/fixtures/table-reading-cases.json").read_text("utf-8")
)


@pytest.mark.parametrize("case", CASES["cells"])
def test_text_of_a_spreadsheet_is_cells(case: dict[str, Any]) -> None:
    assert list(source_reader("pasted.tsv", case["text"].encode())) == case["cells"]


@pytest.mark.parametrize("case", CASES["numericFirstRow"])
def test_a_first_row_of_numbers_is_no_header(case: dict[str, Any]) -> None:
    numeric = all(NUMERIC_HEADER.fullmatch(cell.strip()) for cell in case["row"])
    assert numeric == case["numeric"]


@pytest.mark.parametrize("case", CASES["headers"])
def test_a_header_row_names_groups(case: dict[str, Any]) -> None:
    # The grid takes a line break in a cell for a space before anything is read.
    header = [LINE_BREAK.sub(" ", cell) for cell in case["header"]]
    if case["groups"] is None:
        with pytest.raises(PreparationError):
            canonical(case["tableType"], header)
        return
    columns, row_field, blocks = canonical(case["tableType"], header)
    assert [
        [block.label, [columns.index(name) for name in block.columns]] for block in blocks
    ] == case["groups"]
    assert (row_field is None) == (case["tableType"] == "column")


@pytest.mark.parametrize(
    ("text", "point", "comma"),
    [
        ("12%", "12", "12"),
        ("12 %", "12", "12"),
        ("$1,200", "1200", "1.200"),
        ("1.234,50 \u20ac", None, "1234.50"),
        ("-$1,234.5", "-1234.5", None),
        ("1,234,567", "1234567", None),
        ("1 234,5", None, "1234.5"),
        ("1\u202f234.5", "1234.5", None),
        ("1'234", "1234", "1234"),
        ("\u22125", "-5", "-5"),
        ("1,5", None, "1.5"),
        ("1,5e-3", None, "1.5e-3"),
        ("1.234", "1.234", "1234"),
        ("5", "5", "5"),
        *(
            (text, None, None)
            for text in ("", "%", "$", "n/a", "12%%", "1 2", "1,2,3", "1,23,456", "12/03/2024")
        ),
        *((text, None, None) for text in ("<5", "5 mg", "1_000", "nan", "e5", "--5", "\uff11%")),
    ],
)
def test_a_number_written_as_people_do(text: str, point: str | None, comma: str | None) -> None:
    assert (shown_number(text, "."), shown_number(text, ",")) == (point, comma)


@pytest.mark.parametrize(
    ("cells", "offer"),
    [
        (["12%", "7"], ("12%", "12", "")),
        # A plain number with a point says nothing against it.
        (["12%", "1.234"], ("12%", "12", "")),
        (["1,234"], ("1,234", "1234", "1.234")),
        (["12%", "1,234"], ("1,234", "1234", "1.234")),
        (["1,234", "1,5"], ("1,234", "", "1.234")),
        (["1,234", "2.5"], ("1,234", "1234", "")),
        (["1,234", "n/a"], ("1,234", "1234", "1.234")),
        # Both signs in one table: no reading fits, so none is offered.
        (["1,5", "2.5"], ("1,5", "", "")),
        (["1,5", "0.500"], ("1,5", "", "")),
        # No thousands begin with 0.
        (["0,125"], ("0,125", "", "0.125")),
        (["1,234", "0,567"], ("1,234", "", "1.234")),
        (["$5", "\u20ac5"], ("$5", "", "")),
    ],
)
def test_the_whole_table_says_what_a_comma_is(
    cells: Sequence[str], offer: tuple[str, str, str]
) -> None:
    with pytest.raises(PreparationError) as refused:
        refuse_cell(cells[0], "WT", 2, cells, x=False)
    params = refused.value.params
    assert refused.value.code == "table-signs"
    assert (params["example"], params["point"], params["comma"]) == offer


def cleaned(table_type: Any, cells: list[list[str]], sign: Any) -> dict[str, Any]:
    return read_pasted(TableRequest(table_type=table_type, cells=cells, decimal_sign=sign))


def asked(cells: list[list[str]], **request: Any) -> TableRequest:
    return TableRequest.model_validate({"table_type": "column", "cells": cells, **request})


def test_the_signs_go_from_the_whole_table_and_the_unit_is_told() -> None:
    read = cleaned("column", [["WT", "5%"], ["12%", "1.5%"], ["", "n/a"], ["3%", "2%"]], ".")
    assert read["cells"] == [["WT", "5%"], ["12", "1.5"], ["", "n/a"], ["3", "2"]]
    assert read["percent"] == ["unit"] and read["table"]
    # A plain 1.234 beside 1,5 is a number in thousands.
    assert cleaned("column", [["A"], ["1,5"], ["1.234"]], ",")["cells"][1:] == [["1.5"], ["1234"]]
    # The names of the rows are no numbers; X is one.
    rows = [["Dose", "A"], ["10%", "1,000"]]
    assert cleaned("grouped", rows, ".")["cells"][1] == ["10%", "1000"]
    read = cleaned("xy", rows, ".")
    assert read["cells"][1] == ["10", "1000"] and read["percent"] == ["xUnit"]
    assert "percent" not in cleaned("column", [["A"], ["5"], ["6%"]], ".")
    # Every value of every group, or the axis would name the others percentages too.
    assert "percent" not in cleaned("column", [["A", "B"], ["5", "6%"]], ".")
    assert cleaned("column", [["A", "B", "C"], ["5%", "6%", ""]], ".")["percent"] == ["unit"]
    # A sign within a number is a slip.
    assert cleaned("column", [["A"], ["12%"], ["1\u20ac50"]], ".")["cells"][2] == ["1\u20ac50"]


@pytest.mark.parametrize(
    ("text", "columns", "cells"),
    [
        # Excel where the comma is the decimal sign.
        ("WT;KO\n1,5;2\n1.234;3,25\n", ["WT", "KO"], [["1.5", "2"], ["1234", "3.25"]]),
        # A number with a decimal point says that the comma is none; the cells stay as they are.
        ("WT;KO\n1.5;2,000\n", ["WT", "KO"], [["1.5", "2,000"]]),
        ("Sample;WT\na, b;1,5\n", ["Sample", "WT"], [["a, b", "1.5"]]),
        # Below 1 a point is no thousands sign, so it settles the commas as well.
        ("OD;Count\n0.512;1,204\n", ["OD", "Count"], [["0.512", "1,204"]]),
        ("A;B\n0.500;1,5\n", ["A", "B"], [["0.500", "1,5"]]),
        # Nothing says which of the two is the decimal sign: neither is guessed.
        ("WT;KO\n12.345;1,204\n", ["WT", "KO"], [["12.345", "1,204"]]),
        ("WT;KO\n1,204;2\n", ["WT", "KO"], [["1.204", "2"]]),
        ("WT;KO\n\n1,5;2\n", ["WT", "KO"], [["1.5", "2"]]),
        # No other file changes its reading.
        ("a;b,WT\n1;2,3\n", ["a;b", "WT"], [["1;2", "3"]]),
        ("a;b\n1\n", ["a;b"], [["1"]]),
    ],
)
def test_a_file_with_semicolons_has_decimal_commas(
    text: str, columns: list[str], cells: list[list[str]]
) -> None:
    raw = parse_sources("project", [("reader.csv", text.encode())])
    assert raw["columns"][: len(columns)] == columns
    assert [[row["cells"][name] for name in columns] for row in raw["rows"]] == cells


def test_a_linked_file_with_semicolons_reads_like_an_opened_one() -> None:
    payload = b"Dose;0.5;1.234\n1;1,5;2\n"
    raw = parse_sources("project", [("doses.csv", payload)])
    header, *body = read_version("doses.csv", payload, None, 1).rows
    assert header == raw["columns"][:3] == ["Dose", "0.5", "1.234"]
    assert body == [[row["cells"][name] for name in header] for row in raw["rows"]]
    assert body == [["1", "1.5", "2"]]


def test_each_file_has_its_own_decimal_sign() -> None:
    files = [("a.csv", b"WT;KO\n1,5;2\n"), ("b.csv", b"WT,KO\n1.5,2\n")]
    raw = parse_sources("project", files)
    assert [row["cells"]["WT"] for row in raw["rows"]] == ["1.5", "1.5"]


@pytest.mark.parametrize(
    ("cells", "code"),
    [
        ([["Region", "Sales"], ["North", "4"], ["South", "5"]], "table-names-first"),
        # The signs of the values are asked about next.
        ([["Region", "Sales"], ["North", "$4"], ["South", "$5"]], "table-names-first"),
        # A repeated or single name is a slip, and so are words among the numbers.
        ([["Region", "Sales"], ["North", "4"], ["North", "5"]], "table-invalid-number"),
        # Names that repeat are groups, wherever their column stands and whatever names the rows.
        ([["G", "V"], ["a", "4"], ["b", "5"], ["a", "6"]], "table-long"),
        ([["V", "G"], ["4", "a"], ["n/a", "b"], ["$6", "a"]], "table-long"),
        ([["ID", "V", "G"], ["m1", "4", "a"], ["m2", "5", "b"], ["m3", "6", "a"]], "table-long"),
        # Two columns of groups, and a name that would become a replicate of the one before it,
        # cannot be read as one column per group.
        (
            [["G", "H", "V"], ["a", "x", "4"], ["b", "x", "5"], ["a", "y", "6"]],
            "table-invalid-number",
        ),
        ([["G", "V"], ["a", "4"], ["b", "5"], ["a", "6"], ["", "7"]], "table-group-empty"),
        # A column that is mostly empty holds notes.
        (
            [["Note", "V"], ["ok", "4"], ["ok", "5"], ["", "6"], ["", "7"], ["", "8"]],
            "table-invalid-number",
        ),
        # What says that nothing could be measured is no group.
        ([["Ctl", "Trt"], ["1", "ND"], ["2", "ND"], ["3", "<0.1"]], "table-invalid-number"),
        ([["G", "V"], ["a", "4"], ["a (2)", "5"], ["a", "6"]], "table-invalid-number"),
        ([["WT", "KO"], ["high", "4"], ["3", "5"]], "table-invalid-number"),
        # A word for "no value" is neither a name nor a slip.
        ([["Region", "Sales"], ["North", "4"], ["South", "n/a"]], "table-names-first"),
        ([["WT", "KO"], ["n/a", "4"], ["3", "5"]], "table-no-value"),
        ([["WT", "KO"], ["high", "low"], ["mid", "5"]], "table-invalid-number"),
        ([["WT"], ["high"], ["low"]], "table-invalid-number"),
        ([["WT", "KO"], ["high", ""], ["low", ""]], "table-invalid-number"),
    ],
)
def test_names_in_the_first_column_are_told_from_slips(cells: list[list[str]], code: str) -> None:
    # Whether a word above numbers is a label is asked before.
    table = read_pasted(TableRequest(table_type="column", cells=cells, data_rows=cells[1:]))[
        "table"
    ]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    assert refused.value.code == code


def test_the_rows_of_a_long_table_that_lack_their_group_are_told() -> None:
    cells = [["class", "v"], *(["bc", f"{i}"] for i in range(4)), ["", "7"], ["", ""], ["", "8"]]
    table = cleaned("column", [*cells, ["wc", "9"], ["wc", "11"]], None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    params = {"column": "class", "row": 6, "count": 2}
    assert (refused.value.code, refused.value.params) == ("table-group-empty", params)


def test_words_for_no_value_are_counted_and_emptied_on_request() -> None:
    cells = [["WT", "NA"], ["1", "NA"], ["n/a", "\u2013"], ["-2", "."], ["none", "0"]]
    table = cleaned("column", cells, None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    assert (refused.value.code, refused.value.params) == (
        "table-no-value",
        {"row": 2, "column": "NA", "cell": "NA", "count": 4},
    )
    read = read_pasted(TableRequest(table_type="column", cells=cells, clear_words=True))
    # The names of columns stay, and "none" may well be a result.
    assert read["cells"] == [["WT", "NA"], ["1", ""], ["", ""], ["-2", ""], ["none", "0"]]
    rows = [["Dose", "A"], ["NA", "NA"], ["1", "2"]]
    read = read_pasted(TableRequest(table_type="grouped", cells=rows, clear_words=True))
    assert read["cells"][1] == ["NA", ""]


def test_a_long_table_becomes_one_column_per_group() -> None:
    cells = [
        ["len", "supp", "dose"],
        ["4.2", "VC", "0.5"],
        ["", "OJ", "1"],
        ["n/a", "VC", "2"],
        ["1,204", " OJ", "1"],
        ["7", "VC", "NA"],
        ["", "", ""],
    ]
    table = cleaned("column", cells, None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    assert (refused.value.code, refused.value.params) == (
        "table-long",
        {
            "column": "supp",
            "cell": "VC",
            # 1,204 is settled before the table is read as records.
            "more": "",
            "value1": "len",
            "value2": "dose",
            "value3": "",
            "value4": "",
        },
    )

    def read(group: str, value: str) -> list[list[str]]:
        long = {"group": group, "value": value}
        return cast(list[list[str]], read_pasted(asked(cells, long=long))["cells"])

    # Blanks and signs move with their rows and are asked about next; nothing is left out unsaid.
    assert read("supp", "len") == [["VC", "OJ"], ["4.2", ""], ["n/a", "1,204"], ["7", ""]]
    assert read("supp", "dose") == [["VC", "OJ"], ["0.5", "1"], ["2", "1"], ["NA", ""]]
    # Columns that are gone, or hold no groups, leave the table as it is.
    assert read("supp", "gone") == read("dose", "supp") == cells[:-1]


def test_a_long_table_gives_the_numbers_of_the_wide_one() -> None:
    wide = [["a", "b", "c"], ["1", "4", "7"], ["2", "5", "8"], ["3", "", "9.5"]]
    long = [["value", "group"]] + [
        [row[at], wide[0][at]] for row in wide[1:] for at in range(3) if row[at]
    ]
    read = read_pasted(asked(long, long={"group": "group", "value": "value"}))
    assert read["cells"] == wide
    assert read["table"] == read_pasted(TableRequest(table_type="column", cells=wide))["table"]


def paired(cells: list[list[str]], **request: str) -> dict[str, Any]:
    table = read_pasted(asked(cells, replicates="paired_rows", **request))["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    return prepare(raw, PreparationPlan.model_validate(table["plan"]))


# `sleep`, which comes with R: the extra sleep of ten people with each of two drugs.
SLEEP = [
    ("0.7", "1.9"),
    ("-1.6", "0.8"),
    ("-0.2", "1.1"),
    ("-1.2", "0.1"),
    ("-0.1", "-0.1"),
    ("3.4", "4.4"),
    ("3.7", "5.5"),
    ("0.8", "1.6"),
    ("0", "4.6"),
    ("2", "3.4"),
]


def test_two_pasted_columns_reach_the_paired_test_with_the_numbers_of_r() -> None:
    data = paired([["Drug 1", "Drug 2"], *map(list, SLEEP)])
    spec = {
        "kind": "paired",
        "pairTimes": ["Drug 1", "Drug 2"],
        "summary": "none",
        "test": {"method": "paired_t", "unit": "experimental_unit"},
    }
    result = compute_chart(data, ScientificChartSpec.model_validate(spec))
    assert len(result["pairs"]) == 10
    comparison = result["analysis"]["result"]
    # R prints t = -4.0621, df = 9, p-value = 0.002833 and [-2.4598858, -0.7001142] for the
    # first minus the second (its help page of `sleep`).
    assert comparison["statistic"]["value"] == pytest.approx(4.0621, abs=5e-5)
    assert comparison["df"] == pytest.approx(9)
    assert comparison["p"] == pytest.approx(0.002833, abs=5e-7)
    interval = [comparison["estimate"][name] for name in ("lower", "upper")]
    assert interval == pytest.approx([0.7001142, 2.4598858], abs=5e-8)
    assert data["summary"]["withheldReasons"] == []
    assert listed_labels(data)["times"] == ["Drug 1", "Drug 2"]

    # Another chart shows the two columns, which are no independent groups for a test.
    strip = {"kind": "grouped_strip", "groupOrder": "table"}
    shown = compute_chart(data, ScientificChartSpec.model_validate(strip))
    assert [group["label"] for group in shown["groups"]] == ["Drug 1", "Drug 2"]
    welch = strip | {"test": {"method": "welch_t", "unit": "experimental_unit"}}
    with pytest.raises(PreparationError) as refused:
        compute_chart(data, ScientificChartSpec.model_validate(welch))
    assert refused.value.code == "stats-paired-groups"


def test_a_table_of_pairs_is_given_back_as_one() -> None:
    cells = [["before", "after"], ["1", "2"], ["3", ""]]
    request = TableRequest(table_type="column", replicates="paired_rows", cells=cells)
    table = read_pasted(request)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    back = saved_table(raw, table["plan"])
    assert back is not None and (back["replicates"], back["cells"]) == ("paired_rows", cells)


def test_half_a_pair_is_left_out_of_a_paired_chart_and_counted() -> None:
    cells = [["before", "after"], ["1", "2"], ["3", ""], ["", ""], ["4", "6"], ["", "7"]]
    data = paired(cells, unpaired_reason="Ohne Partner")
    # The reading itself is good; only a chart of pairs has no place for it.
    assert data["summary"]["excluded"] == 0
    spec = ScientificChartSpec(kind="paired", pair_times=["before", "after"], summary="none")
    result = compute_chart(data, spec)
    assert [(pair["first"], pair["second"]) for pair in result["pairs"]] == [(1, 2), (4, 6)]
    assert [(item["value"], item["exclusionReason"]) for item in result["excluded"]] == [
        (3, "Ohne Partner"),
        (7, "Ohne Partner"),
    ]


def test_pairs_need_two_columns() -> None:
    for cells in ([["a"], ["1"]], [["a", "b", "c"], ["1", "2", "3"]], [["a", ""], ["1", "2"]]):
        # The two readings of a block without a second header are replicates, not two times.
        with pytest.raises(PreparationError) as refused:
            paired(cells)
        assert refused.value.code == "table-pair-columns"
    with pytest.raises(ValidationError):
        TableRequest(table_type="xy", replicates="paired_rows", cells=[["x", "a"], ["1", "2"]])


@pytest.mark.parametrize("subject", ["{}", "m{}"])
def test_the_rows_of_a_long_table_keep_the_values_of_a_subject_together(subject: str) -> None:
    rows = [("1", "pre", 1), ("2", "pre", 2), ("9", "pre", 3), ("3", "post", 2), ("4", "post", 1)]
    cells = [["v", "g", "id"], *([value, group, subject.format(n)] for value, group, n in rows)]
    table = cleaned("column", cells, None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    # The subjects are no values to draw.
    assert (refused.value.code, refused.value.params["column"]) == ("table-long", "g")
    assert [refused.value.params[f"value{n}"] for n in range(1, 5)] == ["v", "", "", ""]
    request = asked(
        cells,
        long={"group": "g", "value": "v"},
        struck=[[5, 0]],
        excluded=[
            {"row": 2, "column": 0, "reason": "Spilled"},
            {"row": 1, "column": 2, "reason": "x"},
        ],
    )
    read = read_pasted(request)
    assert read["cells"] == [["pre", "post"], ["1", "4"], ["2", "3"], ["9", ""]]
    # The marks go with their values.
    excluded = [{"row": 2, "column": 0, "reason": "Spilled"}]
    assert read["marks"] == {"excluded": excluded, "struck": [[1, 1]]}


def test_the_numbers_of_the_rows_are_not_offered_as_values() -> None:
    body = [[str(at), "ab"[at % 2], str(0.5 * at % 1.5), f"{at * 7 % 5}.2"] for at in range(1, 9)]
    table = cleaned("column", [["No", "supp", "dose", "len"], *body], None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    params = refused.value.params
    assert (refused.value.code, params["value1"], params["value2"]) == ("table-long", "dose", "len")


def test_a_group_called_na_is_a_group() -> None:
    cells = [["ion", "v"], ["K", "1"], ["Na", "2"], ["K", "3"], ["Na", "4"]]
    table = cleaned("column", cells, None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    assert (refused.value.code, refused.value.params["column"]) == ("table-long", "ion")
    long = {"group": "ion", "value": "v"}
    read = read_pasted(asked(cells, long=long))
    assert read["cells"] == [["K", "Na"], ["1", "2"], ["3", "4"]]


def test_pairs_are_normalised_to_one_of_their_times() -> None:
    data = paired([["before", "after"], ["1", "2"], ["3", "6"]])
    spec = {"kind": "paired", "pairTimes": ["before", "after"], "summary": "none"}
    normal = {"normalise": {"control": "before", "scale": "fold"}}
    result = compute_chart(data, ScientificChartSpec.model_validate(spec | normal))
    assert [(pair["first"], pair["second"]) for pair in result["pairs"]] == [(0.5, 1), (1.5, 3)]


def test_saved_pairs_and_their_copies_keep_the_names_of_the_times() -> None:
    # In the order of the alphabet, as 2.6 stored the groups of every table.
    data = paired([["Drug 1", "Drug 2"], *map(list, SLEEP)])
    shown = present(data, revision="r")
    assert _listed_groups(cast(Any, None), "project", shown) == ["Drug 1", "Drug 2"]

    renames = Renames(PreparationPlan.model_validate(data["plan"]), {"Drug 2": "Post"})
    renamed = paired([["Drug 1", "Post"], *map(list, SLEEP)])

    def copied(**spec: Any) -> dict[str, Any]:
        chart = ScientificChartSpec.model_validate(spec)
        recipe = cast(Any, SimpleNamespace(chart=chart, compared_groups=[]))
        return renamed_chart(recipe, renames, renamed, style_every_group=False).model_dump()

    pairs = copied(kind="paired", pairTimes=["Drug 2", "Drug 1"], summary="none")
    assert pairs["pairTimes"] == ["Post", "Drug 1"]
    row = {"label": "Dose", "groups": ["Drug 2"]}
    bars = copied(kind="bar_points", conditions={"groups": ["Drug 1", "Drug 2"], "rows": [row]})
    assert bars["conditions"]["rows"][0]["groups"] == ["Post"]


def test_a_long_table_is_not_lined_up_by_a_column_that_only_may_be_the_subjects() -> None:
    header = ["v", "g", "w", "id"]
    rows = [
        ["1.5", "a", "7", "1"],
        ["2.5", "a", "8", "2"],
        ["3.5", "b", "8", "1"],
        ["4.5", "b", "7", "2"],
    ]

    def lined_up(body: list[list[str]]) -> list[list[str]]:
        read = by_group(header, body, 1, 0)
        assert read is not None
        return read.rows[1:]

    assert by_group(header, rows, 1, 0) is None
    # A second measurement has decimals; a name is no measurement.
    decimals = [[*row[:2], row[2] + ".5", row[3]] for row in rows]
    assert lined_up(decimals) == [["1.5", "3.5"], ["2.5", "4.5"]]
    named = [[*row[:3], "m" + row[3]] for row in rows]
    assert lined_up(named) == [["1.5", "3.5"], ["2.5", "4.5"]]


@pytest.mark.parametrize(
    ("header", "value", "more"),
    [
        (["supp", "dose", "len"], "4.2", "yes"),
        # Signs are settled first, and a file needs a name for each column.
        (["supp", "dose", "len"], "4,2", ""),
        (["supp", "len", "len"], "4.2", ""),
        (["supp", "len", ""], "4.2", ""),
        (["supp", "len"], "4.2", ""),
    ],
)
def test_a_long_table_is_offered_as_records_where_a_file_can_hold_it(
    header: list[str], value: str, more: str
) -> None:
    body = [["VC", "1", value], ["VC", "2", value], ["OJ", "1", value], ["OJ", "2", value]]
    cells = [header, *(row[-len(header) :] if len(header) == 3 else row[::2] for row in body)]
    table = cleaned("column", cells, None)["table"]
    raw = parse_sources("project", [(table["name"], table["text"].encode())])
    with pytest.raises(PreparationError) as refused:
        prepare(raw, PreparationPlan.model_validate(table["plan"]))
    assert (refused.value.code, refused.value.params["more"]) == ("table-long", more)
