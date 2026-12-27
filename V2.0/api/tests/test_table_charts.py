"""What works with a captured count or survival chart asks its entry, and never tells them apart."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

import pytest

from labviz_api.reproduction_bundle import BundleChart
from labviz_api.research_preparation import ChartTableType
from labviz_api.table_charts import TABLE_CHARTS, TableChart, TableChartRequest, table_chart

PACKAGE = Path(__file__).resolve().parents[1] / "labviz_api"
KEYS: set[str] = {table.key for table in TABLE_CHARTS}
REQUESTS = {table.request.__name__ for table in TABLE_CHARTS}
NAMES = {"COUNTS", "SURVIVAL"}
KINDS = {table.kind for table in TABLE_CHARTS}
#: The entries, and the two modules that compute the charts.
ENTRIES = {"table_charts.py", "research_count_chart.py", "research_survival_chart.py"}
STAYS: dict[str, set[str]] = {
    # Draws each in a way of its own: bars with counts, or curves with a table under them.
    "research_figure_render.py": NAMES,
    # Stands below the entries, and takes the colours of a figure's groups from the legend.
    "research_styles.py": KEYS,
    # The fields of a published file format.
    "reproduction_bundle.py": REQUESTS,
    # Two routes with a body of their own in the public interface.
    "research_figure_routes.py": REQUESTS,
    # Compares two tables, and tests a count table by the method that was asked for.
    "workbook_changes.py": REQUESTS,
}


def named(tree: ast.AST) -> set[str]:
    words = {str(node.value) for node in ast.walk(tree) if isinstance(node, ast.Constant)}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    entries = {
        name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "table_charts"
        for name in node.names
    }
    imported = {node.name for node in ast.walk(tree) if isinstance(node, ast.alias)}
    return (
        (words & KEYS) | ((names | imported) & REQUESTS) | (entries & NAMES) | kinds_compared(tree)
    )


def kinds_compared(tree: ast.AST) -> set[str]:
    """Comparisons of the kind of a plan or a panel with one of the two."""
    return {
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and any(isinstance(side, ast.Constant) and side.value in KINDS for side in node.comparators)
        and isinstance(node.left, ast.Subscript)
        and ast.unparse(node.left.slice) == "'kind'"
    }


def test_the_two_charts_are_told_apart_by_their_entries_only() -> None:
    found: dict[str, set[str]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if name not in ENTRIES and (words := named(ast.parse(path.read_text(encoding="utf-8")))):
            found[name] = words
    assert set(found) == set(STAYS), f"Ask table_charts.py: {found}"
    for name, words in found.items():
        assert words <= STAYS[name], name


def test_every_table_with_a_chart_of_its_own_has_an_entry() -> None:
    assert {table.kind for table in TABLE_CHARTS} == set(get_args(ChartTableType))
    assert {table.request for table in TABLE_CHARTS} == set(get_args(TableChartRequest))
    # A bundle holds what each is computed from.
    assert {table.recipe for table in TABLE_CHARTS} <= set(BundleChart.model_fields)


@pytest.mark.parametrize("table", TABLE_CHARTS, ids=lambda table: table.key)
def test_the_entry_of_a_panel_is_found_by_its_key(table: TableChart) -> None:
    assert table_chart({table.key: {}}) is table
    assert table_chart({"scientific": {}}) is None
