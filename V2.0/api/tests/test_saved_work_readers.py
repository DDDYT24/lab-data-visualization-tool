"""Saved charts, figures, templates and table recipes are read in one place."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "labviz_api"
#: Where the four are stored, and the first page kept beside a chart.
COLUMNS = {"result_json", "spec_json", "header_json", "plan_json", "first_page"}
READERS = {
    *("load", "loads", "from_json"),
    *("model_validate", "model_validate_json", "validate_json", "validate_python"),
}
ELSEWHERE = {
    # Copies a project: it changes the ids inside the text and keeps what it does not know.
    "local_projects/copying.py",
}
#: What SQL takes out of the stored text. Each answers for what a later version may have put there.
IN_SQL = {
    # Hashes, and the revision a chart was made from, are said the same way by every version.
    # The spec, the kind and the first page go through `saved_work` before they are used.
    "research_chart_store.py",
    # The kind of a table, compared with those known here.
    "research_store.py",
    # Where a chart of another project was made, which only this module writes.
    "research_brought_charts.py",
    # The kinds of charts a project holds. The list leaves a kind it has no name for unnamed.
    "research_figure_store.py",
}
#: Who may say that a later version saved something.
NAMES_IT = {
    *("refusals.py", "saved_work.py"),
    *("engine/layers/__init__.py", "figure_spec.py"),
    # A project file, which this version could not have written.
    "project_file.py",
}


def modules() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if not name.startswith("local_migrations/"):
            yield name, ast.parse(path.read_text(encoding="utf-8"))


def stored(node: ast.AST, held: set[str]) -> bool:
    """Whether an expression names a column, or a variable that was given one."""
    return any(
        (isinstance(part, ast.Constant) and part.value in COLUMNS)
        or (isinstance(part, ast.Name) and part.id in held)
        for part in ast.walk(node)
    )


def reads(tree: ast.AST) -> list[int]:
    """The lines on which stored text is parsed."""
    held: set[str] = set()
    found = set()
    for scope in ast.walk(tree):
        if not isinstance(scope, ast.Module | ast.FunctionDef):
            continue
        held = set()
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr) and node.value:
                # What a call gives back is another thing than the text it was given.
                text = node.value
                if isinstance(text, ast.Call) and getattr(text.func, "id", "") == "str":
                    text = text.args[0]
                if isinstance(text, ast.Subscript) and stored(text.slice, set()):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    held |= {target.id for target in targets if isinstance(target, ast.Name)}
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            given = [*node.args, *(word.value for word in node.keywords)]
            if called in READERS and any(stored(argument, held) for argument in given):
                found.add(node.lineno)
    return sorted(found)


def test_nothing_else_parses_saved_work() -> None:
    found = {name: lines for name, tree in modules() if (lines := reads(tree))}
    assert set(found) == ELSEWHERE, f"Read it through saved_work.py: {found}"


def test_who_reads_saved_work_in_sql_is_known() -> None:
    column = re.compile(rf"json_(extract|each)\(\s*(\w+\.)?({'|'.join(COLUMNS)})\b")
    found = {
        name
        for name, tree in modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and column.search(node.value)
    }
    assert found == IN_SQL


def test_nothing_else_says_that_a_later_version_saved_it() -> None:
    named = {
        name
        for name, tree in modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "later_version"
    }
    assert named | {"refusals.py"} == NAMES_IT


@pytest.mark.parametrize(
    "line",
    [
        'json.loads(row["result_json"])',
        'from_json(row["plan_json"], cache_strings="all")',
        'FigureSpec.model_validate_json(store.revision(c, p, r)["spec_json"])',
        'ADAPTER.validate_json(data=row["spec_json"])',
        'text = row["header_json"]; json.loads(text)',
        'text = str(row["header_json"]); json.loads(text)',
    ],
)
def test_the_guard_sees_a_reader(line: str) -> None:
    assert reads(ast.parse(line)) == [1]
