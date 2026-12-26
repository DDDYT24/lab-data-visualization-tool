"""Saved charts, figures, templates and table recipes are read in one place."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "labviz_api"
#: Where the four are stored, and the first page kept beside a chart.
COLUMNS = {"result_json", "spec_json", "header_json", "plan_json", "first_page"}
READERS = {"loads", "from_json", "model_validate", "model_validate_json"}
ELSEWHERE = {
    # Copies a project: it changes the ids inside the text and has to keep what it does not know.
    "repository.py",
}
#: Who may say that a later version saved something.
NAMES_IT = {"refusals.py", "saved_work.py", "engine/layers/__init__.py"}


def modules() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if not name.startswith("local_migrations/"):
            yield name, ast.parse(path.read_text(encoding="utf-8"))


def reads(tree: ast.AST) -> list[int]:
    """The lines on which stored text is parsed."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func.attr if isinstance(node.func, ast.Attribute) else None
        called = node.func.id if isinstance(node.func, ast.Name) else called
        given = {
            part.value
            for argument in node.args
            for part in ast.walk(argument)
            if isinstance(part, ast.Constant)
        }
        if called in READERS and given & COLUMNS:
            found.append(node.lineno)
    return found


def test_nothing_else_parses_saved_work() -> None:
    found = {name: lines for name, tree in modules() if (lines := reads(tree))}
    assert set(found) == ELSEWHERE, f"Read it through saved_work.py: {found}"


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
    ],
)
def test_the_guard_sees_a_reader(line: str) -> None:
    assert reads(ast.parse(line)) == [1]
