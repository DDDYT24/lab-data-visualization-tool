"""The layers of `labviz_api`: a module imports its own layer or a lower one, and never in a circle.

A new module fails here until it stands in `LAYERS`. An import inside a function counts like any
other; one under `TYPE_CHECKING` does not. That importing a module also runs the `__init__` of
its package is left out.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "labviz_api"

# Lowest layer first. A folder stands for all its modules; a longer name wins over its folder.
LAYERS: dict[str, tuple[str, ...]] = {
    # Settings, refusals and small tools that know nothing of charts or projects.
    "base": (
        "cancellation",
        "config",
        "dates",
        "error_origin",
        "installed_profile",
        "persistence_types",
        "rate_limits",
        "refusals",
        "scientific_imports",
        "share_tokens",
    ),
    # What a request, a project file and both renderers agree on.
    "contracts": (
        "cleaning_recipe",
        "models",
        "project_spec",
        "render_contract",
        "research_styles",
        "sample_catalog",
    ),
    # Statistics, fits and the registry of chart kinds.
    "engine": ("engine",),
    # From a table to a finished plan. The research contract and FigureSpec stand here because
    # they take their allowed values from the registries of the engine.
    "compute": (
        "analysis_memo",
        "chart_notes",
        "figure_spec",
        "line_runs",
        "plan_axes",
        "plan_classic",
        "plan_notes",
        "plan_ticks",
        "prism_files",
        "processing",
        "render_plan",
        "research_charts",
        "research_contract",
        "research_count_chart",
        "research_figure_moves",
        "research_preparation",
        "research_strip",
        "research_survival_chart",
        "research_tables",
        "research_tests",
        "research_trace",
        "result_difference",
        "saved_work",
        "table_changes",
        "table_charts",
        "table_labels",
        "table_proposal",
        "table_rules",
        "workbook_archive",
        "workbook_files",
        "workbook_rows",
        "workflow_template",
    ),
    # From a plan to a file, and what is measured on the drawing.
    "render": (
        "classic_chart_render",
        "clear_layout",
        "label_markup",
        "panel_texts",
        "plan_names",
        "preflight",
        "render_fonts",
        "render_plan_draw",
        "research_chart_render",
        "research_figure_render",
        "research_preview",
        "research_raster",
        "research_svg_backend",
        "research_tiff",
        "turned_axes",
    ),
    # Databases, stored objects and their file formats.
    "storage": (
        "artifacts",
        "daily_copies",
        "db",
        "local_migrations",
        "local_projects",
        "local_schema",
        "parquet",
        "persistence",
        "repository",
        "project_file_store",
        "research_brought_charts",
        "research_chart_store",
        "research_dataset",
        "research_figure_store",
        "research_output_store",
        "research_panel_headers",
        "research_store",
        "research_template_store",
        "source_data",
        "storage",
    ),
    # Work that joins calculation, drawing and storage.
    "services": (
        "auth",
        "daily_backup",
        "export_process",
        "figure_redraw",
        "output_workbook",
        "project_file",
        "reproduce",
        "reproduction_bundle",
        "research_chart_draft",
        "research_figure_board",
        "research_figure_draft",
        "research_figure_jobs",
        "research_figure_work",
        "research_figure_sources",
        "research_new_chart",
        "research_outputs",
        "research_reuse",
        "runtime_health",
        "table_projects",
        "workbook_changes",
        "workers",
    ),
    # HTTP routes and the programs that are started.
    "entry": (
        "auth_routes",
        "classic_import",
        "classic_routes",
        "client_identity",
        "desktop_data",
        "desktop_lifecycle",
        "export_routes",
        "installed_lifecycle",
        "installed_server",
        "http_access",
        "http_answers",
        "http_problems",
        "main",
        "problem_log",
        "project_file_routes",
        "project_routes",
        "research_chart_routes",
        "research_figure_routes",
        "research_reuse_routes",
        "research_routes",
        "research_work",
        "share_routes",
        "source_data_routes",
        "system_routes",
        "table_project_routes",
        "upkeep",
        "workbook_routes",
        "workers.cli",
    ),
}
INNER_LAYERS = ("base", "contracts", "engine", "compute")
FRAMEWORKS = {
    "boto3",
    "botocore",
    "fastapi",
    "matplotlib",
    "psycopg",
    "sqlalchemy",
    "starlette",
}
# Functions that import the module their first argument names.
LOADERS = {"desktop_module", "import_module", "scientific_module"}

RUNS_MAINTENANCE = "cleanup_expired and object recovery run the worker handlers in the store"
# Imports that still break the rule, each with its reason. Remove a line with its import; add none.
REMAINING: dict[tuple[str, str], str] = {
    ("persistence.postgres", "workers.garbage_collection"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.leases"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.lifecycle"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.metadata_cleanup"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.reconciliation"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.runner"): RUNS_MAINTENANCE,
    ("persistence.postgres", "workers.safety"): RUNS_MAINTENANCE,
}

# A statement as it is written here: keywords in capitals, names in small letters.
STATEMENT = re.compile(
    r"\bSELECT\s.*\bFROM\b|\b(INSERT|REPLACE)\s(OR\s[A-Z]+\s)?INTO\b|\bUPDATE\s+\w+\s+SET\b"
    r"|\bDELETE\s+FROM\b|\b(CREATE|ALTER|DROP)\s(TABLE|INDEX)\b"
    r"|\bBEGIN IMMEDIATE\b|\bPRAGMA\s",
    re.DOTALL,
)
OWNS_THE_FILE = "works on the database file itself, before the service or without it"
ONE_DOOR = "asks what is open and drawn for the desktop; moves down with the one door of 2.9.2 M4"
MAINTENANCE = "PostgreSQL maintenance, which moves down together with REMAINING"
# What a module above storage still does with the database, each with its reason.
DATABASE_ABOVE_STORAGE: dict[str, tuple[set[str], str]] = {
    "desktop_lifecycle": ({"import", "connect", "execute", "statement"}, ONE_DOOR),
    "installed_lifecycle": ({"import", "connect", "execute", "statement"}, OWNS_THE_FILE),
    "http_problems": ({"import"}, "names sqlite3.Error to answer when the disk or the file fails"),
    "upkeep": ({"import"}, "names sqlite3.Error to start on a full disk too"),
    "persistence_types": ({"import"}, "tells a full disk by the class and code of the error"),
    "workers.garbage_collection": ({"import"}, MAINTENANCE),
    "workers.leases": ({"import", "execute"}, MAINTENANCE),
    "workers.metadata_cleanup": ({"import", "execute"}, MAINTENANCE),
    "workers.lifecycle": ({"import"}, MAINTENANCE),
    "workers.orphan_staging": ({"import"}, MAINTENANCE),
    "workers.reconciliation": ({"import"}, MAINTENANCE),
}


def package_modules(package: Path) -> dict[str, Path]:
    """Every module by its name inside the package; the package itself has none and is left out."""
    named = {}
    for path in package.rglob("*.py"):
        parts = path.relative_to(package).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name:
            named[name] = path
    return named


def imported_names(path: Path, package: Path) -> Iterator[str]:
    """The full name of everything a file imports when it runs, inside functions too."""

    def visit(node: ast.AST) -> Iterator[str]:
        if isinstance(node, ast.If) and ast.unparse(node.test).endswith("TYPE_CHECKING"):
            for otherwise in node.orelse:
                yield from visit(otherwise)
            return
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = [node.module] if node.module else []
            if node.level:
                folder = path.parents[node.level - 1].relative_to(package.parent)
                base = [*folder.parts, *base]
            yield from (".".join([*base, alias.name]) for alias in node.names)
        elif isinstance(node, ast.Call) and node.args:
            called = ast.unparse(node.func).rpartition(".")[2]
            named = node.args[0]
            if called in LOADERS and isinstance(named, ast.Constant):
                yield str(named.value)
        for child in ast.iter_child_nodes(node):
            yield from visit(child)

    return visit(ast.parse(path.read_text(encoding="utf-8")))


def import_graph(package: Path) -> dict[str, set[str]]:
    """The modules of the package each module imports."""
    modules = package_modules(package)
    graph: dict[str, set[str]] = {}
    for name, path in modules.items():
        graph[name] = set()
        for full in imported_names(path, package):
            if not full.startswith(package.name + "."):
                continue
            target = full.removeprefix(package.name + ".")
            while target and target not in modules:
                target = target.rpartition(".")[0]
            if target and target != name:
                graph[name].add(target)
    return graph


def layer_of(module: str) -> str | None:
    """The layer that names the module, or else the nearest folder above it."""
    name = module
    while name:
        for layer, members in LAYERS.items():
            if name in members:
                return layer
        name = name.rpartition(".")[0]
    return None


def upward_imports(graph: dict[str, set[str]]) -> set[tuple[str, str]]:
    order = {layer: rank for rank, layer in enumerate(LAYERS)}
    return {
        (module, target)
        for module, targets in graph.items()
        for target in targets
        if order[layer_of(module) or "base"] < order[layer_of(target) or "base"]
    }


def database_use(path: Path, package: Path) -> set[str]:
    """How a module touches a database: by import, connection, call or the text of a statement."""
    used, texts = set(), []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Also under TYPE_CHECKING: who names the type of a connection is handed one.
    named = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    named |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    named |= set(imported_names(path, package))
    if {name.partition(".")[0] for name in named} & {"sqlite3", "sqlalchemy", "psycopg"}:
        used.add("import")
    if any(name.endswith(".local_schema.connect") for name in named):
        used.add("connect")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = ast.unparse(node.func).rpartition(".")[2]
            if called == "connect":
                used.add("connect")
            elif called in {"execute", "executemany", "executescript"}:
                used.add("execute")
        elif isinstance(node, ast.JoinedStr):
            texts.append(
                "".join(
                    str(part.value) if isinstance(part, ast.Constant) else "x"
                    for part in node.values
                )
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            texts.append(node.value)
    if any(STATEMENT.search(text) for text in texts):
        used.add("statement")
    return used


def import_cycle(graph: dict[str, set[str]]) -> list[str]:
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        # graphlib names a cycle from the imported module to its importer.
        return list(reversed(error.args[1]))
    return []


def test_every_module_stands_in_one_layer() -> None:
    modules = package_modules(PACKAGE)
    listed = [name for members in LAYERS.values() for name in members]
    assert len(listed) == len(set(listed)), "A module is listed in two layers."
    assert set(listed) <= set(modules), "LAYERS names a module that does not exist."
    missing = sorted(name for name in modules if layer_of(name) is None)
    assert not missing, f"Add {missing} to the right layer in LAYERS, tests/test_layers.py."


def test_a_module_imports_only_its_own_layer_or_a_lower_one() -> None:
    upward = upward_imports(import_graph(PACKAGE)) - set(REMAINING)
    found = [
        f"{module} ({layer_of(module)}) imports {target} ({layer_of(target)})"
        for module, target in sorted(upward)
    ]
    assert not found, "Move the shared part down instead:\n" + "\n".join(found)


def test_no_module_imports_itself_through_others() -> None:
    graph = import_graph(PACKAGE)
    for module, target in REMAINING:
        graph[module].discard(target)
    cycle = import_cycle(graph)
    assert not cycle, "Import cycle: " + " -> ".join(cycle)


def test_the_remaining_imports_are_still_there_and_still_break_the_rule() -> None:
    graph = import_graph(PACKAGE)
    upward = upward_imports(graph)
    for module, target in REMAINING:
        edge = f"{module} -> {target}"
        assert target in graph.get(module, set()), f"{edge} is gone: remove it from REMAINING."
        excused = set(REMAINING) - {(module, target)}
        others = {
            name: {other for other in targets if (name, other) not in excused}
            for name, targets in graph.items()
        }
        assert (module, target) in upward or import_cycle(others), (
            f"{edge} breaks no rule any more: remove it from REMAINING."
        )


def test_the_inner_layers_know_no_framework() -> None:
    found = {
        name: sorted(used)
        for name, path in package_modules(PACKAGE).items()
        if layer_of(name) in INNER_LAYERS
        and (used := {n.partition(".")[0] for n in imported_names(path, PACKAGE)} & FRAMEWORKS)
    }
    assert not found, f"Web, database and drawing libraries belong in outer layers: {found}"


def test_only_storage_speaks_to_the_database() -> None:
    found = {
        name: used
        for name, path in package_modules(PACKAGE).items()
        if layer_of(name) != "storage" and (used := database_use(path, PACKAGE))
    }
    excused = {name: allowed for name, (allowed, _) in DATABASE_ABOVE_STORAGE.items()}
    assert found == excused, (
        "Give the module a function of the storage layer to call instead. "
        "A line of DATABASE_ABOVE_STORAGE that is no longer true goes."
    )


def test_storage_hands_out_no_connection_under_another_name() -> None:
    handed = {
        f"{name}.{node.name}"
        for name, path in package_modules(PACKAGE).items()
        if layer_of(name) == "storage"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef)
        and node.returns is not None
        and re.search(r"\b(Connection|Session)\b", ast.unparse(node.returns))
    }
    # The PostgreSQL maintenance in `workers` takes the session until it moves down.
    assert handed == {"local_schema.connect", "research_store.connect", "db.session.session"}


def test_the_reader_finds_a_statement_and_a_connection(tmp_path: Path) -> None:
    planted = [
        ("import", "def later():\n    from sqlalchemy import text\n"),
        ("import", "if TYPE_CHECKING:\n    from sqlite3 import Connection\n"),
        ("import", "import psycopg\n"),
        ("connect", "with store.connect() as c:\n    pass\n"),
        ("connect", "from labviz_api.local_schema import connect as opened\n"),
        ("execute", "rows = c.executemany(text, rows)\n"),
        ("statement", "text = (f'SELECT {columns} '\n    'FROM projects WHERE id=?')\n"),
        ("statement", "text = f'UPDATE {table} SET title=?'\n"),
        ("statement", "text = 'REPLACE INTO projects (id) VALUES (?)'\n"),
    ]
    for kind, code in planted:
        path = tmp_path / "sample.py"
        path.write_text(code, encoding="utf-8")
        assert database_use(path, tmp_path) == {kind}
    path.write_text('"""Select a sheet from the file, then update it."""\n', encoding="utf-8")
    assert not database_use(path, tmp_path)


def test_the_reader_finds_every_import_that_runs(tmp_path: Path) -> None:
    package = tmp_path / "sample"
    (package / "inner").mkdir(parents=True)
    for name in ("__init__", "typed", "loaded", "lazy", "inner/__init__", "inner/deep"):
        (package / f"{name}.py").write_text("", encoding="utf-8")
    (package / "inner" / "user.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "from . import deep\n"
        "if TYPE_CHECKING:\n"
        "    from ..typed import Name\n"
        "else:\n"
        "    Name = scientific_module('matplotlib')\n"
        "    import sample.loaded\n"
        "def later():\n"
        "    from ..lazy import thing\n",
        encoding="utf-8",
    )
    graph = import_graph(package)
    assert graph["inner.user"] == {"inner.deep", "loaded", "lazy"}
    assert "matplotlib" in set(imported_names(package / "inner" / "user.py", package))
    assert not import_cycle(graph)
    graph["lazy"] = {"inner.user"}
    assert set(import_cycle(graph)) == {"inner.user", "lazy"}
