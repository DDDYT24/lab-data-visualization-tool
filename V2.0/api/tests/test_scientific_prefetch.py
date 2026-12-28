from __future__ import annotations

import importlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock

from labviz_api import main, project_routes, scientific_imports


@pytest.fixture
def imported(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    names: list[str] = []
    monkeypatch.setattr(scientific_imports, "_prefetched", set())
    monkeypatch.setattr(importlib, "import_module", names.append)
    return names


def join_prefetch() -> None:
    for thread in threading.enumerate():
        if thread.name == "labviz-prefetch":
            thread.join(5)


def test_desktop_mode_imports_fit_modules_once_in_the_background(
    monkeypatch: pytest.MonkeyPatch, imported: list[str]
) -> None:
    monkeypatch.setenv("LABVIZ_DESKTOP_MODE", "1")

    scientific_imports.prefetch()
    scientific_imports.prefetch()
    join_prefetch()

    assert imported == ["scipy.stats"]


def test_server_mode_leaves_imports_to_first_use(
    monkeypatch: pytest.MonkeyPatch, imported: list[str]
) -> None:
    monkeypatch.delenv("LABVIZ_DESKTOP_MODE", raising=False)

    scientific_imports.prefetch()
    join_prefetch()

    assert imported == []


def test_the_desktop_service_starts_without_the_calculation_libraries(tmp_path: Path) -> None:
    """Loading them took a third of the start; ``prefetch`` gets them later."""
    heavy = ("scipy", "openpyxl", "matplotlib")
    code = f"import sys, labviz_api.main; print([n for n in {heavy} if n in sys.modules])"
    loaded = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        env={
            **os.environ,
            "LABVIZ_DESKTOP_MODE": "1",
            "LABVIZ_DATABASE_PATH": str(tmp_path / "labviz.db"),
            "LABVIZ_OBJECT_STORAGE_ROOT": str(tmp_path / "objects"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "[]"


def test_the_start_screen_or_an_opened_project_loads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    with TestClient(main.create_app(settings(tmp_path))) as client:
        unlock(client)
        opened = project(client)
        monkeypatch.setattr(project_routes, "prefetch", lambda: calls.append("prefetch"))
        for path in ("/api/v1/projects", f"/api/v1/projects/{opened}"):
            assert client.get(path).status_code == 200
            assert calls.pop() == "prefetch"
