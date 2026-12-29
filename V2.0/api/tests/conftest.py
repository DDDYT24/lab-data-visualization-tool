"""What every test of the service shares."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from labviz_api.export_process import ExportProcess


@pytest.fixture(autouse=True)
def exports_here(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw exports in the test's own process: a start takes seconds, and a test that puts another
    function in the place of the drawing can do so here only. `export_process` asks for the real
    one."""
    if request.node.get_closest_marker("export_process"):
        return

    def run(self: Any, token: Any, function: Callable[..., Any], *args: Any, **options: Any) -> Any:
        if token is not None:
            options["cancellation"] = token
        return function(*args, **options)

    monkeypatch.setattr(ExportProcess, "run", run)
    monkeypatch.setattr(ExportProcess, "warm", lambda self: None)
