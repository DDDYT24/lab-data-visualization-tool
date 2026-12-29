"""The workbook of a package tells the numbers of fits and peaks as rows, as they are stored."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from test_figure_layout import figure
from test_peak_charts import GAUSSIAN, table
from test_research_api import project, settings, unlock
from test_research_chart_api import applied
from test_research_outputs import preview_output, save_chart

from labviz_api.main import create_app


def near(stored: Any) -> Any:
    """Numbers of a workbook keep 16 digits."""
    return pytest.approx(stored, rel=1e-15)


def test_fits_and_peaks_are_rows_of_the_workbook(tmp_path: Path) -> None:
    specs: list[dict[str, Any]] = [
        {"kind": "peaks", "peakFit": GAUSSIAN},
        {"kind": "xy", "fit": {"model": "linear"}},
        {"kind": "xy"},
    ]
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        identifier = project(client)
        base = f"/api/v1/projects/{identifier}/research"
        columns = {"mapping": {"value": "v", "x": "shift"}}
        revision = applied(client, identifier, table().encode(), columns)
        charts = [save_chart(client, base, revision, spec) for spec in specs]
        spec = figure([one["id"] for one in charts], "ABC", layout={"rows": 1, "cols": 3})
        board = client.post(base + "/figure-boards", json=spec).json()["id"]
        output = preview_output(client, base, board)
        saved = client.post(
            base + "/outputs",
            json={"token": output["token"], "notes": output["notes"], "reviewedIncludedData": True},
        )
        assert saved.status_code == 200, saved.text
        download = client.get(base + f"/outputs/{saved.json()['id']}/download")
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        book = load_workbook(io.BytesIO(archive.read("Source Data.xlsx")), read_only=True)
        stored = [json.loads(archive.read(f"panels/{name}-analysis.json")) for name in "AB"]
    sheets = {name: [list(row) for row in book[name].iter_rows(values_only=True)] for name in "ABC"}

    def below(name: str, title: str) -> list[list[Any]]:
        start = next(i for i, row in enumerate(sheets[name]) if row[:1] == [title])
        return sheets[name][start:]

    (title, head, *rows), fitted = below("A", "Peaks"), stored[0]["peakFit"]
    assert title[:3] == ["Peaks", "gaussian", "line"]
    assert head[:4] == ["peak", "parameter", "estimate", "se"]
    first, second = fitted["components"]
    told = {(row[0], row[1]): row[2:4] for row in rows}
    assert told[1, "centre"] == near([first["centre"]["estimate"], first["centre"]["se"]])
    assert told[2, "area"] == near([second["area"]["estimate"], second["area"]["se"]])
    assert told[1, "share of the area"][0] == near(first["share"])

    (title, head, *rows), fits = below("B", "Fit parameters"), stored[1]["fits"]
    (curve,) = fits["curves"]
    assert title[1] == "linear"
    assert head[:7] == ["group", "parameter", "estimate", "se", "lower", "upper", "confidence"]
    for row, one in zip(rows, curve["parameters"], strict=False):
        assert row[1] == one["name"]
        assert row[2:7] == near([one[key] for key in ("estimate", "se", "lower", "upper")] + [0.95])
    assert rows[len(curve["parameters"])][1:3] == ["R²", near(curve["r2"])]
    assert not any(row[:1] in (["Peaks"], ["Fit parameters"]) for row in sheets["C"])
