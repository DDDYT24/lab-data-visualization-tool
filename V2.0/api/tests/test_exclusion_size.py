"""More exclusions than the plan's form field holds: a refusal with a code, not the parser's."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_research_api import project, settings, unlock

from labviz_api.main import create_app
from labviz_api.research_preparation import parse_sources


def plan(exclusions: list[dict[str, str]]) -> dict[str, str]:
    return {"plan": json.dumps({"mapping": {"value": "v"}, "exclusions": exclusions})}


def test_the_refusal_of_too_many_exclusions_has_a_code(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        project_id = project(client)
        url = f"/api/v1/projects/{project_id}/research/preview"
        payload = ("v\n" + "\n".join(str(value) for value in range(14_000))).encode()
        files = {"files": ("a.csv", payload)}
        rows = parse_sources(project_id, [("a.csv", payload)])["rows"]
        exclusions = [{"observationId": row["id"], "reason": "Outlier"} for row in rows]

        refused = client.post(url, data=plan(exclusions), files=files)
        assert refused.status_code == 422
        assert refused.json() == {
            "code": "exclusion-size",
            "message": "The exclusions and their reasons exceed 1 MB.",
            "params": {},
        }
        # A few with long reasons are too large as well.
        long = [exclusion | {"reason": "x" * 2000} for exclusion in exclusions[:600]]
        assert client.post(url, data=plan(long), files=files).json()["code"] == "exclusion-size"

        taken = client.post(url, data=plan(exclusions[:12_000]), files=files)
        assert taken.status_code == 200, taken.text
        assert taken.json()["data"]["summary"]["excluded"] == 12_000


@pytest.mark.parametrize(
    ("content_type", "content"),
    [("multipart/form-data", b"x"), ("multipart/form-data; boundary=b", b"not a form")],
)
def test_another_broken_form_is_not_called_that(
    tmp_path: Path, content_type: str, content: bytes
) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        unlock(client)
        url = f"/api/v1/projects/{project(client)}/research/preview"
        response: Any = client.post(url, content=content, headers={"Content-Type": content_type})
        assert response.status_code == 400
        assert "code" not in response.json()
