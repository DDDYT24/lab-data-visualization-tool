"""Compare two saved figures by what they state and draw, not by their identities.

A figure made by a template has its own revisions and charts, and revision ids enter the plan hash.
Here ids are named by place, and hashes and times left out; everything else must be equal.
"""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi.testclient import TestClient

from labviz_api import saved_work
from labviz_api.figure_spec import layer_ids

IDENTITY = re.compile(r"(sha256|hash|createdat)$", re.IGNORECASE)


def without_identities(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_identities(v) for k, v in value.items() if not IDENTITY.search(k)}
    if isinstance(value, list):
        return [without_identities(item) for item in value]
    return value


def figure_content(client: TestClient, base: str, board: str) -> dict[str, Any]:
    """A saved figure's spec, results and plans, with ids named by place."""
    saved = client.get(f"{base}/figure-boards/{board}")
    assert saved.status_code == 200, saved.text
    body = saved.json()
    spec = saved_work.figure(json.dumps(body["spec"]))
    keys = list(dict.fromkeys(key for stack in layer_ids(spec) for key in stack))
    results = [client.get(f"{base}/charts/{key}").json() for key in keys]
    revisions = list(dict.fromkeys(result["revisionId"] for result in results))
    names = {
        board: "board",
        **{key: f"chart-{i}" for i, key in enumerate(keys)},
        **{key: f"revision-{i}" for i, key in enumerate(revisions)},
    }
    labels = [panel["label"] for panel in body["panels"]]
    content = {
        "spec": body["spec"],
        "results": results,
        "plans": [client.get(f"{base}/figure-boards/{board}/plans/{a}").json() for a in labels],
    }
    text = json.dumps(without_identities(content), ensure_ascii=False)
    for key, name in names.items():
        # Footers show the start of an id.
        for shown in (key, key[:16], key[:12], key[:8]):
            text = text.replace(shown, name)
    return dict(json.loads(text))
