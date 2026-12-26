"""Draw the finished figures of the home screen's examples with the code that makes the projects.

Run it again whenever `example_projects.json` or the look of new charts changes. A test compares
the digest written beside the pictures with that file.
"""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from labviz_api.config import Settings  # noqa: E402
from labviz_api.main import create_app  # noqa: E402
from labviz_api.table_projects import EXAMPLES_PATH  # noqa: E402

DESTINATION = API_ROOT.parent / "web" / "public" / "examples"
#: A card is at most 320 px wide; twice that for dense screens.
WIDTH = 640
API = "/api/v1"


def examples_digest() -> str:
    text = EXAMPLES_PATH.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def drawing(client: TestClient, slug: str, locale: str) -> bytes:
    created = client.post(f"{API}/examples/{slug}/projects", json={"locale": locale})
    created.raise_for_status()
    for _ in range(1200):
        [project] = [
            item
            for item in client.get(f"{API}/projects").json()["projects"]
            if item["id"] == created.json()["projectId"]
        ]
        # A figure is drawn after its charts.
        if project["thumbnailUrl"] and project["view"] == VIEWS[slug]:
            url = API + project["thumbnailUrl"].partition(API)[2].partition("?")[0]
            return bytes(client.get(url).raise_for_status().content)
        time.sleep(0.05)
    raise TimeoutError(slug)


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(
            database_path=Path(folder) / "examples.db",
            object_storage_root=Path(folder) / "objects",
            allowed_origins=("http://127.0.0.1:3000",),
            public_web_url="http://127.0.0.1:3000",
            local_access_key=key,
        )
        with TestClient(create_app(settings)) as client:
            unlocked = client.post(f"{API}/local/session", headers={"X-LabViz-Local-Key": key})
            unlocked.raise_for_status()
            VIEWS.update(
                (item["slug"], item["view"])
                for item in client.get(f"{API}/examples").json()["examples"]
            )
            for slug in VIEWS:
                for locale in ("en", "zh"):
                    with Image.open(io.BytesIO(drawing(client, slug, locale))) as image:
                        picture = image.convert("RGB")
                    picture.thumbnail((WIDTH, 4000), Image.Resampling.LANCZOS)
                    target = DESTINATION / f"{slug}-{locale}.webp"
                    picture.save(target, quality=88, method=6)
                    print(f"{target.name}: {picture.size}, {target.stat().st_size} bytes")
    record = {"examplesSha256": examples_digest()}
    (DESTINATION / "source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


VIEWS: dict[str, str] = {}

if __name__ == "__main__":
    main()
