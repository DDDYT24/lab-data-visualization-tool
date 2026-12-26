"""Run one part of the API tests, so that several machines can share them.

python scripts/test_part.py 2/4 [--without FILE ...] [pytest options]

Every test file belongs to exactly one part. The seconds in tests/part_seconds.json only keep the
parts even: a file that is missing there still runs.
"""

import json
import subprocess
import sys
from pathlib import Path

API = Path(__file__).resolve().parents[1]
TESTS = API / "tests"


def split(files: list[str], count: int, seconds: dict[str, float]) -> list[list[str]]:
    usual = sum(seconds.values()) / len(seconds) if seconds else 1.0
    parts: list[list[str]] = [[] for _ in range(count)]
    load = [0.0] * count
    for name in sorted(files, key=lambda name: (-seconds.get(name, usual), name)):
        emptiest = load.index(min(load))
        parts[emptiest].append(name)
        load[emptiest] += seconds.get(name, usual)
    return [sorted(part) for part in parts]


def main() -> int:
    number, count = (int(value) for value in sys.argv[1].split("/"))
    options = sys.argv[2:]
    files = {path.relative_to(TESTS).as_posix() for path in TESTS.rglob("test_*.py")}
    while "--without" in options:
        at = options.index("--without")
        files.remove(options[at + 1])  # a name that is not there is a mistake, not a wish
        del options[at : at + 2]
    seconds = json.loads((TESTS / "part_seconds.json").read_text(encoding="utf-8"))
    part = split(sorted(files), count, seconds)[number - 1]
    print(f"part {number} of {count}: {len(part)} of {len(files)} files", flush=True)
    return subprocess.call(
        [sys.executable, "-m", "pytest", *options, *(f"tests/{name}" for name in part)], cwd=API
    )


if __name__ == "__main__":
    sys.exit(main())
