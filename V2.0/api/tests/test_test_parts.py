"""The parts CI runs on several machines are together all test files, each once."""

import json

import pytest

from scripts.test_part import TESTS, split

FILES = sorted(path.relative_to(TESTS).as_posix() for path in TESTS.rglob("test_*.py"))
SECONDS = json.loads((TESTS / "part_seconds.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("seconds", [SECONDS, {}], ids=["timed", "untimed"])
def test_every_file_is_in_exactly_one_part(count: int, seconds: dict[str, float]) -> None:
    parts = split(FILES, count, seconds)
    assert len(parts) == count and all(parts)
    assert sorted(name for part in parts for name in part) == FILES


def test_a_file_without_seconds_still_runs_and_a_removed_one_does_not_matter() -> None:
    parts = split(["test_new.py", "test_a.py"], 2, {"test_a.py": 5, "test_gone.py": 90})
    assert sorted(name for part in parts for name in part) == ["test_a.py", "test_new.py"]


def test_the_noted_seconds_keep_the_parts_even() -> None:
    parts = split(FILES, 4, SECONDS)
    loads = [sum(SECONDS.get(name, 0) for name in part) for part in parts]
    assert max(loads) <= 1.25 * sum(loads) / len(loads)
