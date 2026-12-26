"""Kill the whole program at random moments of a working session and compare what is there afterwards.

    python desktop/scripts/kill_acceptance.py <bundle> <new folder> [--seed 1] [--kills 20]

Needs psutil and the node_modules of V2.0/web. It starts the packaged runtime without its window
(headless_session.mjs) in a profile of its own below the new folder, and ends only the processes
that this start led to. The seed and the number of a round give the same work and the same moment
again. The summary is written to `kills.json` in the folder. A round is bad when the project does not
open, something saved is missing or warned about, or more than the last edit and the last second is lost.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
#: How long after the start of each kind of work the kill can come, in seconds.
SPANS = {"any": (0.5, 14), "save": (0, 3), "figure": (0, 4), "export": (0, 1.5), "checkpoint": (0, 0.6)}
KINDS = ["any", "save", "checkpoint", "figure", "any", "export", "save", "any", "checkpoint", "any"]
LEFTOVERS = ("*.new-*", ".labviz-upload-*", ".labviz-meta-*")


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    # The last line may still be on its way.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1] if line]


def tree(pid: int) -> list[psutil.Process]:
    """The process started here and all it led to; a process id that was used again has another time."""
    owner = psutil.Process(pid)
    if owner.ppid() != os.getpid():
        raise RuntimeError("Only what was started here may be ended")
    return [owner, *owner.children(recursive=True)]


def kill(processes: list[psutil.Process]) -> None:
    for process in processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    if psutil.wait_procs(processes, timeout=20)[1]:
        raise RuntimeError("A process of the session is still there")


def database(profile: Path) -> str:
    """The state of the database as the kill left it, read from a copy."""
    source = profile / "appdata/LabVizV23/data"
    with sqlite3.connect(":memory:") as copy:
        files = {name: (source / name).read_bytes() for name in ("labviz.db", "labviz.db-wal") if (source / name).exists()}
        folder = profile.parent / "database-copy"
        folder.mkdir(exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
        for name, data in files.items():
            (folder / name).write_bytes(data)
        read = sqlite3.connect(folder / "labviz.db")
        read.backup(copy)
        read.close()
        return str(copy.execute("PRAGMA integrity_check").fetchone()[0])


def lost(before: list[dict], project: str, state: dict, killed_at: float) -> dict:
    """The edits made before the kill that the opened project does not show."""
    steps: dict[int, dict] = {}
    for item in before:
        if item["event"] == "step" and item["project"] == project:
            steps[item["step"]] = {**steps.get(item["step"], {}), **item}
    ordered = [steps[number] for number in sorted(steps)]
    # An undo is seen only once it is done. The kill can come before that, so its state is worked out here:
    # what stood before the last edit that was not taken back. The figure has a history of its own.
    history, shown = [], None
    for item in ordered:
        if item["kind"] == "undo":
            earlier = history.pop() if history else None
            if item["state"] is None and earlier and shown:
                item["state"] = {**earlier, "figure": shown["figure"]}
        elif shown and not item["kind"].startswith("figure"):
            history.append(shown)
        shown = item["state"] or shown
    found = next((at for at in range(len(ordered) - 1, -1, -1) if ordered[at]["state"] == state), None)
    if found is None:
        return {"edits": None}
    missing = [item for item in ordered[found + 1:] if item["done"]]
    return {"edits": len(missing), "seconds": round((killed_at - missing[0]["at"]) / 1000, 3) if missing else 0.0,
            "kinds": [item["kind"] for item in missing]}


class Run:
    def __init__(self, bundle: Path, folder: Path, seed: int) -> None:
        self.bundle, self.folder, self.seed = bundle, folder, seed
        self.trial = folder / "session"
        self.node = str(bundle / "app/runtime/node/node.exe")
        self.environment = {**os.environ, "LABVIZ_TRIAL_ROOT": str(folder), "LABVIZ_TEST_PYTHON": sys.executable}

    def start(self, first: bool) -> subprocess.Popen:
        arguments = [self.node, str(ROOT / "desktop/scripts/headless_session.mjs"), "session", str(self.bundle), "600"]
        with (self.folder / "host.log").open("a", encoding="utf-8") as log:
            at = log.tell()
            host = subprocess.Popen([*arguments, *([] if first else ["--after-kill"])], env=self.environment, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=log, creationflags=HIDDEN)
        deadline = time.monotonic() + 200
        while '"ready":true' not in (self.folder / "host.log").read_text(encoding="utf-8")[at:]:
            if host.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("The program did not open: " + (self.folder / "host.log").read_text(encoding="utf-8")[at:][-1500:])
            time.sleep(0.1)
        return host

    def work(self, number: int, focus: str, new: bool, more: list[str] | None = None) -> subprocess.Popen:
        with (self.folder / "work.log").open("a", encoding="utf-8") as log:
            return subprocess.Popen([self.node, str(ROOT / "desktop/scripts/kill_session.mjs"), str(self.trial), str(self.seed), str(number), focus,
                                     *(["new"] if new else more or [])], stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=HIDDEN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=random.SystemRandom().randrange(1, 10**6))
    parser.add_argument("--kills", type=int, default=20)
    args = parser.parse_args()
    args.folder.mkdir(parents=True)
    run = Run(args.bundle.resolve(), args.folder.resolve(), args.seed)
    print("seed", args.seed, flush=True)
    log, rows, kept = run.trial / "steps.jsonl", [], {}
    killed_at, before = 0.0, []
    for number in range(args.kills + 1):
        last = number == args.kills
        focus = "none" if last else KINDS[number % len(KINDS)]
        chance = random.Random(f"{args.seed}-{number}")
        row = {"round": number, "kind": focus}
        host = run.start(first=number == 0)
        worker = run.work(number, focus, new=number % 5 == 0 and not last)
        try:
            deadline = time.monotonic() + 300
            delay = chance.uniform(*SPANS.get(focus, (0, 0)))
            begun = None
            while True:
                seen = lines(log)[len(before):]
                if begun is None:
                    begun = next((item["at"] for item in seen if (item["event"] == "work" if focus == "any" else item.get("kind") == focus and item["event"] == "begin")), None)
                if begun is not None and time.time() * 1000 >= begun + delay * 1000:
                    break
                if worker.poll() is not None:
                    if last and worker.returncode == 0:
                        break
                    raise RuntimeError("The work stopped by itself: " + json.dumps(seen[-1:])[:1600])
                if time.monotonic() > deadline:
                    raise RuntimeError("The moment did not come")
                time.sleep(0.005)
            processes = tree(host.pid)
        except BaseException:
            kill(tree(host.pid))
            worker.wait(60)
            raise
        found = next((item for item in lines(log)[len(before):] if item["event"] == "found"), None)
        if found:
            # What the kill before this one left behind.
            result = rows[-1]
            result |= {"opened": True, "openedMs": found["opened"], "warning": found["warning"], **lost(before, found["project"], found["state"], killed_at)}
            result["savedMissing"] = [name for name, digest in kept.items() if found["files"].get(name) != digest]
            result["savedChecked"] = len(kept)
            if result["edits"] is None:
                result["shown"] = found["state"]
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if last:
            kill(processes)
            break
        moment = time.time() * 1000
        kill(processes)
        row["killMs"] = round(time.time() * 1000 - moment)
        worker.wait(60)
        before, killed_at = lines(log), moment
        # What was told as saved before the kill has to stay as it is.
        for item in before:
            if item["event"] in ("saved", "found") and item["at"] < moment:
                kept |= item["files"]
        profile = run.trial / "profile"
        row |= {"afterStartS": round(delay, 3), "during": next((item.get("kind") or item["event"] for item in reversed(before) if item["at"] <= moment and item["event"] != "ended"), None),
                "database": database(profile), "leftovers": sorted(path.name for pattern in LEFTOVERS for path in profile.rglob(pattern))}
        rows.append(row)
        (args.folder / "kills.json").write_text(json.dumps({"seed": args.seed, "kills": rows}, indent=1), encoding="utf-8")
    (args.folder / "kills.json").write_text(json.dumps({"seed": args.seed, "kills": rows}, indent=1), encoding="utf-8")
    bad = [row for row in rows if not row.get("opened") or row["edits"] is None or (row["edits"] > 1 and row["seconds"] > 1) or row["savedMissing"] or row["warning"] or row["database"] != "ok"]
    print(json.dumps({"seed": args.seed, "kills": len(rows), "bad": [row["round"] for row in bad],
                      "mostSecondsLost": max(row["seconds"] for row in rows if row.get("edits") is not None) if rows else None}))
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
