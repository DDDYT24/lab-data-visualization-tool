"""Work with the program for a long time and say whether its memory grows without end.

    python desktop/scripts/long_session.py <bundle> <new folder> [--minutes 240] [--seed 1] [--idle workbook.xlsx]

Runs by itself: the packaged runtime without its window, in a profile of its own below the new
folder, with edits, chart types, saves, figures, exports, undo and new projects one after another.
With --idle it then links the workbook to the last project, touches nothing for a minute and
counts the processor time. Needs psutil and the node_modules of V2.0/web. What was measured is in
`long.json`, each quarter-second in `session/resources.jsonl`, each turn in `session/steps.jsonl`.

The browser is driven by a debugger, which keeps every answer of the server in the page's process:
that process grows by it. What the page itself holds is under `page`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kill_acceptance import Run, kill, lines, tree

MB = 1e6


def series(resources: Path) -> dict[str, list[tuple[float, float, float]]]:
    """For each process of the program: time, private memory in MB, and percent of one processor."""
    found: dict[str, list[tuple[float, float, float]]] = {}
    with resources.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            sample = json.loads(line)
            for item in sample["processes"]:
                found.setdefault(f"{item['name']} {item['pid']}", []).append((sample["utcSeconds"], item["privateCommitBytes"] / MB, item["cpuPercentOneCore"] or 0.0))
    return found


def growth(points: list[tuple[float, float]]) -> dict:
    """The medians of the four quarters of the time, and the slope over the last half in units an hour."""
    begin, end = points[0][0], points[-1][0]
    quarter = (end - begin) / 4
    medians = [round(statistics.median([value for at, value in points if begin + index * quarter <= at <= begin + (index + 1) * quarter] or [0]), 1) for index in range(4)]
    late = [(at / 3600, value) for at, value in points if at >= begin + 2 * quarter]
    slope = statistics.linear_regression(*zip(*late, strict=True)).slope if len({at for at, _ in late}) > 1 else 0.0
    return {"quarters": medians, "perHour": round(slope, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--minutes", type=float, default=240)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--idle", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True)
    run = Run(args.bundle.resolve(), args.folder.resolve(), args.seed)
    host = run.start(first=True)
    result: dict = {"seed": args.seed, "minutes": args.minutes}
    try:
        worker = run.work(0, "long", new=False, more=[str(args.minutes * 60)])
        code = worker.wait(args.minutes * 60 + 900)
        steps = lines(run.trial / "steps.jsonl")
        turns = [item for item in steps if item["event"] == "turn"]
        time.sleep(2)
        # The draft of the last edits has to be on the disk however long the session was.
        result["draftSecondsAfterLastEdit"] = round((run.trial / "profile/session/checkpoint.json").stat().st_mtime - max(item["at"] for item in steps if item["event"] == "step") / 1000, 1)
        if code or len(turns) < 8:
            result["ended"] = steps[-1]
        else:
            begin, end = turns[0]["at"] / 1000, turns[-1]["at"] / 1000
            result |= {"turns": len(turns), "edits": turns[-1]["step"], "saves": sum(item["event"] == "saved" for item in steps),
                       "projects": sum(item["event"] == "project" for item in steps),
                       "page": {name: growth([(item["at"] / 1000, item[name]) for item in turns]) for name in ("heapMb", "nodes", "documents", "jsEventListeners")},
                       # What ran for less than half of the time did a single piece of work.
                       "processesMb": {name: growth([(at, memory) for at, memory, _ in points if begin <= at <= end])
                                       for name, points in series(run.trial / "resources.jsonl").items() if points[-1][0] - points[0][0] > (end - begin) / 2}}
            if args.idle:
                (run.trial / "workbook-choice.txt").write_text(str(args.idle.resolve()), encoding="utf-8")
                worker = run.work(1, "idle", new=False)
                if worker.wait(300):
                    raise RuntimeError("The workbook was not linked: " + json.dumps(lines(run.trial / "steps.jsonl")[-1]))
                time.sleep(20)
                begin = time.time()
                time.sleep(60)
                used = {name: round(statistics.fmean([percent for at, _, percent in points if at >= begin] or [0]) / psutil.cpu_count(), 3)
                        for name, points in series(run.trial / "resources.jsonl").items() if points[-1][0] >= begin}
                result["idlePercentOfComputer"] = {"all": round(sum(used.values()), 3), **dict(sorted(used.items(), key=lambda item: -item[1]))}
        session = json.loads((run.trial / "session.json").read_text(encoding="utf-8"))
        (run.trial / "commands.json").write_text(json.dumps({"acceptanceId": session["id"], "id": "end", "action": "exit"}), encoding="utf-8")
        result["exit"] = host.wait(120)
    finally:
        if host.poll() is None:
            kill(tree(host.pid))
        (args.folder / "long.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
    raise SystemExit("ended" in result or result.get("exit") != 0 or result["draftSecondsAfterLastEdit"] < -1)


if __name__ == "__main__":
    main()
