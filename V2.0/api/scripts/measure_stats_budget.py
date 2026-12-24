"""Time every statistical test at 10,000 observations against its 1 s budget (V2.5 M4).

Run from V2.0/api:  python -m scripts.measure_stats_budget
Measurement methods compute on 10,000 values with the chart's assumption checks. Count tests use
the corresponding total for Pearson and the supported limits for Fisher. Survival methods use
10,000 event or censoring times across three groups. The slowest of three runs is reported. Exits 1
when a method is over budget. Timing varies by machine.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.assumptions import checks
from labviz_api.engine.stats.methods.base import Comparisons
from labviz_api.engine.stats.methods.contingency import FISHER_2X2_MAX_TOTAL, FISHER_MAX_TOTAL

OBSERVATIONS = 10_000
BUDGET_S = 1.0
RUNS = 3


def cases() -> list[tuple[str, Inputs]]:
    rng = np.random.default_rng(20261129)

    def values(n: int, centre: float = 10.0) -> list[float]:
        return [float(v) for v in np.round(rng.normal(centre, 2, n), 2)]

    half = OBSERVATIONS // 2
    fisher_quarter = FISHER_2X2_MAX_TOTAL // 4
    two = Inputs(values(half), values(half, 10.5))
    paired = Inputs(values(half), values(half))
    one = Inputs(values(OBSERVATIONS), mu=10)
    groups = tuple(values(OBSERVATIONS // 5, 10 + i / 10) for i in range(5))
    labels = tuple("ABCDE")
    cells = [(a, b) for a in "ABC" for b in "uvw"]
    units = OBSERVATIONS // 10

    def repeated(units: int, levels: int, groups: int, gap: bool) -> Inputs:
        readings = [values(levels) for _ in range(units)]
        if gap:
            readings[0][-1] = float("nan")
        return Inputs(
            [],
            samples=tuple(readings),
            labels=tuple(f"g{i % groups}" for i in range(units)),
            times=tuple(range(levels)),
            comparisons="per_time",
        )

    group_comparisons: tuple[tuple[str, Comparisons], ...] = (
        ("one_way_anova", "tukey"),
        ("one_way_anova", "dunnett"),
        ("welch_anova", "games_howell"),
        ("kruskal_wallis", "dunn"),
    )
    found = [
        *((key, two) for key in ("welch_t", "student_t", "mann_whitney")),
        *((key, paired) for key in ("paired_t", "wilcoxon_paired")),
        *((key, one) for key in ("one_sample_t", "wilcoxon_one_sample")),
        *(
            (key, Inputs([], samples=groups, labels=labels, comparisons=follow))
            for key, follow in group_comparisons
        ),
        (
            "two_way_anova",
            Inputs(
                [],
                samples=tuple(values(OBSERVATIONS // 9) for _ in cells),
                labels=tuple(a for a, _ in cells),
                factor_b=tuple(b for _, b in cells),
                comparisons="within_group",
            ),
        ),
        ("repeated_anova", repeated(units, 10, 4, gap=False)),
        # A few readings of many units, and a plate read at many times.
        ("mixed_model", repeated(units, 10, 4, gap=True)),
        ("mixed_model", repeated(OBSERVATIONS // 100, 100, 8, gap=True)),
        *(
            (key, Inputs(values(OBSERVATIONS), values(OBSERVATIONS)))
            for key in ("pearson", "spearman")
        ),
        (
            "fisher_exact",
            Inputs(
                [],
                counts=((fisher_quarter, fisher_quarter), (fisher_quarter - 1, fisher_quarter + 1)),
            ),
        ),
        (
            "fisher_exact",
            Inputs([], counts=tuple(tuple(map(int, row)) for row in np.eye(FISHER_MAX_TOTAL))),
        ),
        ("chi_square", Inputs([], counts=((half - 1, 1), (2, half - 2)))),
    ]
    survival = Inputs(
        [],
        survival=tuple(
            (round(float(rng.exponential(30 + 10 * (i % 3))), 2), int(i % 5 != 0), "ABC"[i % 3])
            for i in range(OBSERVATIONS)
        ),
    )
    found.extend((key, survival) for key in ("kaplan_meier", "log_rank"))
    assert {key for key, _ in found} == set(METHODS), "every method is timed"
    return found


def main() -> int:
    over = 0
    for key, inputs in cases():
        samples = list(inputs.samples) or [inputs.x, *([inputs.y] if inputs.y else [])]
        slowest = 0.0
        for _ in range(RUNS):
            start = time.perf_counter()
            METHODS[key].compute(inputs)
            if not inputs.counts and not inputs.survival:
                checks(samples, [{} for _ in samples], independent=True)
            slowest = max(slowest, time.perf_counter() - start)
        over += slowest > BUDGET_S
        flag = "over" if slowest > BUDGET_S else "ok"
        detail = (
            f"{len(inputs.counts)} x {len(inputs.counts[0])}"
            if inputs.counts
            else "time-to-event"
            if inputs.survival
            else inputs.comparisons
        )
        print(f"{key:20} {detail:13} {slowest:6.3f} s  {flag}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
