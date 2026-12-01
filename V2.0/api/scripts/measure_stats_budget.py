"""Time every statistical test at 10,000 observations against its 1 s budget (V2.5 M4).

Run from V2.0/api:  python -m scripts.measure_stats_budget
Each method computes on 10,000 values (or units by levels of the same total), with the assumption
checks the chart stores beside it; the slowest of three runs is reported. Exits 1 when a method is
over budget. Timing depends on the machine, so this is a measurement, not a CI test.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from labviz_api.engine.stats.methods import METHODS, Inputs
from labviz_api.engine.stats.methods.assumptions import checks
from labviz_api.engine.stats.methods.base import Comparisons

OBSERVATIONS = 10_000
BUDGET_S = 1.0
RUNS = 3


def cases() -> list[tuple[str, Inputs]]:
    rng = np.random.default_rng(20261129)

    def values(n: int, centre: float = 10.0) -> list[float]:
        return [float(v) for v in np.round(rng.normal(centre, 2, n), 2)]

    half = OBSERVATIONS // 2
    two = Inputs(values(half), values(half, 10.5))
    paired = Inputs(values(half), values(half))
    one = Inputs(values(OBSERVATIONS), mu=10)
    groups = tuple(values(OBSERVATIONS // 5, 10 + i / 10) for i in range(5))
    labels = tuple("ABCDE")
    cells = [(a, b) for a in "ABC" for b in "uvw"]
    units = OBSERVATIONS // 10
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
        (
            "repeated_anova",
            Inputs(
                [],
                samples=tuple(values(10) for _ in range(units)),
                labels=tuple("ABCD"[i % 4] for i in range(units)),
                times=tuple(str(t) for t in range(10)),
                comparisons="per_time",
            ),
        ),
        *(
            (key, Inputs(values(OBSERVATIONS), values(OBSERVATIONS)))
            for key in ("pearson", "spearman")
        ),
    ]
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
            checks(samples, [{} for _ in samples], independent=True)
            slowest = max(slowest, time.perf_counter() - start)
        over += slowest > BUDGET_S
        flag = "over" if slowest > BUDGET_S else "ok"
        print(f"{key:20} {inputs.comparisons:13} {slowest:6.3f} s  {flag}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
