"""Normalisation to a control: every value over the control's mean, as fold change or percent.

The divisor is the mean of the control's values in the same batch (blot, plate or run) when the
revision declares batches, so each batch's control averages exactly 1 (or 100 %); otherwise it is
the mean of every control value of the chart. The values are the included observed ones, one per
lane (ratios such as target over loading are made before import). A plain function: a transform
registry comes with the second transform (V2.7).
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean
from typing import Any, Literal

from ...refusals import PreparationError

UNITS = {"fold": "fold", "percent": "%"}


def normalise(
    observations: list[dict[str, Any]], control: str, scale: Literal["fold", "percent"]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The observations with normalised values, and the record of what each was divided by."""
    included = [
        item
        for item in observations
        if item["exclusionReason"] is None
        and item["state"] == "observed"
        and item["value"] is not None
    ]
    if not any(item["group"] == control for item in included):
        raise PreparationError(
            "stats-unknown-group", f"{control} is not a group of this chart.", group=control
        )
    by_batch = any(item["batch"] is not None for item in included)
    controls: dict[str | None, list[float]] = defaultdict(list)
    for item in included:
        if item["group"] == control:
            controls[item["batch"] if by_batch else None].append(item["value"])
    divisors: dict[str | None, float] = {}
    for item in included:
        batch = item["batch"] if by_batch else None
        if batch not in controls:
            raise PreparationError(
                "chart-normalise-control",
                f"Batch {batch} has no {control} value to normalise to.",
                batch=str(batch),
            )
        if batch not in divisors:
            divisor = fmean(controls[batch])
            if divisor == 0 or not math.isfinite(divisor):
                raise PreparationError(
                    "chart-normalise-zero", f"The {control} mean is zero; it cannot be divided by."
                )
            divisors[batch] = divisor
    factor = 100.0 if scale == "percent" else 1.0
    ids = {item["id"] for item in included}

    def scaled(item: dict[str, Any]) -> dict[str, Any]:
        divisor = divisors[item["batch"] if by_batch else None]
        changed = {"value": factor * item["value"] / divisor, "unit": UNITS[scale]}
        if item.get("error") is not None:
            changed["error"] = factor * item["error"] / abs(divisor)
        return {**item, **changed}

    normalised = [scaled(item) if item["id"] in ids else item for item in observations]
    record = {
        "control": control,
        "scale": scale,
        "by": "batch" if by_batch else "chart",
        "divisors": [
            {"batch": batch, "value": value, "n": len(controls[batch])}
            for batch, value in sorted(divisors.items(), key=lambda pair: str(pair[0]))
        ],
    }
    return normalised, record
