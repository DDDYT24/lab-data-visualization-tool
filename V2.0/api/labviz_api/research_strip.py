"""Renderer-neutral raw-point geometry for full prepared research snapshots.

No sampling, averaging or independent-n inference. This module is not an API or renderer.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from functools import lru_cache
from operator import itemgetter
from typing import Any, Literal

from pydantic import Field

from .refusals import PreparationError, refuse_missing
from .render_contract import GEOMETRY
from .research_contract import ResearchModel

JITTER = GEOMETRY["jitter"]
JITTER_RANGE = 2**32
# The golden section of the range: each step lands in the widest gap the steps before it left, so
# a small group stays apart, and a value added at its end moves none of the others.
JITTER_STEP = 2654435769
JitterMethod = Literal["group_position"]


class StripSpec(ResearchModel):
    schema_version: Literal[1] = 1
    kind: Literal["grouped_strip"] = "grouped_strip"
    jitter_seed: str = Field(default=JITTER["defaultSeed"], min_length=1, max_length=128)
    jitter_width: float = Field(default=JITTER["defaultWidth"], ge=0, le=JITTER["maxWidth"])
    #: Absent, a point's offset comes from its observation ID, which any edit of the table changes.
    jitter_method: JitterMethod | None = Field(default=None, exclude_if=lambda value: value is None)


@lru_cache(maxsize=16)
def field_order(names: tuple[str, ...]) -> tuple[tuple[str, ...], Callable[..., Any]]:
    keys = tuple(sorted(names))
    return keys, itemgetter(*keys) if keys else lambda item: ()


def canonical_copy(item: dict[str, Any]) -> dict[str, Any]:
    names = tuple(item)
    keys, getter = field_order(names)
    if names == keys:
        return item.copy()
    if len(keys) < 2:
        return {key: item[key] for key in keys}
    return dict(zip(keys, getter(item), strict=True))


def copy_observation(item: dict[str, Any]) -> dict[str, Any]:
    """Copy scalar metadata and mutable lineage without recursing into every scalar.

    Cached key order and C-level field extraction preserve canonical fingerprints.
    Every float is still checked; no metadata or source cell is discarded.
    """
    result = canonical_copy(item)
    for value in result.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise PreparationError("chart-numeric-range", "Observation metadata must be finite.")
    lineage = []
    for cell in item["lineage"]:
        cloned = canonical_copy(cell)
        for value in cloned.values():
            if isinstance(value, float) and not math.isfinite(value):
                raise PreparationError("chart-numeric-range", "Source references must be finite.")
        lineage.append(cloned)
    result["lineage"] = lineage
    return result


def position_draws(observations: list[dict[str, Any]], seed: str, by_level: bool) -> dict[str, int]:
    """Each observation's uint32 from its position in its group (and factor B level).

    A group starts at the first SHA256 uint32 of compact UTF-8 JSON [seed, group, level] and takes
    one golden-ratio step per observation, in table order. An excluded observation keeps its
    position, so excluding or restoring it moves no other.
    """
    draws = {}
    following: dict[tuple[str | None, str | None], int] = {}
    for item in observations:
        place = (item["group"], item.get("factorB") if by_level else None)
        if place not in following:
            encoded = json.dumps([seed, *place], ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(encoded.encode("utf-8")).digest()
            following[place] = int.from_bytes(digest[:4], "big")
        draws[item["id"]] = following[place]
        following[place] = (following[place] + JITTER_STEP) % JITTER_RANGE
    return draws


def build_strip(
    prepared: dict[str, Any],
    spec: StripSpec,
    order: list[str | None] | None = None,
    *,
    by_level: bool = False,
) -> dict[str, Any]:
    """Use the complete prepare() result, never a paginated API view.

    Horizontal offset = width * (2 * uint32 / (2**32 - 1) - 1). The uint32 is the first of the
    SHA256 of compact UTF-8 JSON [seed, observation ID], or that of `position_draws` when the spec
    names the method; `by_level` then counts within each factor B level. Categories follow `order`,
    which names every group of the data; without one they sort by Unicode code point, with unknown
    (null) first. Y is the unmodified value.
    """
    observations = prepared["observations"]
    if len(observations) != prepared["summary"]["observations"]:
        raise PreparationError("strip-incomplete-input", "Use the full prepared snapshot.")
    ids = [item["id"] for item in observations]
    if len(ids) != len(set(ids)):
        raise PreparationError("strip-duplicate-id", "Observation IDs must be unique.")
    included = [item for item in observations if item["exclusionReason"] is None]
    if not included:
        raise PreparationError("strip-empty", "No included observations to plot.")
    refuse_missing([item for item in included if item["state"] == "missing"])
    if any(item["state"] != "observed" for item in included):
        raise PreparationError(
            "strip-non-observed", "Review non-observed measurements and explicit exclusions."
        )
    if any(item["value"] is None or not math.isfinite(item["value"]) for item in included):
        raise PreparationError("strip-invalid-value", "Observed values must be finite.")
    units = {item["unit"] for item in included}
    if len(units) != 1:
        raise PreparationError("strip-mixed-units", "Convert units explicitly before plotting.")
    buckets: dict[str | None, list[dict[str, Any]]] = {}
    for item in included:
        buckets.setdefault(item["group"], []).append(item)
    if order is None:
        labels = sorted(buckets, key=lambda x: (x is not None, x or ""))
    else:
        labels = [label for label in order if label in buckets]
    positions = {label: index for index, label in enumerate(labels)}
    points = []
    # Same compact JSON bytes as json.dumps([seed, id]), without 100k encoder instances.
    prefix = ("[" + json.encoder.encode_basestring(spec.jitter_seed) + ",").encode("utf-8")
    if spec.jitter_method is None:
        draws = None
        drawn = sorted(included, key=lambda item: item["id"])
    else:
        # In table order too: IDs change with any edit, and would reorder every point.
        draws = position_draws(observations, spec.jitter_seed, by_level)
        drawn = included
    for item in drawn:
        if draws is None:
            encoded = prefix + json.encoder.encode_basestring(item["id"]).encode("utf-8") + b"]"
            draw = int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")
        else:
            draw = draws[item["id"]]
        fraction = draw / (JITTER_RANGE - 1)
        offset = spec.jitter_width * (2 * fraction - 1)
        points.append(
            {
                "jitterOffset": offset,
                "observation": copy_observation(item),
                "x": positions[item["group"]] + offset,
                "y": item["value"],
            }
        )
    groups = []
    for label in labels:
        members = buckets[label]
        known_units = {
            item["experimentalUnit"] for item in members if item["experimentalUnit"] is not None
        }
        unknown_units = sum(item["experimentalUnit"] is None for item in members)
        groups.append(
            {
                "label": label,
                "position": positions[label],
                "observations": len(members),
                "knownSamples": len(
                    {item["sampleId"] for item in members if item["sampleId"] is not None}
                ),
                "unknownSamples": sum(item["sampleId"] is None for item in members),
                "knownIndependentUnits": len(known_units),
                "unknownUnitObservations": unknown_units,
                "independentUnits": None if unknown_units else len(known_units),
            }
        )
    return {
        "schemaVersion": 1,
        "spec": spec.model_dump(),
        "unit": next(iter(units)),
        "groups": groups,
        "points": points,
        "inputObservations": len(observations),
        "excluded": [
            copy_observation(item) for item in observations if item["exclusionReason"] is not None
        ],
        "jitterMethod": "sha256-first-uint32-v1" if draws is None else JITTER["positionRule"],
        "sampled": False,
    }
