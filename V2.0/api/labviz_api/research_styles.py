"""Stable category presentation independent of the visible category subset."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import product
from typing import Any

COLORS = ["#1768ac", "#008577", "#7755aa", "#b66d13", "#bc5267", "#4d7083"]
MARKERS = ["o", "s", "^", "D", "v"]


def category_style(group: str | None) -> dict[str, Any]:
    code = (
        0
        if group is None
        else int.from_bytes(
            hashlib.sha256(json.dumps(group, ensure_ascii=False).encode("utf-8")).digest()[:4],
            "big",
        )
    )
    return {
        "group": group,
        "color": COLORS[code % len(COLORS)],
        "marker": MARKERS[(code // len(COLORS)) % len(MARKERS)],
    }


def figure_category_styles(
    panels: list[list[dict[str, Any]]], palette: list[str], *, use_palette: bool, grayscale: bool
) -> dict[str | None, dict[str, Any]]:
    """Resolve one style per label, reserving explicit choices before filling collisions."""
    preferred: dict[str | None, dict[str, Any]] = {}
    explicit: dict[str | None, dict[str, Any]] = {}
    neighbors: dict[str | None, set[str | None]] = defaultdict(set)
    for stack in panels:
        labels: set[str | None] = set()
        for source in stack:
            if (result := source.get("scientific")) is None:
                continue
            styles = result["spec"]["categoryStyles"]
            overrides = result.get("categoryStyleOverrides")
            # Saved results before overrides were tracked still carry their effective styles.
            if overrides is None:
                overrides = [style for style in styles if style != category_style(style["group"])]
            for style in overrides:
                explicit.setdefault(style["group"], style)
            for style in styles:
                label = style["group"]
                labels.add(label)
                if label not in preferred:
                    color = (
                        palette[len(preferred) % len(palette)] if use_palette else style["color"]
                    )
                    preferred[label] = {**style, "color": color}
        for label in labels:
            neighbors[label].update(labels - {label})

    selected = dict(explicit)
    for label, style in preferred.items():
        if label in selected:
            continue
        taken = {
            (selected[other]["color"].lower(), selected[other]["marker"])
            for other in neighbors[label]
            if other in selected
        }
        color, marker = style["color"].lower(), style["marker"]
        if grayscale:
            used_markers = {marker for _, marker in taken}
            if marker in used_markers:
                marker = next((option for option in MARKERS if option not in used_markers), marker)
        if (color, marker) in taken:
            candidates = product(dict.fromkeys([color, *palette]), [marker, *MARKERS])
            color, marker = next(
                (pair for pair in candidates if pair not in taken), (color, marker)
            )
        selected[label] = {**style, "color": color, "marker": marker}
    return {label: selected[label] for label in preferred}
