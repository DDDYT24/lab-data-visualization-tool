"""Stable category presentation independent of the visible category subset."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import count, product
from typing import Any, Literal

COLORS = ["#1768ac", "#008577", "#7755aa", "#b66d13", "#bc5267", "#4d7083"]
MARKERS = ["o", "s", "^", "D", "v"]
#: The colours of new charts, given out in the order the labels are drawn. Any two are at least
#: ΔE 19 (CIE76) apart for normal vision, deuteranopia, protanopia and tritanopia, and each has a
#: contrast of 3:1 on white; test_palette.py computes both.
PaletteName = Literal["distinct_12"]
PALETTE_COLORS: dict[PaletteName, list[str]] = {
    "distinct_12": [
        "#1768ac",
        "#d9620f",
        "#23a383",
        "#8d80fc",
        "#5c2741",
        "#bc794a",
        "#182a97",
        "#7f1608",
        "#9e87b6",
        "#a2454d",
        "#472b6a",
        "#80557b",
    ]
}

NEW_PALETTE: PaletteName = "distinct_12"


def palette_color(name: PaletteName, index: int) -> str:
    """The colour of one position. Past the end darker and lighter shades follow, none twice."""
    colors = PALETTE_COLORS[name]
    turn, place = divmod(index, len(colors))
    if turn == 0:
        return colors[place]
    toward = 0 if turn % 2 else 255
    kept = 0.75 ** ((turn + 1) // 2)
    channels = (int(colors[place][i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(value * kept + toward * (1 - kept)):02x}" for value in channels)


def series_color(name: PaletteName | None, index: int) -> str:
    return palette_color(name, index) if name else COLORS[index % len(COLORS)]


def free_color(name: PaletteName, start: int, taken: set[str]) -> str:
    """The first colour from a position on that is not taken."""
    return next(color for i in count(start) if (color := palette_color(name, i)) not in taken)


def palette_styles(
    name: PaletteName, labels: list[Any], chosen: dict[Any, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Each label's style by its position; a chosen colour is kept and given to no other label."""
    taken = {chosen[label]["color"].lower() for label in labels if label in chosen}
    styles = []
    for index, label in enumerate(labels):
        if label in chosen:
            styles.append(chosen[label])
            continue
        color = palette_color(name, index)
        if color in taken:
            color = free_color(name, len(labels), taken)
        taken.add(color)
        styles.append({"group": label, "color": color, "marker": MARKERS[0]})
    return styles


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
    distinct: dict[str | None, PaletteName] = {}
    for stack in panels:
        labels: set[str | None] = set()
        for source in stack:
            if survival := source.get("survivalChart"):
                # Its groups are those of the other panels, and are told apart by colour alone.
                styles = [
                    {**category_style(entry["label"]), "color": entry["color"]}
                    for entry in survival["plan"]["panels"][0]["legend"]
                ]
                overrides, named = [], survival["request"].get("palette")
            elif result := source.get("scientific"):
                styles, named = result["spec"]["categoryStyles"], result["spec"].get("palette")
                overrides = result.get("categoryStyleOverrides")
            else:
                continue
            # Saved results before overrides were tracked still carry their effective styles.
            if overrides is None:
                overrides = [style for style in styles if style != category_style(style["group"])]
            name = None if use_palette or grayscale else named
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
                if name and label not in distinct:
                    # A new chart's colours are told apart; those of 2.6 may be one colour.
                    preferred[label] = style
                    distinct[label] = name
        for label in labels:
            neighbors[label].update(labels - {label})

    # Where a label of a new chart takes its colour, the labels beside it have to differ too.
    spreading = list(distinct)
    while spreading:
        label = spreading.pop()
        for other in neighbors[label] - distinct.keys():
            distinct[other] = distinct[label]
            spreading.append(other)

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
        if label in distinct:
            # Told apart by the colour, not only by the marker.
            colors = {used for used, _ in taken}
            if color in colors:
                color = free_color(distinct[label], 0, colors)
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
