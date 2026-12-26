"""How the names of a category axis are written: under it flat on a few lines, or slanted on
one; beside a lying one always flat.

Both renderers follow this rule with the room they have (`categoryNames` in the browser), so a
name slants in the preview where it slants in the export. Widths are estimated from the number of
characters: measured ones would differ between the two.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import NamedTuple

from .label_markup import parse_label
from .render_contract import GEOMETRY

LAYOUT = GEOMETRY["layout"]["rule"]
NAMES = GEOMETRY["layout"]["names"]
# As in the browser's `categoryNames`: from here on, characters are as wide as they are high.
FIRST_WIDE = "\u2e80"
# What no line begins with.
CLOSING = "，。、；：）》」』】％"

Run = tuple[str, str]


class CategoryNames(NamedTuple):
    labels: list[str]
    angle: int
    size: float


def run_em(run: Run) -> float:
    style, value = run
    latin = NAMES["scriptEm"] if style in {"sub", "sup"} else NAMES["latinEm"]
    return float(sum(NAMES["wideEm"] if char >= FIRST_WIDE else latin for char in value))


def runs_em(runs: list[Run]) -> float:
    return sum(map(run_em, runs))


def words_of(name: str) -> list[list[Run]]:
    """The parts of a name a line can end after; Chinese text can end after every character."""
    runs = parse_label(name)
    if runs == [("plain", name)] and re.search(r"[*\\{]", name):
        # Not markup as a whole; a part of it might read as some.
        return [runs]
    words: list[list[Run]] = [[]]
    for style, value in runs:
        for index, piece in enumerate(value.split(" ")):
            if index:
                words.append([])
            if piece:
                words[-1].append((style, piece))
    return [word for word in words if word]


def markup(runs: list[Run]) -> str:
    marks = {"plain": ("", ""), "italic": ("*", "*"), "sub": ("_{", "}"), "sup": ("^{", "}")}
    return "".join(marks[style][0] + value + marks[style][1] for style, value in runs)


def flat_lines(name: str, room: float) -> list[str] | None:
    """The name on lines no wider than `room`, or None where a word would have to break."""
    lines: list[list[Run]] = [[]]
    for word in words_of(name):
        spaced: list[Run] = [*lines[-1], ("plain", " "), *word] if lines[-1] else word
        if runs_em(spaced) <= room:
            lines[-1] = spaced
            continue
        if lines[-1]:
            lines.append([])
        if runs_em(word) <= room:
            lines[-1] = word
            continue
        for style, value in word:
            if any(char < FIRST_WIDE for char in value):
                return None
            for char in value:
                if lines[-1] and runs_em([*lines[-1], (style, char)]) > room:
                    lines.append([])
                lines[-1].append((style, char))
    return [markup(line) for line in lines]


def pieces_of(word: list[Run]) -> list[list[Run]]:
    """The parts of a word a line may end after where it has to: beside every Chinese character."""
    pieces: list[list[Run]] = []
    latin = False
    for style, value in word:
        for wide, chars in itertools.groupby(value, lambda char: char >= FIRST_WIDE):
            for part in chars if wide else ["".join(chars)]:
                tied = style in {"sub", "sup"} or part in CLOSING or (latin and not wide)
                if pieces and tied:
                    pieces[-1].append((style, part))
                else:
                    pieces.append([(style, part)])
            latin = not wide
    return pieces


def title_lines(title: str, room: float) -> list[str]:
    """The name of the values below a lying plot, on lines no wider than `room`.

    A word that is longer has a line of its own. Line breaks of the name stay.
    """
    written = []
    for line in title.split("\n"):
        if runs_em(parse_label(line)) <= room:
            written.append(line)
            continue
        lines: list[list[Run]] = [[]]
        for word in words_of(line):
            for index, piece in enumerate(pieces_of(word)):
                space: list[Run] = [("plain", " ")] if lines[-1] and index == 0 else []
                if lines[-1] and runs_em([*lines[-1], *space, *piece]) > room:
                    lines.append(piece)
                else:
                    lines[-1] = [*lines[-1], *space, *piece]
        written += [markup(runs) for runs in lines]
    return written


def caption_lines(caption: str, room: float) -> list[str]:
    """The key of the stars on lines no wider than `room`, broken only between two of its levels."""
    lines: list[str] = []
    for level in caption.split("   "):
        longer = f"{lines[-1]}   {level}" if lines else level
        if lines and run_em(("plain", longer)) <= room:
            lines[-1] = longer
        else:
            lines.append(level)
    return lines


def slanted(label: str, index: int, longest: float = NAMES["maxSlantedEm"]) -> str:
    """A label on one line; a very long name ends in the number of its group."""
    name, *counts = label.split("\n")
    runs = parse_label(name)
    if runs_em(runs) > longest:
        text = "".join(value for _, value in runs)
        while text and runs_em([("plain", text)]) > longest:
            text = text[:-1]
        name = f"{text.rstrip()}… {index + 1}"
    return " · ".join(part for part in (name, " ".join(counts)) if part)


def category_names(labels: list[str], pitch: float, size: float) -> CategoryNames:
    """The labels as they are written at `pitch` from tick to tick, both in the unit of `size`.

    The lines after a label's first are its counts, which stay whole.
    """
    for scale in (1.0, (1 + NAMES["smallest"]) / 2, NAMES["smallest"]):
        room = NAMES["share"] * pitch / (size * scale)
        written = []
        for label in labels:
            name, *counts = label.split("\n")
            lines = flat_lines(name, room)
            if (
                lines is None
                or len(lines) > NAMES["maxLines"]
                or any(run_em(("plain", count)) > room for count in counts)
            ):
                break
            written.append("\n".join([*lines, *counts]))
        else:
            return CategoryNames(written, 0, size * scale)
    slant, upright = NAMES["angles"]
    line = NAMES["lineEm"] * size
    angle = slant if pitch * math.sin(math.radians(slant)) >= line else upright
    # Upright names closer than their lines are drawn smaller, so that none is left out.
    return CategoryNames(
        [slanted(label, index) for index, label in enumerate(labels)],
        angle,
        size if angle == slant else min(size, pitch / NAMES["lineEm"]),
    )


def beside_names(labels: list[str], room: float, pitch: float, size: float) -> CategoryNames:
    """The labels as they are written left of a lying plot, on lines of at most `room`.

    `pitch` is from group to group. The counts stand under the names where every label has the
    height for it, else behind them.
    """
    for scale in (1.0, (1 + NAMES["smallest"]) / 2, NAMES["smallest"]):
        wide = room / (size * scale)
        most = int(NAMES["share"] * pitch / (NAMES["lineEm"] * size * scale))
        for behind in (False, True):
            written = []
            for label in labels:
                name, *counts = label.split("\n")
                lines = flat_lines(name, wide)
                if lines is None or any(run_em(("plain", count)) > wide for count in counts):
                    break
                if behind and counts:
                    # Two parts of one line, which breaks between them where it is too long.
                    last = " · ".join([lines[-1], " ".join(counts)])
                    if runs_em(parse_label(last)) > wide:
                        break
                    lines[-1] = last
                    counts = []
                if len(lines) + len(counts) > min(most, NAMES["maxLines"] + len(counts)):
                    break
                written.append("\n".join([*lines, *counts]))
            else:
                return CategoryNames(written, 0, size * scale)
    size = min(NAMES["smallest"] * size, pitch / NAMES["lineEm"])
    wide = room / size
    written = []
    for index, label in enumerate(labels):
        name, _, below = label.partition("\n")
        # The counts and what ends a shortened name, "… 12", take room too.
        left = wide - (run_em(("plain", f" · {below}")) if below else 0.0)
        if runs_em(parse_label(name)) > left:
            left -= run_em(("plain", f"… {index + 1}"))
        written.append(slanted(label, index, left))
    return CategoryNames(written, 0, size)


def apart(labels: list[str], places: list[float], size: float) -> list[int]:
    """Which labels of a value axis along the bottom are written: every one, every second, ...

    `places` are in the unit of `size`. One letter's width stays between two labels.
    """
    widths = [runs_em(parse_label(label)) * size for label in labels]
    for step in range(1, len(labels)):
        shown = list(range(0, len(labels), step))
        if all(
            abs(places[b] - places[a]) >= (widths[a] + widths[b]) / 2 + NAMES["latinEm"] * size
            for a, b in itertools.pairwise(shown)
        ):
            return shown
    return [0]
