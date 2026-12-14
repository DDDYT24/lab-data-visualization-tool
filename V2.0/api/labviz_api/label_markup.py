"""Literal chart-label runs. See docs/label-markup.md for the display grammar."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import Any

_NAMES = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
    "sigma tau upsilon phi chi psi omega"
)
_GREEK = dict(zip(_NAMES.split(), "αβγδεζηθικλμνξοπρστυφχψω", strict=True))
_GREEK.update({name.capitalize(): char.upper() for name, char in _GREEK.items()})
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9.:/\\])\\([A-Za-z]+)(?![A-Za-z0-9/\\])"
    r"|\*([^*$^_\\{}<>\r\n]+)\*|([_^])\{([^*$^_\\{}<>\r\n]+)\}"
    r"|([^\\*$^_{}<>\r\n]+)|([_^](?!\{))"
)
_UNSAFE_TEXT = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]")


def clean_label(value: str) -> str:
    return _UNSAFE_TEXT.sub("", value).replace("\t", " ")


def parse_label(line: str) -> list[tuple[str, str]]:
    """Parse one line. An unsupported delimiter or command makes the line literal."""
    runs: list[tuple[str, str]] = []
    pos = 0
    while pos < len(line):
        match = _TOKEN.match(line, pos)
        if match is None:
            return [("plain", line)]
        name, italic, script, content, plain, symbol = match.groups()
        if name:
            if name not in _GREEK:
                return [("plain", line)]
            runs.append(("plain", _GREEK[name]))
        elif italic:
            runs.append(("italic", italic))
        elif script:
            runs.append(("sub" if script == "_" else "sup", content))
        else:
            runs.append(("plain", plain or symbol))
        pos = match.end()
    return runs


class _LabelRenderer:
    """Delegate to the active backend, measuring and painting the same positioned runs."""

    def __init__(self, backend: Any, lines: dict[str, list[tuple[str, str]]]) -> None:
        self.backend = backend
        self.lines = lines

    def __getattr__(self, key: str) -> Any:
        return getattr(self.backend, key)

    @property
    def _rasterizing(self) -> bool:
        return bool(self.backend._rasterizing)

    @_rasterizing.setter
    def _rasterizing(self, active: bool) -> None:
        # Text.draw can end the preceding raster layer in a mixed-mode vector backend.
        self.backend._rasterizing = active

    def _runs(
        self, runs: list[tuple[str, str]], prop: Any
    ) -> Iterator[tuple[str, Any, float, float, float, float]]:
        for style, value in runs:
            font = prop.copy()
            shift = 0.0
            if font.get_file() and (
                value in _GREEK.values() or (style == "italic" and value.isascii())
            ):
                # Keep command-generated Greek independent of the SVG's CJK source-text subset.
                # The bundled upright file also needs a separate face for Latin italics.
                font.set_file(None)
                font.set_family("sans-serif")
            if style == "italic":
                font.set_style("italic")
            elif style in {"sub", "sup"}:
                shift = self.backend.points_to_pixels(prop.get_size()) * (
                    -0.22 if style == "sub" else 0.42
                )
                font.set_size(prop.get_size() * 0.72)
            width, height, descent = self.backend.get_text_width_height_descent(value, font, False)
            yield value, font, shift, width, height, descent

    def width(self, runs: list[tuple[str, str]], prop: Any) -> float:
        return sum(w for _, _, _, w, _, _ in self._runs(runs, prop))

    def get_text_width_height_descent(
        self, line: str, prop: Any, ismath: Any
    ) -> tuple[float, float, float]:
        width = ascent = descent = 0.0
        for _, _, shift, w, h, d in self._runs(self.lines.get(line, [("plain", line)]), prop):
            width += w
            ascent = max(ascent, h - d + shift)
            descent = max(descent, d - shift)
        return width, ascent + descent, descent

    def draw_text(
        self, gc: Any, x: float, y: float, s: str, prop: Any, angle: float, **kwargs: Any
    ) -> None:
        cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        direction = -1 if self.backend.flipy() else 1
        advance = 0.0
        for value, font, shift, width, _, _ in self._runs(self.lines[s], prop):
            self.backend.draw_text(
                gc,
                x + advance * cosine - shift * sine,
                y + direction * (advance * sine + shift * cosine),
                value,
                font,
                angle,
                ismath=False,
            )
            advance += width


def prepare_label(text: Any) -> None:
    """Adapt only marked Text artists; retain native anchor, rotation and clipping."""
    source = clean_label(text.get_text())
    text.set_text(source)
    text.set_parse_math(False)
    text.set_usetex(False)
    if text.get_wrap() and "$" in source:
        # Matplotlib's wrap measurement separately guesses math mode from dollar signs.
        def literal_width(line: str) -> int:
            metrics = text._renderer.get_text_width_height_descent(
                line, text.get_fontproperties(), False
            )
            return math.ceil(float(metrics[0]))

        text._get_rendered_text_width = literal_width
    if not any(char in source for char in "*\\{"):
        return
    original = source.split("\n")
    parsed = [parse_label(line) for line in original]
    if all(
        all(style == "plain" for style, _ in runs) and "".join(s for _, s in runs) == line
        for line, runs in zip(original, parsed, strict=True)
    ):
        return

    # Native Text handles alignment and rotation. It asks its renderer to measure
    # and paint each returned line. Use private line keys so wrapping never reparses
    # a fragment of a rejected line, even if it now resembles a complete token.
    lines: dict[str, list[tuple[str, str]]] = {}
    draw, layout = text.draw, text._get_layout

    def renderer_for(renderer: Any) -> _LabelRenderer:
        return renderer if isinstance(renderer, _LabelRenderer) else _LabelRenderer(renderer, lines)

    def rich_layout(renderer: Any) -> Any:
        display = renderer_for(renderer)
        lines.clear()
        limit = text._get_wrap_line_width() if text.get_wrap() else math.inf
        for runs in parsed:
            for row in _wrap_runs(runs, limit, text.get_fontproperties(), display):
                lines[f"label-{len(lines)}"] = row
        return layout(display)

    text._get_wrapped_text = lambda: "\n".join(lines)
    text._get_layout = rich_layout
    text.draw = lambda renderer: draw(renderer_for(renderer))


def _wrap_runs(
    runs: list[tuple[str, str]], limit: float, prop: Any, renderer: _LabelRenderer
) -> Iterator[list[tuple[str, str]]]:
    if not math.isfinite(limit) or renderer.width(runs, prop) <= limit:
        yield runs
        return

    # Keep style across a word break. Preserve repeated spaces within the line.
    row: list[tuple[str, str]] = []
    last_space = -1
    width = after_space = 0.0
    for style, value in runs:
        for piece in re.findall(r" +|[^ ]+", value):
            part = (style, piece)
            advance = renderer.width([part], prop)
            width += advance
            row.append(part)
            if piece.startswith(" "):
                last_space = len(row) - 1
                after_space = 0.0
            else:
                after_space += advance
                if last_space > 0 and width > limit:
                    yield row[:last_space]
                    row = row[last_space + 1 :]
                    width = after_space
                    last_space = -1
    yield row
