"""The chart kind registry. A kind is one entry module, listed here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NoReturn

from ...refusals import later_version
from . import (
    bar_points,
    box_points,
    factor_bar,
    factor_strip,
    frequency,
    grouped_strip,
    heat_grid,
    offset_lines,
    paired,
    peaks,
    violin,
    xy,
)
from .base import FirstOf, Layer


class Layers(dict[str, Layer]):
    def __missing__(self, kind: str) -> NoReturn:
        # A kind that is asked for comes from a request already checked, or from a saved chart.
        raise later_version()


LAYERS: dict[str, Layer] = Layers(
    (entry.LAYER.kind, entry.LAYER)
    for entry in (
        grouped_strip,
        paired,
        violin,
        bar_points,
        box_points,
        factor_strip,
        factor_bar,
        xy,
        peaks,
        frequency,
        heat_grid,
        offset_lines,
    )
)


def first_chart(shows: FirstOf) -> str:
    """The kind that a new table is first drawn as, by what is to be seen of it."""
    return next(layer.kind for layer in LAYERS.values() if layer.first_for == shows)


# The literal type of the contracts is the registry's own keys.
if TYPE_CHECKING:
    LayerKind = str
else:
    LayerKind = Literal[tuple(LAYERS)]
