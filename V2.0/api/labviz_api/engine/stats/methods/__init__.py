"""Statistical methods: one entry per test, listed in the registry.

A method takes the values of the units (one list per group or cell, the paired readings, each
unit's readings over the repeated factor, or the x and y of each unit) and returns its numbers.
Which units and groups, and what is stored with the result, is the chart's business
(`research_tests.py`); a method only computes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .association import ASSOCIATION
from .base import Inputs, Method, Outcome
from .contingency import CONTINGENCY
from .factorial import FACTORIAL
from .groups import GROUPS
from .location import LOCATION
from .mixed import MIXED
from .repeated import REPEATED
from .survival import SURVIVAL

METHODS: dict[str, Method] = {
    entry.key: entry
    for entry in (
        *LOCATION,
        *GROUPS,
        *FACTORIAL,
        *REPEATED,
        *MIXED,
        *ASSOCIATION,
        *CONTINGENCY,
        *SURVIVAL,
    )
}

# The literal type of the contracts is the registry's own keys.
if TYPE_CHECKING:
    MethodKey = str
else:
    MethodKey = Literal[tuple(METHODS)]

__all__ = ["METHODS", "Inputs", "Method", "MethodKey", "Outcome"]
