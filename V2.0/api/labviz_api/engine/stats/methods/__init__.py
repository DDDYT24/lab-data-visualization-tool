"""Statistical methods: one entry per test, listed in the registry.

A method takes the values of the units (one list per group or cell, the paired readings, or each
unit's readings over the repeated factor) and returns its numbers. Which units and groups, and what
is stored with the result, is the chart's business (`research_tests.py`); a method only computes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .base import Inputs, Method, Outcome
from .factorial import FACTORIAL
from .groups import GROUPS
from .location import LOCATION
from .repeated import REPEATED

METHODS: dict[str, Method] = {
    entry.key: entry for entry in (*LOCATION, *GROUPS, *FACTORIAL, *REPEATED)
}

# The literal type of the contracts is the registry's own keys.
if TYPE_CHECKING:
    MethodKey = str
else:
    MethodKey = Literal[tuple(METHODS)]

__all__ = ["METHODS", "Inputs", "Method", "MethodKey", "Outcome"]
