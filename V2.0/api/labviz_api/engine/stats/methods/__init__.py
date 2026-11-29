"""Statistical methods: one entry per test, listed in the registry.

A method takes the values of the units (one list per group, or the paired readings) and returns
its numbers. Which units and groups, and what is stored with the result, is the chart's business
(`research_tests.py`); a method only computes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .base import Inputs, Method, Outcome
from .groups import GROUPS
from .location import LOCATION

METHODS: dict[str, Method] = {entry.key: entry for entry in (*LOCATION, *GROUPS)}

# The literal type of the contracts is the registry's own keys.
if TYPE_CHECKING:
    MethodKey = str
else:
    MethodKey = Literal[tuple(METHODS)]

__all__ = ["METHODS", "Inputs", "Method", "MethodKey", "Outcome"]
