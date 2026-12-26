"""The one place that reads what LabViz has saved, for the version that runs now.

Saved work was checked when it was saved. What this version does not take was saved by a later one,
and is refused by that name instead of being read without the part that is unknown.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .refusals import later_version
from .research_preparation import PreparationPlan


def table_plan(saved: str | dict[str, Any]) -> PreparationPlan:
    """The recipe a table was prepared with, as text or out of a prepared table."""
    try:
        if isinstance(saved, str):
            return PreparationPlan.model_validate_json(saved)
        return PreparationPlan.model_validate(saved)
    except ValidationError as error:
        raise later_version() from error
