"""Numeric field validation for classic analysis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

from .errors import ProcessingError

if TYPE_CHECKING:
    import pandas as pd
else:
    pd = scientific_module("pandas")


def _numeric(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ProcessingError(
            f"Chart fields are missing: {', '.join(missing)}",
            "invalid-chart-fields",
            reason="missing",
            where=", ".join(missing),
        )
    non_numeric = [column for column in columns if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise ProcessingError(
            f"Numeric fields are required: {', '.join(non_numeric)}",
            "invalid-chart-fields",
            reason="text",
            where=", ".join(non_numeric),
        )


def require_finite_pairs(x: list[float], y: list[float]) -> None:
    if len(x) != len(y) or not all(map(math.isfinite, x)) or not all(map(math.isfinite, y)):
        raise ProcessingError(
            "Fit paired finite x and y values.", "invalid-chart-fields", reason="other", where=""
        )
