"""The statistics registry. A method is an entry, listed here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .summaries import MEAN, MEAN_CI95, MEAN_SD, MEAN_SEM, MEDIAN, MEDIAN_IQR, Summary

SUMMARIES: dict[str, Summary] = {
    entry.key: entry for entry in (MEAN, MEDIAN, MEAN_SD, MEAN_SEM, MEAN_CI95, MEDIAN_IQR)
}

# The literal types of the contracts are the registry's own keys.
if TYPE_CHECKING:
    SummaryKey = str
    SummaryChoice = str
else:
    SummaryKey = Literal[tuple(SUMMARIES)]
    SummaryChoice = Literal[("none", *SUMMARIES)]


def summary_label(key: str, locale: str) -> str:
    """Legacy captions keep their stored spelling."""
    summary = SUMMARIES.get(key)
    if summary and (summary.half_width or summary.quartiles):
        return str(getattr(summary.label, locale))
    return key


def error_label(key: str, locale: str) -> str | None:
    """A summary and its error bars in the few words an axis has room for; None without bars."""
    summary = SUMMARIES.get(key)
    if summary is None or not (summary.half_width or summary.quartiles):
        return None
    return str(getattr(summary.short or summary.label, locale))
