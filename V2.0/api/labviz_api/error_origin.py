"""Where in this package an error arose, for the problem report."""

from __future__ import annotations

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def origin(error: BaseException) -> str:
    """The kind of an error and the last line of this package it passed."""
    if (told := error.__dict__.get("origin")) is not None:
        # By the export process, whose lines the traceback here does not have.
        return str(told)
    found = ""
    step = error.__traceback__
    while step is not None:
        path = Path(step.tb_frame.f_code.co_filename)
        if path.is_relative_to(PACKAGE):
            found = f" in {path.relative_to(PACKAGE).as_posix()}:{step.tb_lineno}"
        step = step.tb_next
    return type(error).__name__ + found if found else ""
