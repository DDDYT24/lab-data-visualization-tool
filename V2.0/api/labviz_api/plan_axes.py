"""Axis controls on a finished plan: log and symlog scales, manual domains and ticks.

Marks stay in data values; `plan_ticks` places them and chooses the ticks.
"""

from __future__ import annotations

import copy
from typing import Any

from .engine.layers.base import OUTLINE, RESIDUALS
from .plan_ticks import PLAIN_CONTROL, controlled_axis, move_x, nice_axis
from .refusals import PreparationError
from .render_plan import plan_hash

X_FIELDS = {
    "points": ("x",),
    "polyline": ("x",),
    "band": ("x",),
    "errorbar": ("x",),
    "segments": ("x0", "x1"),
    "summary": ("x0", "x1"),
    "rects": ("x0", "x1"),
    "mesh": ("x",),
}
Y_FIELDS = {
    "points": ("y",),
    "polyline": ("y",),
    "band": ("lower", "upper"),
    "segments": ("y0", "y1"),
    "violin": ("grid",),
    "summary": ("y",),
    "rects": ("y0", "y1"),
    "box": ("low", "q1", "median", "q3", "high", "outliers"),
    "mesh": ("y",),
}


def mark_values(mark: dict[str, Any], dimension: str) -> list[float]:
    """Every value a mark places along x or y."""
    kind = mark["kind"]
    if dimension == "x":
        if kind in ("violin", "box"):
            half = mark.get("halfWidth") or max(mark.get("halfWidths", [0.0]))
            return [mark["position"] - half, mark["position"] + half]
        fields = X_FIELDS[kind]
    elif kind == "errorbar":
        return [
            y + sign * error
            for y, error in zip(mark["y"], mark["error"], strict=True)
            for sign in (-1, 1)
        ]
    else:
        fields = Y_FIELDS[kind]
    found: list[float] = []
    for field in fields:
        value = mark[field]
        found.extend(value if isinstance(value, list) else [value])
    return found


def rebase_histograms(panel: dict[str, Any]) -> None:
    """Histogram bins on a log count axis rise from the axis floor, not from zero.

    A bin at or below the floor, an empty one included, keeps zero height, so it draws
    nothing and the bins stay one continuous outline.
    """
    floor = panel["axes"]["y"]["domain"][0]
    for mark in panel["marks"]:
        if mark["kind"] == "rects" and mark.get("axis", "y") == "y":
            mark["y0"] = [floor] * len(mark["y1"])
            mark["y1"] = [max(count, floor) for count in mark["y1"]]
        elif OUTLINE in mark["id"]:
            mark["y"] = [max(count, floor) for count in mark["y"]]


def apply_axis_controls(
    plan: dict[str, Any], controls: list[dict[str, Any] | None], *, saved: bool = False
) -> dict[str, Any]:
    """A copy of the plan with one `{x, y}` control per panel applied; None leaves a panel."""
    if len(controls) != len(plan["panels"]):
        raise ValueError("One axis control per panel is required.")
    changed = copy.deepcopy(plan)
    for panel, control in zip(changed["panels"], controls, strict=True):
        for dimension in ("x", "y"):
            wanted = (control or {}).get(dimension) or {}
            axis = panel["axes"][dimension]
            if {**PLAIN_CONTROL, **wanted} == PLAIN_CONTROL and (
                saved or axis["scale"] != "log10" or "scale" not in wanted
            ):
                continue
            if saved and axis["scale"] == "log10" and wanted.get("scale") == "linear":
                # Saved v2 controls serialized their default scale, even with only limits/ticks.
                wanted = {**wanted, "scale": "log10"}
            if panel["axes"]["z"] is not None:
                raise PreparationError("axis-control-3d", "A 3D panel keeps linear axes.")
            counts = dimension == "y" and wanted.get("scale") == "log10"
            if counts and any(
                mark["kind"] == "rects" and mark["shape"] == "bars" for mark in panel["marks"]
            ):
                raise PreparationError(
                    "axis-log-bars", "Bars start at zero, so they keep a linear axis."
                )
            if (
                dimension == "y"
                and wanted.get("scale", "linear") != "linear"
                and any(mark["id"].endswith(RESIDUALS) for mark in panel["marks"])
            ):
                # They are drawn below the data at the same scale, not at values of the axis.
                raise PreparationError(
                    "axis-residuals-linear", "The residuals under the peaks need a linear axis."
                )
            if (
                dimension == "y"
                and not axis["ticks"]
                and (wanted.get("scale", "linear") != "linear" or wanted.get("ticks"))
            ):
                raise PreparationError(
                    "axis-offset-linear",
                    "Offset curves have a linear vertical axis without numbers.",
                )
            zero = axis.get("zero")
            if zero and wanted.get("scale", "log10") != "log10":
                # These scales have a 0 of their own.
                move_x(panel["marks"], zero["at"], 0.0)
                for mark in panel["marks"]:
                    mark.pop("breaks", None)
                axis = {key: value for key, value in axis.items() if key != "zero"}
                xs = [x for mark in panel["marks"] for x in mark_values(mark, "x")]
                axis["domain"] = list(nice_axis(min(xs), max(xs))[0])
            values = [
                value
                for mark in panel["marks"]
                if dimension == "x" or mark.get("axis", "y") == "y"
                for value in (
                    # A log count axis is framed by the counts; bases and empty bins have none.
                    [count for count in mark["y1" if "y1" in mark else "y"] if count > 0]
                    if counts and (mark["kind"] == "rects" or OUTLINE in mark["id"])
                    else mark_values(mark, dimension)
                )
            ]
            panel["axes"][dimension] = controlled_axis(axis, wanted, values)
            if counts:
                rebase_histograms(panel)
    changed["planHash"] = plan_hash(changed)
    return changed
