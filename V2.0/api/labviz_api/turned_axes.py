"""An upright drawing on a lying panel: the axes with x and y exchanged.

A plan states a lying panel in the x and y of the upright one, so the code that draws marks,
notes and ticks is the same for both. It is handed this in place of the Matplotlib axes, which
puts x down the side and y along the bottom. There is no fallback to the axes themselves: a
method that is not turned here fails instead of drawing upright.
"""

from __future__ import annotations

from typing import Any

# Where a text sits beside its anchor, once left and right have become down and up.
TURNED_ALIGN = {
    "left": "bottom",
    "right": "top",
    "bottom": "left",
    "top": "right",
    "center": "center",
}
# A label along a bracket is read from the top down, as the bracket runs.
ALONG = 270


class TurnedAxes:
    def __init__(self, ax: Any) -> None:
        self.ax = ax

    def get_children(self) -> Any:
        return self.ax.get_children()

    def plot(self, x: Any, y: Any, **style: Any) -> Any:
        return self.ax.plot(y, x, **style)

    def fill_betweenx(self, y: Any, x1: Any, x2: Any, **style: Any) -> Any:
        return self.ax.fill_between(y, x1, x2, **style)

    def errorbar(self, x: Any, y: Any, *, yerr: Any, **style: Any) -> Any:
        return self.ax.errorbar(y, x, xerr=yerr, **style)

    def bar(self, x: Any, height: Any, *, width: Any, bottom: Any, **style: Any) -> Any:
        return self.ax.barh(x, height, height=width, left=bottom, **style)

    def bxp(self, boxes: Any, **style: Any) -> Any:
        return self.ax.bxp(boxes, orientation="horizontal", **style)

    def add_collection(self, collection: Any, **options: Any) -> Any:
        for path in collection.get_paths():
            path.vertices = path.vertices[:, ::-1]
        return self.ax.add_collection(collection, **options)

    def add_patch(self, patch: Any) -> Any:
        """A shaded range, the one patch that notes draw."""
        (x, y), width, height = patch.get_xy(), patch.get_width(), patch.get_height()
        patch.set(xy=(y, x), width=height, height=width)
        return self.ax.add_patch(patch)

    def axhline(self, value: float, **style: Any) -> Any:
        return self.ax.axvline(value, **style)

    def axvline(self, value: float, **style: Any) -> Any:
        return self.ax.axhline(value, **style)

    def text(self, x: float, y: float, text: str, **style: Any) -> Any:
        return self.ax.text(y, x, text, **style)

    def annotate(
        self, text: str, xy: Any, *, xycoords: Any, xytext: Any, ha: str, va: str, **style: Any
    ) -> Any:
        frame = xycoords if isinstance(xycoords, str) else xycoords[::-1]
        return self.ax.annotate(
            text,
            xy[::-1],
            xycoords=frame,
            xytext=xytext[::-1],
            ha=TURNED_ALIGN[va],
            va=TURNED_ALIGN[ha],
            # Upright, only the label of a bracket is centred on what it names.
            rotation=ALONG if ha == "center" else 0,
            **style,
        )

    def set_xscale(self, *scale: Any, **options: Any) -> None:
        self.ax.set_yscale(*scale, **options)

    def set_yscale(self, *scale: Any, **options: Any) -> None:
        self.ax.set_xscale(*scale, **options)

    def set_xticks(self, values: Any, labels: Any, **style: Any) -> None:
        self.ax.set_yticks(values, labels, **style)

    def set_yticks(self, values: Any, labels: Any, **style: Any) -> None:
        self.ax.set_xticks(values, labels, **style)

    def set_xlim(self, low: float, high: float) -> None:
        self.ax.set_ylim(low, high)

    def set_ylim(self, low: float, high: float) -> None:
        self.ax.set_xlim(low, high)

    def set_xlabel(self, title: str) -> None:
        self.ax.set_ylabel(title)

    def set_ylabel(self, title: str) -> None:
        self.ax.set_xlabel(title)

    def grid(self, *shown: Any, axis: str, **style: Any) -> None:
        self.ax.grid(*shown, axis={"x": "y", "y": "x"}[axis], **style)
