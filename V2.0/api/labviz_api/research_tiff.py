"""On-demand LZW TIFF at the physical size of the frozen layout."""

import io
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from PIL.TiffImagePlugin import STRIPBYTECOUNTS, STRIPOFFSETS, ImageFileDirectory_v2

from .refusals import PreparationError

DEFAULT_TIFF_DPI = 600
MAX_FIGURE_SIDE_PIXELS = 32_768
MAX_FIGURE_PIXELS = 200_000_000


@contextmanager
def tiff_work(slots: Any, execution: Any) -> Iterator[None]:
    if not slots.acquire(blocking=False):
        raise PreparationError("research-busy", "Research processing is busy. Retry shortly.")
    try:
        with execution:
            yield
    finally:
        slots.release()


def tiff_resolution(value: str) -> int:
    if re.fullmatch(r"[0-9]{3,4}", value) and 300 <= int(value) <= 1200:
        return int(value)
    raise PreparationError("tiff-dpi", "Enter a whole-number TIFF resolution from 300 to 1200 dpi.")


def check_raster_size(width: float, height: float, dpi: int) -> None:
    w, h = width * dpi, height * dpi
    if max(w, h) > MAX_FIGURE_SIDE_PIXELS or w * h > MAX_FIGURE_PIXELS:
        raise PreparationError(
            "figure-canvas-too-large", "Choose a smaller canvas or a lower resolution."
        )


def encode_tiff(figure: Any, dpi: int, *, background: str, transparent: bool = False) -> bytes:
    # Matplotlib's Agg TIFF backend hands its full-resolution RGBA buffer directly to Pillow.
    stream = io.BytesIO()
    figure.savefig(
        stream,
        format="tiff",
        dpi=dpi,
        facecolor=background,
        transparent=transparent,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    # libtiff aligns the directory to an even offset. When the final LZW strip
    # ends at an odd offset, Pillow's in-memory encoder can leave that byte unset.
    # Normalize only the proven alignment gap, outside the compressed strips.
    stream.seek(0)
    directory = ImageFileDirectory_v2(stream.read(8))
    start = directory.next
    stream.seek(start)
    directory.load(stream)
    strips_end = max(
        offset + size
        for offset, size in zip(directory[STRIPOFFSETS], directory[STRIPBYTECOUNTS], strict=True)
    )
    if start % 2 == 0 and start - strips_end == 1:
        stream.seek(strips_end)
        stream.write(b"\0")
    return stream.getvalue()
