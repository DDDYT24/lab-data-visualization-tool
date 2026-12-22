"""What every Matplotlib export shares: the headless backend, the Chinese font and the save lock."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import matplotlib
else:
    matplotlib = scientific_module("matplotlib")

import base64
import io
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

if os.environ.get("LABVIZ_DESKTOP_MODE") == "1":
    os.environ["MPLBACKEND"] = "Agg"
else:
    matplotlib.use("Agg")

CJK_FONT_ENV = "LABVIZ_CJK_FONT_PATH"
CJK_FONT_NAMES = (
    "NotoSansSC-Regular.ttf",
    # Windows can install this one. Matplotlib draws its default weight, Thin.
    "NotoSansSC-VF.ttf",
    "NotoSansCJKsc-Regular.otf",
    "NotoSansCJK-Regular.ttc",
    "msyh.ttc",
    "simsun.ttc",
    "Deng.ttf",
    "PingFang.ttc",
)


def _cjk_font_candidates() -> list[Path]:
    candidates: list[Path] = []
    configured = os.environ.get(CJK_FONT_ENV, "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())

    asset_root = Path(__file__).resolve().parents[2] / "assets" / "fonts"
    candidates.extend(asset_root / name for name in CJK_FONT_NAMES)

    windir = os.environ.get("WINDIR", "")
    if windir:
        candidates.extend(Path(windir) / "Fonts" / name for name in CJK_FONT_NAMES)

    candidates.extend(
        Path(path) / name
        for path in (
            "/usr/share/fonts/opentype/noto",
            "/usr/share/fonts/truetype/noto",
            "/usr/local/share/fonts",
            "/System/Library/Fonts",
            "/Library/Fonts",
        )
        for name in CJK_FONT_NAMES
    )
    return candidates


@lru_cache(maxsize=1)
def _cjk_font_info() -> tuple[str, str] | None:
    """Return a registered CJK family and its source path, if one is available."""
    from matplotlib import font_manager

    seen: set[Path] = set()
    for candidate in _cjk_font_candidates():
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            font_manager.fontManager.addfont(str(resolved))
            family = font_manager.FontProperties(fname=str(resolved)).get_name()
        except (OSError, RuntimeError, ValueError):
            continue
        if family:
            # Text that names the family must be drawn from this file. An installed copy of the
            # same family (Windows can add its own Noto Sans SC, another revision with other
            # metrics) would otherwise win the lookup, and exports would depend on the machine.
            # addfont above cleared matplotlib's lookup cache, so no stale match remains.
            manager = font_manager.fontManager
            manager.ttflist = [
                font
                for font in manager.ttflist
                if font.name != family or Path(font.fname).resolve() == resolved
            ]
            return family, str(resolved)
    return None


def cjk_font_properties(
    info: tuple[str, str], generic: str, size: float | str | None = None
) -> Any:
    """The CJK file for every glyph, with its family name for the text SVG viewers draw."""
    from matplotlib.font_manager import FontProperties

    return FontProperties(family=[info[0], generic], fname=info[1], size=size)


#: Matplotlib's rcParams are global and `rc_context` restores a snapshot of all of them on exit,
#: so two threads saving with different settings can undo each other mid-save. Every save that
#: sets rcParams holds this lock: classic_chart_render, research_chart_render and
#: research_figure_render.
RENDER_LOCK = threading.RLock()


def embed_svg_font(svg: bytes, figure: Any, font_path: str, family: str) -> bytes:
    """Embed the glyphs a figure's text uses, so SVG text renders without the OS font."""
    from fontTools import subset

    font = subset.load_font(font_path, subset.Options())
    subsetter = subset.Subsetter()
    subsetter.populate(
        text="".join(item.get_text() for item in figure.findobj(matplotlib.text.Text))
    )
    subsetter.subset(font)
    font_buffer = io.BytesIO()
    font.save(font_buffer)
    font.close()
    encoded = base64.b64encode(font_buffer.getvalue()).decode("ascii")
    css = (
        f"<style>@font-face{{font-family:'{family}';"
        f"src:url(data:font/ttf;base64,{encoded}) format('truetype');}}</style>"
    )
    return svg.replace(b"<defs>", b"<defs>" + css.encode("utf-8"), 1)


def _contains_cjk(value: object) -> bool:
    text = str(value)
    return any(
        0x2E80 <= ord(character) <= 0x2FFF
        or 0x3040 <= ord(character) <= 0x30FF
        or 0x31A0 <= ord(character) <= 0x31FF
        or 0x3400 <= ord(character) <= 0x4DBF
        or 0x4E00 <= ord(character) <= 0x9FFF
        or 0xAC00 <= ord(character) <= 0xD7AF
        for character in text
    )
