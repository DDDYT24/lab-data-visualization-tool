"""Inspect the saved drawing and its placement at the final print size."""

from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from itertools import combinations, pairwise
from typing import Any, Literal, cast

from .clear_layout import BRACKET_LINE, SMALLEST_NOTE_POINTS
from .dates import place_on_x
from .engine.layers.counts import holds_means
from .engine.layers.heat_grid import COEFFICIENTS
from .engine.stats import SUMMARIES, error_label
from .engine.stats.summaries import SD_MINIMUM
from .panel_texts import CONDITION_NAMES, COUNT_LABEL, RISK_TABLE
from .plan_axes import mark_values
from .plan_notes import numbers_are_clear
from .plan_ticks import states
from .render_plan import axis_below
from .research_contract import ResearchModel
from .research_figure_render import MILLIMETRES_PER_INCH
from .table_proposal import unlike_units

THRESHOLDS = {
    # Nature final submission: at least 5 pt for text and 0.25 pt for strokes.
    # https://www.nature.com/nature/for-authors/final-submission
    "font_pt": 5.0,
    "stroke_pt": 0.25,
    # Nature's minimum at print size for photographic raster artwork.
    "raster_dpi": 300,
    # Advisory CIE76 distance: flag only close pairs after simulating red-green deficiency.
    "color_delta_e": 10.0,
    # Curves in a lower plot cannot be told apart, nor can its axis name three values.
    "survival_plot_mm": 10.0,
    # At n=2, sample SD describes just one pairwise difference. Flag unstable summaries.
    "sd_n": SD_MINIMUM,
    # PLOS Genetics recommends the full distribution at n <= 9 independent observations.
    # Use the summary's declared unit and its frozen n.
    # https://journals.plos.org/plosgenetics/s/submission-guidelines
    "bar_n": 9,
}

# Machado, Oliveira and Fernandes (2009), doi:10.1109/TVCG.2009.113, severity 1.0.
CVD = {
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
}

Severity = Literal["warning", "note"]
MESSAGES: dict[str, tuple[Severity, str, str]] = {
    "text-outside-page": ("warning", "有文字超出页面。", "Text extends outside the page."),
    "missing-glyphs": ("warning", "字体缺少部分字符。", "Fonts lack glyphs for some characters."),
    "fit-table-overlap": (
        "warning",
        "拟合参数表的文字重叠。",
        "Text overlaps in the fit parameter table.",
    ),
    "font-too-small": ("warning", "最终字号低于阈值。", "Text is too small at final size."),
    "stroke-too-thin": ("warning", "最终线宽低于阈值。", "A stroke is too thin at final size."),
    "pdf-type3-font": ("warning", "PDF 含 Type 3 字体。", "The PDF contains Type 3 fonts."),
    "raster-low-dpi": (
        "warning",
        "最终印刷分辨率不足。",
        "Raster resolution is low at final size.",
    ),
    "series-colors-close": (
        "warning",
        "红绿色觉缺陷模拟下的系列颜色过于接近。",
        "Series colors are too similar under red-green color vision deficiency simulation.",
    ),
    "value-axis-unnamed": (
        "warning",
        "数值轴没有名称。请写明测量的量和单位。",
        "The value axis has no name. Say what was measured, and its unit.",
    ),
    "errorbar-type-undisclosed": (
        "warning",
        "图例或说明未标明误差线类型。",
        "The legend or caption omits the error bar type.",
    ),
    "sd-small-n": (
        "warning",
        "部分 SD 误差线的样本量过小。",
        "Some SD bars use very small samples.",
    ),
    "log-nonpositive": (
        "warning",
        "对数轴包含零或负值。",
        "A log axis contains nonpositive values.",
    ),
    "bar-small-n-no-points": (
        "note",
        "部分小样本柱未显示个体点。",
        "Some small-sample bars do not show individual points.",
    ),
    "category-text-overlap": (
        "warning",
        "类别名、计数或溯源文字出现重叠。",
        "Category names, counts, or provenance text overlap.",
    ),
    "text-overlap": (
        "warning",
        "图中有文字互相重叠，或压在显著性括线上。请加大图幅或减少内容。",
        "Text overlaps other text or a bracket. Enlarge the figure or show less in it.",
    ),
    "risk-table-overlap": (
        "warning",
        "风险人数表放不下：其中的文字互相重叠，或压到图中其他文字。请加大图幅、减少刻度或分组。",
        "The number-at-risk table does not fit: its text overlaps itself or other text. "
        "Enlarge the figure, or show fewer time ticks or groups.",
    ),
    "risk-table-crowds-plot": (
        "warning",
        "风险人数表给生存曲线留下的高度不足。请加高图幅或这一行，或减少分组。",
        "The number-at-risk table leaves the survival curves too little height. "
        "Make the figure or its row higher, or show fewer groups.",
    ),
    "peak-numbers-overlap": (
        "warning",
        "图太小，有峰位的数字压在曲线或其他数字上。请加大图幅，或减少曲线。",
        "The plot is too small: numbers of peaks lie on curves or on each other. "
        "Enlarge the figure or show fewer curves.",
    ),
    "units-mixed": (
        "warning",
        "不同单位的量画在了同一根轴或同一个色标上。请每种量各画一张图。",
        "Quantities of different units share one axis or one scale of colours. "
        "Draw each in a figure of its own.",
    ),
    "axis-label-rounded": (
        "warning",
        "有刻度的标签被四舍五入，与刻度的实际数值不符。请编辑此图并重新保存，标签会随之改正。",
        "A tick label is rounded and does not give the value of its tick. "
        "Edit the figure and save it again to correct it.",
    ),
    "tiff-redrawn": (
        "note",
        "此图由其他版本保存。TIFF 由当前版本重新绘制，可能与已保存的 PNG、SVG 和 PDF 不同。",
        "Another version saved this figure. This version draws its TIFF again, "
        "so it can differ from the saved PNG, SVG and PDF.",
    ),
}

ERROR_TYPES = {
    "SD": re.compile(r"\bSD\b|standard[ -]deviation|标准差", re.I),
    "SEM": re.compile(r"\bSEM\b|standard[ -]error|标准误", re.I),
    "CI": re.compile(r"\bCI\b|confidence[ -]interval|置信区间", re.I),
    "IQR": re.compile(r"\bIQR\b|interquartile[ -]range|四分位(?:距|区间)", re.I),
}
#: A line of the counts under a category name, as every version of a chart words them.
COUNT_LINE = re.compile(r"obs=|units=|n = \d|[(（]?\d+(?:–\d+)? (?:readings|个读数)")
ERROR_LABELS = {error_label(key, locale) for key in SUMMARIES for locale in ("en", "zh")} - {None}
SUMMARY_TYPES = {"mean_sd": "SD", "mean_sem": "SEM", "mean_ci95": "CI", "median_iqr": "IQR"}
LEGACY_TYPES = {"standard-deviation": "SD", "standard-error": "SEM", "confidence-interval": "CI"}
# Matplotlib emits uncompressed indirect font dictionaries, even with compressed streams.
PDF_FONT = re.compile(rb"^\d+ \d+ obj\s*<<\s*/Type\s*/Font\b([^<>]*)", re.M)
# The axes of the fit tables below a plot.
FIT_TABLE = "fit-parameter-table-"
SVG = "{http://www.w3.org/2000/svg}"


class PreflightFinding(ResearchModel):
    code: str
    severity: Severity
    panel: str | None
    measured: dict[str, Any]
    zh: str
    en: str


class PreflightReport(ResearchModel):
    findings: list[PreflightFinding]
    warning_count: int
    note_count: int
    width_mm: float
    height_mm: float
    unavailable_panels: list[str]


def finding(code: str, panel: str | None, **measured: Any) -> PreflightFinding:
    severity, zh, en = MESSAGES[code]
    return PreflightFinding(
        code=code, panel=panel, severity=severity, measured=measured, zh=zh, en=en
    )


def linear_rgb(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def lab(color: str, mode: str) -> tuple[float, float, float]:
    rgb = [linear_rgb(int(color[i : i + 2], 16) / 255) for i in (1, 3, 5)]
    r, g, b = [
        min(1, max(0, math.fsum(c * k for c, k in zip(rgb, row, strict=True)))) for row in CVD[mode]
    ]
    # Linear sRGB to XYZ, normalized by the D65 reference white, then CIELAB.
    xyz = (
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883,
    )
    d = 6 / 29
    x, y, z = (c ** (1 / 3) if c > d**3 else c / (3 * d**2) + 4 / 29 for c in xyz)
    return (116 * y - 16, 500 * (x - y), 200 * (y - z))


def close_colors(panel: dict[str, Any]) -> list[dict[str, Any]]:
    series = {
        (mark["group"], mark["color"])
        for mark in panel["marks"]
        if "color" in mark
        and mark["kind"] not in {"errorbar", "summary", "band"}
        and mark["id"].rsplit(":", 2)[-2:-1] not in (["interval"], ["fit"], ["xy-fit"])
        and mark.get("opacity", 1) > 0
    }
    close = []
    for mode in CVD:
        colors = {color: lab(color, mode) for _, color in series}
        pairs = (
            (math.dist(colors[a[1]], colors[b[1]]), a, b)
            for a, b in combinations(sorted(series), 2)
            if a[0] != b[0]
        )
        nearest = min(pairs, default=None)
        if nearest is not None and nearest[0] < THRESHOLDS["color_delta_e"]:
            distance, a, b = nearest
            close.append(
                {
                    "simulation": mode,
                    "deltaE": distance,
                    "groups": [a[0], b[0]],
                    "colors": [a[1], b[1]],
                }
            )
    return close


def classic_sd_counts(mark: dict[str, Any], source: dict[str, Any]) -> list[dict[str, Any]]:
    index = int(mark["id"].rsplit(":", 1)[1])
    series = source["analysis"]["series"][index]
    spec = source["legacySpec"]
    x_field, y_field = spec["xAxis"]["field"], series["field"]
    group_field = spec.get("groupField")
    counts: dict[float, int] = defaultdict(int)
    for row in source["rows"]:
        values = row["values"]
        if group_field and str(values.get(group_field)) != series["group"]:
            continue
        x, y = values.get(x_field), values.get(y_field)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            counts[x] += 1
    return [
        {"group": mark["group"], "x": point["x"], "n": counts[point["x"]]}
        for point in series["uncertainty"]["points"]
        if 0 < counts[point["x"]] < THRESHOLDS["sd_n"]
    ]


def interval_checks(
    plan: dict[str, Any], sources: dict[int, dict[str, Any]], drawn: set[str]
) -> list[PreflightFinding]:
    panel = plan["panels"][0]
    marks = panel["marks"]
    summaries = {
        (mark.get("layer", 0), mark["id"].rsplit(":", 1)[1]): mark
        for mark in marks
        if mark["kind"] == "summary"
    }
    descriptions = "\n".join(
        [
            label
            for label in (
                panel.get("legendCaption") or "",
                # Only the name LabViz writes there: an X column may well be called "SD".
                *(line for line in axis_below(panel)["title"].split("\n") if line in ERROR_LABELS),
                *(entry["label"] for entry in panel["legend"]),
                *plan["disclosures"],
                *(note["text"] for note in panel.get("notes", []) if note["kind"] == "text"),
            )
            if any(label in text for text in drawn)
        ]
    )
    declared = [kind for kind, pattern in ERROR_TYPES.items() if pattern.search(descriptions)]
    missing, small = [], []
    for mark in marks:
        name, _, position = mark["id"].removeprefix(f"L{mark.get('layer', 0)}:").partition(":")
        if mark["kind"] != "errorbar" and not (mark["kind"] == "polyline" and name == "interval"):
            continue
        layer = mark.get("layer", 0)
        source = sources.get(layer, {})
        summary = summaries.get((layer, position)) if name == "interval" else None
        science = source.get("scientific", {})
        error_type = SUMMARY_TYPES.get(
            summary["statistic"] if summary else science.get("spec", {}).get("summary")
        )
        legacy_mode = source.get("legacySpec", {}).get("uncertainty", {}).get("mode")
        if error_type is None:
            error_type = LEGACY_TYPES.get(legacy_mode)
        if error_type is None and len(declared) == 1:
            error_type = declared[0]
        if error_type not in declared:
            missing.append({"mark": mark["id"], "group": mark["group"], "type": error_type})
        if error_type != "SD":
            continue
        if summary and (summary["n"] or THRESHOLDS["sd_n"]) < THRESHOLDS["sd_n"]:
            small.append({"group": mark["group"], "x": mark["x"][0], "n": summary["n"]})
        elif name == "xy-error" and science:
            group = next(g for g in science["groups"] if str(g["position"]) == position)
            small.extend(
                {"group": mark["group"], "x": place_on_x(science, cell["x"]), "n": cell["summaryN"]}
                for cell in group["xySummaries"]
                if (cell["summaryN"] or THRESHOLDS["sd_n"]) < THRESHOLDS["sd_n"]
            )
        elif name == "error" and legacy_mode == "standard-deviation":
            small.extend(classic_sd_counts(mark, source))
    results = []
    if missing:
        results.append(finding("errorbar-type-undisclosed", panel["id"], bars=missing))
    if small:
        results.append(finding("sd-small-n", panel["id"], groups=small, minimum=THRESHOLDS["sd_n"]))
    return results


def svg_style(node: ET.Element) -> dict[str, str]:
    return {
        key.strip(): value.strip()
        for key, _, value in (
            part.partition(":") for part in node.get("style", "").split(";") if ":" in part
        )
    }


def svg_sections(svg: bytes, labels: list[str]) -> list[tuple[str | None, ET.Element]]:
    root = ET.fromstring(svg)
    figure = root.find(f"{SVG}g[@id='figure_1']")
    axes = {f"axes_{i}": label for i, label in enumerate(labels, 1)}
    axes |= {f"{RISK_TABLE}-{label}": label for label in labels}
    if len(labels) == 1:
        axes[RISK_TABLE] = labels[0]
    return [(axes.get(node.get("id", "")), node) for node in (root if figure is None else figure)]


def typography(
    sections: list[tuple[str | None, ET.Element]], plans: dict[str, dict[str, Any]], scale: float
) -> list[PreflightFinding]:
    minima: dict[tuple[str | None, str], float] = {}
    for label, section in sections:
        for node in section.iter():
            if "style" not in node.attrib:
                continue
            style = svg_style(node)
            if node.tag in {SVG + "text", SVG + "tspan"} and "font-size" in style:
                # Matplotlib's SVG viewBox uses one user-space unit per point at native size.
                kind, native = "font", float(style["font-size"].removesuffix("px"))
            elif "stroke" in style and style["stroke"] != "none":
                kind, native = "stroke", float(style.get("stroke-width", "1"))
            else:
                continue
            if native > 0 and style.get("opacity") != "0" and style.get("stroke-opacity") != "0":
                key = label, kind
                minima[key] = min(minima.get(key, math.inf), native)
    for label, plan in plans.items():
        if not plan.get("rendering", {}).get("rasterizePoints"):
            continue
        # Dense series strokes can be flattened into a raster layer inside the SVG.
        key = label, "stroke"
        for mark in plan["panels"][0]["marks"]:
            stroke = mark["kind"] in {"polyline", "segments"} or mark.get("shape") == "stairs"
            if stroke and mark["width"] > 0 and mark.get("opacity", 1) > 0:
                minima[key] = min(minima.get(key, math.inf), mark["width"])
    return [
        finding(
            f"{kind}-too-{'small' if kind == 'font' else 'thin'}",
            label,
            pt=native * scale,
            nativePt=native,
            minimumPt=THRESHOLDS[f"{kind}_pt"],
        )
        for (label, kind), native in minima.items()
        if native * scale < THRESHOLDS[f"{kind}_pt"]
    ]


def text_box(node: ET.Element, metrics: Any, available_fonts: set[str]) -> Any:
    """Ink bounds in the native SVG's point coordinates, including tick rotation."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D

    style = svg_style(node)
    families = [part.strip().strip("'\"") for part in style["font-family"].split(",")]
    font = FontProperties(
        family=[name for name in families if name.lower() in available_fonts] or ["sans-serif"],
        size=float(style["font-size"].removesuffix("px")),
        weight=int(style.get("font-weight", "400")),
        style=cast("Literal['normal', 'italic', 'oblique']", style.get("font-style", "normal")),
    )
    width, height, descent = metrics.get_text_width_height_descent(node.text, font, False)
    left = (
        float(node.get("x", "0"))
        - width * {"start": 0, "middle": 0.5, "end": 1}[style.get("text-anchor", "start")]
    )
    bottom = float(node.get("y", "0")) + descent
    top, right = bottom - height, left + width
    transform = Affine2D()
    # RendererSVG writes a rotation about the anchor or a translation followed by a rotation.
    operations = re.findall(r"(translate|rotate)\(([^)]+)\)", node.get("transform", ""))
    for name, args in reversed(operations):
        values = [float(value) for value in args.replace(",", " ").split()]
        if name == "translate":
            transform.translate(*values)
        elif len(values) == 3:
            transform.rotate_deg_around(values[1], values[2], values[0])
        else:
            transform.rotate_deg(values[0])
    return Path(
        [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
    ).transformed(transform)


def text_role(name: str, texts: list[str], provenance: bool) -> str | None:
    """What a labelled group of the drawing says, and nothing for a group without words."""
    if name.startswith(COUNT_LABEL):
        return "count"
    if name.startswith("text_") and provenance and texts and texts[0].startswith("Input rows="):
        return "provenance"
    return "text" if name.startswith(("text_", CONDITION_NAMES)) else None


def text_overlap(
    sections: list[tuple[str | None, ET.Element]],
    categories: dict[str | None, str],
    provenance: bool,
    scale: float,
) -> list[PreflightFinding]:
    """Text drawn over other text or over the line of a bracket.

    `categories` gives the panels with a category axis, and what the id of its ticks starts with.
    The runs and lines of one label are not compared: they are placed as one.
    """
    from matplotlib import font_manager
    from matplotlib.path import Path
    from matplotlib.textpath import TextToPath

    from .render_fonts import RENDER_LOCK, _cjk_font_info, _contains_cjk

    texts: list[Any] = []
    with RENDER_LOCK:
        metrics = TextToPath()
        available_fonts = {font.name.lower() for font in font_manager.fontManager.ttflist}
        available_fonts.update({"sans-serif", "serif", "monospace"})
        for panel, section in sections:
            # Fit tables have a check of their own.
            if section.get("id", "").startswith(FIT_TABLE):
                continue
            at_risk = section.get("id", "").startswith(RISK_TABLE)
            names = {
                id(group)
                for tick in section.iter(SVG + "g")
                if panel in categories and tick.get("id", "").startswith(categories[panel])
                for group in tick.iter(SVG + "g")
            }
            for group in section.iter(SVG + "g"):
                identifier = group.get("id", "")
                if identifier.startswith(BRACKET_LINE):
                    for line in group.iter(SVG + "path"):
                        points = re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", line.get("d", ""))
                        path = Path([(float(x), float(y)) for x, y in points])
                        texts.append((panel, "bracket", "", path, path.get_extents(), identifier))
                    continue
                rows = [
                    node for node in group.iter(SVG + "text") if node.text and node.text.strip()
                ]
                kind = text_role(identifier, [node.text or "" for node in rows], provenance)
                if kind is None:
                    continue
                if id(group) in names:
                    kind = "category"
                elif at_risk:
                    kind = "risk"
                for node in rows:
                    if "font-size" not in svg_style(node):
                        continue
                    text = node.text or ""
                    if _contains_cjk(text) and (font := _cjk_font_info()):
                        available_fonts.add(font[0].lower())
                    counted = kind == "category" and bool(COUNT_LINE.match(text))
                    role = "count" if counted else kind
                    box = text_box(node, metrics, available_fonts)
                    texts.append((panel, role, text, box, box.get_extents(), id(group)))
    overlaps: dict[tuple[str, str | None], PreflightFinding] = {}
    # Sweep by x and test rotated ink rectangles only where the broad bounds intersect.
    active: list[Any] = []
    for row in sorted(texts, key=lambda row: row[4].x0):
        panel, role, label, box, bounds, group_id = row
        active = [other for other in active if other[4].x1 > bounds.x0]
        for other, other_role, other_label, other_box, other_bounds, other_id in active:
            roles = {role, other_role}
            if "risk" in roles:
                check = "risk-table-overlap"
            else:
                check = "text-overlap" if roles & {"text", "bracket"} else "category-text-overlap"
            if (
                other_id == group_id
                or roles == {"bracket"}
                or {(check, panel), (check, other)} <= overlaps.keys()
                or not bounds.overlaps(other_bounds)
                or not box.intersects_path(other_box, filled="bracket" not in roles)
            ):
                continue
            for name in (panel, other):
                if (check, name) not in overlaps:
                    overlaps[check, name] = finding(
                        check,
                        name,
                        panels=[other, panel],
                        roles=[other_role, role],
                        text=[other_label, label],
                        boundsPt=[
                            [float(v) * scale for v in b.extents] for b in (other_bounds, bounds)
                        ],
                    )
        active.append(row)
    return list(overlaps.values())


@lru_cache(maxsize=32)
def font_codepoints(path: str, face: int, modified: int) -> frozenset[int]:
    from matplotlib.font_manager import get_font

    return frozenset(get_font(path).get_charmap())


def text_geometry(
    sections: list[tuple[str | None, ET.Element]], native: tuple[float, float]
) -> list[PreflightFinding]:
    from pathlib import Path

    from matplotlib import font_manager
    from matplotlib.textpath import TextToPath

    from .render_fonts import RENDER_LOCK

    width, height = (side * 72 for side in native)
    outside: dict[str | None, list[str]] = defaultdict(list)
    missing: dict[str | None, set[str]] = defaultdict(set)
    table_overlaps = []
    earlier: list[Any] = []
    with RENDER_LOCK:
        metrics = TextToPath()
        fonts = {font.name.lower() for font in font_manager.fontManager.ttflist}
        fonts.update({"sans-serif", "serif", "monospace"})
        coverage: dict[tuple[str, ...], set[int]] = {}
        for panel, section in sections:
            table = section.get("id", "").startswith(FIT_TABLE)
            boxes = []
            for text in section.iter(SVG + "text"):
                if not text.text or not text.text.strip() or "font-size" not in svg_style(text):
                    continue
                box = text_box(text, metrics, fonts).get_extents()
                if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
                    outside[panel].append(text.text)
                if table:
                    boxes.append(box)
                style = svg_style(text)
                families = tuple(
                    name
                    for part in style["font-family"].split(",")
                    if (name := part.strip().strip("'\"")).lower() in fonts
                ) or ("sans-serif",)
                if families not in coverage:
                    prop = font_manager.FontProperties(family=list(families))
                    paths = font_manager.fontManager._find_fonts_by_props(prop)
                    coverage[families] = set().union(
                        *(
                            font_codepoints(
                                path, getattr(path, "face_index", 0), Path(path).stat().st_mtime_ns
                            )
                            for path in paths
                        )
                    )
                for char in text.text:
                    if not char.isspace() and ord(char) not in coverage[families]:
                        missing[panel].add(f"U+{ord(char):04X}")
            # A table wider than its panel runs into the next panel's table.
            if any(first.overlaps(second) for first, second in combinations(boxes, 2)) or any(
                box.overlaps(other) for box in boxes for other in earlier
            ):
                table_overlaps.append(finding("fit-table-overlap", panel, textCount=len(boxes)))
            earlier.extend(boxes)
    outside_findings = [
        finding("text-outside-page", panel, text=labels[:10], count=len(labels))
        for panel, labels in outside.items()
    ]
    glyph_findings = [
        finding("missing-glyphs", panel, codePoints=sorted(points)[:20], count=len(points))
        for panel, points in missing.items()
    ]
    return [*outside_findings, *glyph_findings, *table_overlaps]


def raster_checks(
    png: bytes,
    native: tuple[float, float],
    scale: float,
    tiff_dpi: int,
) -> list[PreflightFinding]:
    # IHDR holds pixel dimensions. TIFF exports on demand at the requested resolution.
    # Both renderers truncate fractional pixels, so compare against the same rounding rule.
    png_pixels = (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big"))
    width, height = (side * scale for side in native)
    minimum = THRESHOLDS["raster_dpi"]
    results = []
    for format, (x, y) in (("png", png_pixels), ("tiff", tuple(int(v * tiff_dpi) for v in native))):
        if x < math.floor(width * minimum) or y < math.floor(height * minimum):
            results.append(
                finding(
                    "raster-low-dpi",
                    None,
                    format=format,
                    pixels=[x, y],
                    dpi=min(x / width, y / height),
                    minimumDpi=minimum,
                )
            )
    return results


def inspect_figure(
    *,
    native: tuple[float, float],
    labels: list[str],
    plans: dict[str, dict[str, Any]],
    sources: dict[str, dict[int, dict[str, Any]]],
    svg: bytes,
    png: bytes,
    pdf: bytes,
    provenance: bool,
    width_mm: float | None,
    tiff_dpi: int,
    tiff_redrawn: bool = False,
) -> PreflightReport:
    native_width = native[0] * MILLIMETRES_PER_INCH
    width = native_width if width_mm is None else width_mm
    scale = width / native_width
    sections = svg_sections(svg, labels)
    findings = typography(sections, plans, scale)
    if type3 := sum(
        bool(re.search(rb"/Subtype\s*/Type3\b", font)) for font in PDF_FONT.findall(pdf)
    ):
        findings.append(finding("pdf-type3-font", None, fontCount=type3))
    findings.extend(raster_checks(png, native, scale, tiff_dpi))
    if tiff_redrawn:
        findings.append(finding("tiff-redrawn", None))
    drawn: dict[str | None, set[str]] = defaultdict(set)
    for label, section in sections:
        drawn[label].update(text.text or "" for text in section.iter(SVG + "text"))
        # A wrapped footer is one group with a text element for each line.
        drawn[label].update(
            " ".join(text.text or "" for text in group.iter(SVG + "text"))
            for group in section.iter(SVG + "g")
            if group.get("id", "").startswith("text_")
        )
    for label, plan in plans.items():
        # A standalone chart places its disclosure block at figure level.
        actual = drawn[label]
        if len(labels) == 1 and drawn[None].intersection(plan["disclosures"]):
            actual = actual | drawn[None]
        findings.extend(plan_checks(plan, sources.get(label, {}), actual))
    # The names of a lying panel are the ticks of the axis at its left.
    categories: dict[str | None, str] = {
        label: "ytick_" if plan["panels"][0].get("orientation") else "xtick_"
        for label, plan in plans.items()
        if plan["panels"][0]["axes"]["x"]["scale"] == "category"
    }
    findings.extend(text_overlap(sections, categories, provenance, scale))
    findings.extend(low_plots(sections, plans, scale))
    findings.extend(text_geometry(sections, native))
    warnings = sum(item.severity == "warning" for item in findings)
    return PreflightReport(
        findings=findings,
        warning_count=warnings,
        note_count=len(findings) - warnings,
        # The points of an SVG have six decimals, which make 182.9999998 of a page of 183 mm.
        width_mm=round(width, 4),
        height_mm=round(native[1] * MILLIMETRES_PER_INCH * scale, 4),
        unavailable_panels=[label for label in labels if label not in plans],
    )


def drawn_size(svg: bytes) -> tuple[float, float]:
    """The size of a drawing in inches, with all tables and notes below its plots."""
    # Matplotlib writes the viewBox in points.
    _, root = next(ET.iterparse(io.BytesIO(svg), events=("start",)))
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    return width / 72, height / 72


def inspect_chart(
    *,
    plan: dict[str, Any] | None,
    sources: dict[int, dict[str, Any]],
    svg: bytes,
    png: bytes,
    pdf: bytes,
    width_mm: float | None,
    tiff_dpi: int,
) -> PreflightReport:
    """Inspect a chart drawn on its own, whose one panel is named by its plan."""
    label = plan["panels"][0]["id"] if plan else "A"
    return inspect_figure(
        native=drawn_size(svg),
        labels=[label],
        plans={label: plan} if plan else {},
        sources={label: sources},
        svg=svg,
        png=png,
        pdf=pdf,
        provenance=False,
        width_mm=width_mm,
        tiff_dpi=tiff_dpi,
    )


def small_bars(marks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bars of few values without these values. A mean given without its n is none of them."""
    summaries = {
        (mark.get("layer", 0), mark["id"].rsplit(":", 1)[-1]): mark
        for mark in marks
        if mark["kind"] == "summary" and mark["n"] is not None and mark["n"] <= THRESHOLDS["bar_n"]
    }
    if not summaries:
        return []
    points: dict[tuple[str, str], list[float]] = defaultdict(list)
    for mark in marks:
        if mark["kind"] == "points" and mark["opacity"] > 0:
            points[mark["axis"], mark["group"]].extend(mark["x"])
    for xs in points.values():
        xs.sort()
    small = []
    for mark in marks:
        if mark["kind"] != "rects" or mark["shape"] != "bars":
            continue
        summary = summaries.get((mark.get("layer", 0), mark["id"].rsplit(":", 1)[-1]))
        if summary is None:
            continue
        xs = points[mark["axis"], mark["group"]]
        for left, right in zip(mark["x0"], mark["x1"], strict=True):
            index = bisect_left(xs, left)
            if index == len(xs) or xs[index] > right:
                small.append({"group": mark["group"], "x": (left + right) / 2, "n": summary["n"]})
    return small


def rounded_ticks(ticks: list[dict[str, Any]]) -> list[float]:
    """The values of the ticks of a linear axis whose label is another number than their value."""
    # The shares of a count chart are written "20%".
    if len(ticks) < 2 or any(tick["label"].endswith("%") for tick in ticks):
        return []
    step = min(b["value"] - a["value"] for a, b in pairwise(ticks))
    return [tick["value"] for tick in ticks if not states(tick["label"], tick["value"], step)]


def unlike_quantities(panel: dict[str, Any]) -> list[str]:
    """The names beside one axis of values or one scale of colours that tell of different
    quantities, such as "Temperature (C)" beside "Nitrate"."""
    axes = panel["axes"]
    if axes.get("z") and axes["z"]["title"] in COEFFICIENTS.values():
        # A correlation has no unit.
        return []
    drawn = {mark["group"] for mark in panel["marks"]}
    named = [[entry["label"] for entry in panel["legend"] if entry["label"] in drawn]]
    for axis in (axes["x"], axes["y"]):
        if axis["scale"] == "category":
            lines = (tick["label"].split("\n") for tick in axis["ticks"])
            named.append([" ".join(x for x in name if not COUNT_LINE.match(x)) for name in lines])
    return next(filter(None, map(unlike_units, named)), [])


def low_plots(
    sections: list[tuple[str | None, ET.Element]], plans: dict[str, dict[str, Any]], scale: float
) -> list[PreflightFinding]:
    """Survival plots that their number-at-risk table leaves too low to read, and plots too small
    for the numbers in them."""
    found = []
    for label, section in sections:
        plan = plans.get(label or "")
        if plan is None:
            continue
        panel = plan["panels"][0]
        numbered = any(note.get("at") == "data" for note in panel.get("notes", []))
        if not panel.get("riskTable") and not numbered:
            continue
        # The first path of a plot is its background. The table's own axes have none.
        frame = section.find(f"{SVG}g/{SVG}path")
        if frame is None or not section.get("id", "").startswith("axes_"):
            continue
        corners = re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", frame.get("d", ""))
        xs, ys = ([float(corner[along]) for corner in corners] for along in range(2))
        size = max(xs) - min(xs), max(ys) - min(ys)
        if numbered and not numbers_are_clear(panel, *size, SMALLEST_NOTE_POINTS):
            found.append(finding("peak-numbers-overlap", label))
        if not panel.get("riskTable"):
            continue
        height = size[1] * scale / 72 * MILLIMETRES_PER_INCH
        if height < THRESHOLDS["survival_plot_mm"]:
            found.append(
                finding(
                    "risk-table-crowds-plot",
                    label,
                    plotHeightMm=height,
                    minimumPlotHeightMm=THRESHOLDS["survival_plot_mm"],
                )
            )
    return found


def plan_checks(
    plan: dict[str, Any], sources: dict[int, dict[str, Any]], drawn: set[str]
) -> list[PreflightFinding]:
    panel = plan["panels"][0]
    label, marks = panel["id"], panel["marks"]
    results = interval_checks(plan, sources, drawn)
    if close := close_colors(panel):
        results.append(
            finding("series-colors-close", label, pairs=close, minimum=THRESHOLDS["color_delta_e"])
        )
    value = panel["axes"]["y"]
    if value["scale"] != "category" and not value["title"].strip():
        results.append(finding("value-axis-unnamed", label))
    if unlike := unlike_quantities(panel):
        results.append(finding("units-mixed", label, names=unlike))
    for axis, spec in panel["axes"].items():
        # Figures saved before 2.7 rounded ticks set by hand at steps such as 2.5.
        plain = spec and spec["scale"] == "linear" and not spec.get("dates")
        if spec and plain and (rounded := rounded_ticks(spec["ticks"])):
            results.append(finding("axis-label-rounded", label, axis=axis, ticks=rounded))
        if spec is None or spec["scale"] != "log10":
            continue
        count, minimum = 0, 0.0
        for mark in marks:
            values: Iterable[float]
            if axis == "z":
                if mark["kind"] != "mesh":
                    continue
                values = (v for row in mark["values"] for v in row if v is not None)
            elif axis == "x" or mark.get("axis", "y") == axis:
                values = mark_values(mark, "x" if axis == "x" else "y")
            else:
                continue
            for value in values:
                if value <= 0:
                    count += 1
                    minimum = min(minimum, value)
        if count:
            results.append(
                finding("log-nonpositive", label, axis=axis, count=count, minimum=minimum)
            )
    # The single values behind a mean that the table gave cannot be drawn.
    means = {
        layer
        for layer, source in sources.items()
        if source.get("scientific") and holds_means(source["scientific"])
    }
    if small := small_bars([mark for mark in marks if mark.get("layer", 0) not in means]):
        results.append(
            finding("bar-small-n-no-points", label, groups=small, maximum=THRESHOLDS["bar_n"])
        )
    return results
