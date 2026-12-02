"""One frozen Figure supplies SVG preview and PNG/SVG/PDF artifacts."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

from .processing import RENDER_LOCK, _cjk_font_info, _contains_cjk, embed_svg_font
from .refusals import PreparationError
from .render_plan import build_research_plan
from .render_plan import rasterize_points as rasterize_points
from .render_plan_draw import draw_mark, draw_notes, layer_lift, set_scale
from .research_styles import COLORS as COLORS

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

# Room left of the axis, in inches: the y title and pads, plus one tick label's digits at 10 pt.
LEFT_TITLE_INCHES = 0.4
LEFT_DIGIT_INCHES = 0.09
LEFT_MARGIN = 0.12
# Vector files keep their text as text: TrueType in PDF (not Type 3), <text> in SVG (not paths).
VECTOR_TEXT: dict[RcKeyType, Any] = {"pdf.fonttype": 42, "svg.fonttype": "none"}


def render_chart(result: dict[str, Any]) -> dict[str, bytes]:
    return draw_plan(build_research_plan(result))


def draw_plan(
    plan: dict[str, Any], *, target_figure: Any = None, target_axis: Any = None
) -> dict[str, bytes]:
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from .research_raster import freeze_raster_layers

    with RENDER_LOCK:
        panel = plan["panels"][0]
        figure = target_figure or Figure(figsize=(8, 5.5), dpi=300)
        ax = target_axis if target_axis is not None else figure.subplots()
        for mark in panel["marks"]:
            draw_mark(ax, mark, plan["rendering"]["rasterizePoints"])
        x_axis, y_axis = panel["axes"]["x"], panel["axes"]["y"]
        set_scale(ax, "x", x_axis["scale"])
        set_scale(ax, "y", y_axis["scale"])
        ax.set_xticks(
            [tick["value"] for tick in x_axis["ticks"]],
            [tick["label"] for tick in x_axis["ticks"]],
            rotation=30 if len(x_axis["ticks"]) > 4 else 0,
        )
        ax.set_xlim(*x_axis["domain"])
        if panel["legend"] or panel.get("legendCaption"):
            legend = ax.legend(
                title=panel.get("legendCaption"),
                title_fontsize=8,
                handles=[
                    Line2D([0], [0], color=entry["color"], label=entry["label"])
                    for entry in panel["legend"]
                ],
                fontsize=8,
                loc="best",
            )
            # Above the top layer, as the notes are.
            legend.set_zorder(legend.get_zorder() + layer_lift(panel["marks"]))
        ax.set_title(panel["title"], pad=14, wrap=True)
        ax.set_ylabel(y_axis["title"])
        for name in ("x", "y"):
            if panel["axes"][name]["grid"]:
                ax.grid(axis=name, alpha=0.2)
            else:
                ax.grid(False, axis=name)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(
            [tick["value"] for tick in y_axis["ticks"]],
            [tick["label"] for tick in y_axis["ticks"]],
        )
        ax.set_ylim(*y_axis["domain"])
        draw_notes(ax, panel.get("notes", []), layer_lift(panel["marks"]))
        if target_axis is not None:
            return {}
        figure.text(0.1, 0.02, "\n".join(plan["disclosures"]), fontsize=8)
        widest = max(len(tick["label"]) for tick in y_axis["ticks"])
        left = (LEFT_TITLE_INCHES + widest * LEFT_DIGIT_INCHES) / figure.get_figwidth()
        figure.subplots_adjust(left=max(LEFT_MARGIN, left), right=0.96, top=0.86, bottom=0.24)
        texts = figure.findobj(Text)
        for text in texts:
            text.set_parse_math(False)
        info = None
        if any(_contains_cjk(text.get_text()) for text in texts):
            info = _cjk_font_info()
            if info is None:
                raise PreparationError(
                    "chart-cjk-font", "A CJK font is required for Chinese labels."
                )
            # The bundled file draws every text; the family name lets SVG text find the glyphs
            # embed_svg_font adds.
            for text in texts:
                text.set_fontproperties(
                    font_manager.FontProperties(
                        family=[info[0], "sans-serif"], fname=info[1], size=text.get_fontsize()
                    )
                )
        artifacts = {}
        with rc_context(VECTOR_TEXT):
            for kind in ("png", "svg", "pdf"):
                if kind == "svg":
                    # PNG retains its original direct Agg drawing; only vector containers
                    # reuse the approved final-layout 300 dpi data layer.
                    freeze_raster_layers(figure)
                output: Any = io.StringIO() if kind == "svg" else io.BytesIO()
                figure.savefig(
                    output,
                    format=kind,
                    backend="module://labviz_api.research_svg_backend" if kind == "svg" else None,
                    facecolor="white",
                    metadata={"Creator": "LabViz scientific-charts-v1"} if kind != "png" else None,
                )
                artifacts[kind] = (
                    output.getvalue().encode("utf-8") if kind == "svg" else output.getvalue()
                )
        if info is not None:
            artifacts["svg"] = embed_svg_font(artifacts["svg"], figure, info[1], info[0])
        figure.clear()
        return artifacts
