"""One frozen Figure supplies SVG preview and PNG/SVG/PDF artifacts."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

from .label_markup import prepare_label
from .processing import RENDER_LOCK, _cjk_font_info, _contains_cjk, embed_svg_font
from .refusals import PreparationError
from .render_plan import build_research_plan
from .render_plan import rasterize_points as rasterize_points
from .render_plan_draw import draw_mark, draw_notes, layer_lift, set_scale
from .research_styles import COLORS as COLORS
from .research_tiff import DEFAULT_TIFF_DPI, check_raster_size, encode_tiff

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

# Room left of the axis, in inches: the y title and pads, plus one tick label's digits at 10 pt.
LEFT_TITLE_INCHES = 0.4
LEFT_DIGIT_INCHES = 0.09
LEFT_MARGIN = 0.12
# Vector files keep their text as text: TrueType in PDF (not Type 3), <text> in SVG (not paths).
VECTOR_TEXT: dict[RcKeyType, Any] = {"pdf.fonttype": 42, "svg.fonttype": "none"}
TABLE_ROW_INCHES = 0.19
TABLE_GAP_INCHES = 0.28


def _draw_parameter_tables(axis: Any, tables: list[dict[str, Any]]) -> None:
    axis.set_axis_off()
    row_count = sum(len(table["rows"]) + 2 for table in tables)
    axis.set(xlim=(0, 1), ylim=(0, row_count))
    line = row_count
    for table in tables:
        axis.text(0, line - 0.5, table["title"], va="center", fontsize=9, weight="bold")
        line -= 1
        for i, row in enumerate([table["columns"], *table["rows"]]):
            for x, alignment, value in zip(
                (0.02, 0.25, 0.68, 0.98), ("left", "left", "right", "right"), row, strict=True
            ):
                axis.text(
                    x,
                    line - 0.5,
                    value,
                    ha=alignment,
                    va="center",
                    fontsize=8,
                    weight="bold" if i == 0 else "normal",
                )
            axis.axhline(line, color="#d4dce5", linewidth=0.45)
            line -= 1
        axis.axhline(line, color="#d4dce5", linewidth=0.45)


def _draw_panel_table(axis: Any, panel: dict[str, Any]) -> None:
    risk = panel.get("riskTable")
    if risk is None:
        _draw_parameter_tables(axis, panel["parameterTables"])
        return

    x_axis = panel["axes"]["x"]
    rows = risk["rows"]
    axis.set_axis_off()
    axis.set_gid("survival-risk-table")
    axis.set(xlim=x_axis["domain"], ylim=(0, len(rows) + 1))
    left_and_row = axis.get_yaxis_transform()
    axis.text(
        0,
        len(rows) + 0.5,
        risk["title"],
        transform=left_and_row,
        fontsize=9,
        weight="bold",
        va="center",
    )
    for i, row in enumerate(rows):
        y = len(rows) - i - 0.5
        axis.annotate(
            row["group"],
            (0, y),
            xycoords=left_and_row,
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color=row["color"],
        )
        for tick, count in zip(x_axis["ticks"], row["counts"], strict=True):
            axis.text(tick["value"], y, str(count), ha="center", va="center", fontsize=8)


def render_chart(result: dict[str, Any]) -> dict[str, bytes]:
    return draw_plan(build_research_plan(result))


def draw_plan(
    plan: dict[str, Any],
    *,
    target_figure: Any = None,
    target_axis: Any = None,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
    tiff_dpi: int = DEFAULT_TIFF_DPI,
) -> dict[str, bytes]:
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from .research_raster import freeze_raster_layers

    with RENDER_LOCK:
        panel = plan["panels"][0]
        risk = panel.get("riskTable")
        table_rows = (
            len(risk["rows"]) + 1
            if risk
            else sum(len(table["rows"]) + 2 for table in panel.get("parameterTables") or [])
        )
        table_height = TABLE_ROW_INCHES * table_rows
        extra_height = table_height + TABLE_GAP_INCHES if table_rows else 0
        if "tiff" in formats:
            check_raster_size(8, 5.5 + extra_height, tiff_dpi)
        figure = target_figure or Figure(figsize=(8, 5.5 + extra_height), dpi=300)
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
            legend_position: dict[str, Any] = {"loc": "best"}
            if plan["source"]["kind"] == "contingency":
                # Stacks and counts fill the plot, so the legend sits below the group labels.
                legend_position = {
                    "loc": "upper center",
                    "bbox_to_anchor": (0.5, -0.15),
                    "ncols": min(4, len(panel["legend"])),
                }
            legend = ax.legend(
                title=panel.get("legendCaption"),
                title_fontsize=8,
                handles=[
                    Line2D(
                        [0],
                        [0],
                        color=entry["color"],
                        label=entry["label"],
                        linestyle="--" if entry["symbol"] == "dashed" else "-",
                    )
                    for entry in panel["legend"]
                ],
                fontsize=8,
                **legend_position,
            )
            # Above the top layer, as the notes are.
            legend.set_zorder(legend.get_zorder() + layer_lift(panel["marks"]))
        ax.set_title(panel["title"], pad=14, wrap=True)
        ax.set_ylabel(y_axis["title"])
        if table_rows:
            ax.set_xlabel(x_axis["title"])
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
            if table_rows and (slot := ax.get_subplotspec()) is not None:
                # Keep the chart and its table inside the figure panel's allotted cell.
                fraction = min(0.45, table_height / (table_height + 3))
                cells = slot.subgridspec(2, 1, height_ratios=[1 - fraction, fraction], hspace=0.5)
                ax.set_subplotspec(cells[0])
                _draw_panel_table(figure.add_subplot(cells[1]), panel)
            return {}
        height = figure.get_figheight()
        figure.text(
            0.1, 0.11 / height if table_rows else 0.02, "\n".join(plan["disclosures"]), fontsize=8
        )
        widest = max(len(tick["label"]) for tick in y_axis["ticks"])
        left = (LEFT_TITLE_INCHES + widest * LEFT_DIGIT_INCHES) / figure.get_figwidth()
        left = max(LEFT_MARGIN, left)
        if risk:
            group_width = max(len(row["group"]) for row in risk["rows"]) * LEFT_DIGIT_INCHES
            left = max(left, min(0.42, (0.22 + group_width) / figure.get_figwidth()))
        if table_rows:
            # Keep the plot's physical size and put the rows below its axis labels.
            table_axis = figure.add_axes((left, 0.88 / height, 0.96 - left, table_height / height))
            _draw_panel_table(table_axis, panel)
        figure.subplots_adjust(
            left=left,
            right=0.96,
            top=1 - 0.77 / height if table_rows else 0.86,
            bottom=(1.32 + extra_height) / height if table_rows else 0.24,
        )
        texts = figure.findobj(Text)
        for text in texts:
            prepare_label(text)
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
            # Render from native marks before vector formats freeze dense point layers at 300 dpi.
            if "tiff" in formats:
                artifacts["tiff"] = encode_tiff(figure, tiff_dpi, background="white")
            for kind in formats:
                if kind == "tiff":
                    continue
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
        if info is not None and "svg" in artifacts:
            artifacts["svg"] = embed_svg_font(artifacts["svg"], figure, info[1], info[0])
        figure.clear()
        return artifacts
