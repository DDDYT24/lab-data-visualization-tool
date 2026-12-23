"""Draw and save a classic chart with Matplotlib, from the plan `processing` builds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from labviz_api.scientific_imports import scientific_module

if TYPE_CHECKING:
    import matplotlib
    import pandas as pd
else:
    matplotlib = scientific_module("matplotlib")
    pd = scientific_module("pandas")

import io
import math
from typing import Any, cast

from .cancellation import CancelToken
from .engine.fit.errors import ProcessingError
from .models import ChartSpec
from .processing import _surface_diagnostic_error, analyze_chart, classic_plan
from .render_fonts import (
    CJK_FONT_ENV,
    RENDER_LOCK,
    _cjk_font_info,
    _contains_cjk,
    cjk_font_properties,
    embed_svg_font,
)
from .render_plan_draw import dense_bars, draw_panel


def _chart_needs_cjk_font(frame: pd.DataFrame, chart: ChartSpec) -> bool:
    visible_text = [
        chart.title,
        chart.subtitle,
        chart.x_axis.title,
        chart.x_axis.unit,
        chart.y_axis.title,
        chart.y_axis.unit,
        *(item.label for item in chart.series),
    ]
    if any(_contains_cjk(value) for value in visible_text):
        return True
    for column in frame.columns:
        if _contains_cjk(column):
            return True
        if not pd.api.types.is_numeric_dtype(frame[column]) and any(
            _contains_cjk(value) for value in frame[column].dropna()
        ):
            return True
    return False


def _analysis_export_note(analyses: list[dict[str, Any]]) -> str:
    notes: list[str] = []
    for analysis in analyses:
        fit = analysis.get("fit")
        if not fit:
            continue
        diagnostic = analysis.get("residualDiagnostic") or {}
        confidence = fit.get("confidenceMethod", "none")
        interval_kind = fit.get("intervalKind", "none")
        if interval_kind == "pointwise-mean":
            interval = f"pointwise {confidence} mean interval"
        elif interval_kind == "prediction":
            interval = f"{confidence} prediction interval"
        elif interval_kind == "simultaneous":
            interval = f"{confidence} simultaneous mean band"
        else:
            interval = "no confidence band"
        rmse = diagnostic.get("rmse")
        residual_note = f", residual RMSE={float(rmse):.4g}" if rmse is not None else ""
        notes.append(
            f"{analysis['label']}: n={fit['sampleSize']}, excluded={fit['excludedCount']}; "
            f"{fit['fitMethod']}, {interval}{residual_note}. "
            "Assumptions: selected model form and representative complete observations. "
            "Deferred: multiplicity correction across series or groups."
        )
    return "\n".join(notes)


def render_chart(
    frame: pd.DataFrame,
    chart: ChartSpec,
    *,
    provenance: dict[str, Any] | None = None,
    tiff_dpi: int | None = None,
    cancellation: CancelToken | None = None,
    _target_figure: Any = None,
    _target_axes: Any = None,
    _frozen_analysis: dict[str, Any] | None = None,
    _series_colors: dict[str, str] | None = None,
    _plan: dict[str, Any] | None = None,
) -> bytes:
    from matplotlib.figure import Figure

    if cancellation is not None:
        cancellation.check()
    if frame.empty:
        raise ProcessingError("There are no rows available to export.", "empty-chart-data")
    export = chart.export_settings
    resolved_font_family: str = export.font_family
    resolved_font_properties: Any | None = None
    if _chart_needs_cjk_font(frame, chart):
        cjk_font = _cjk_font_info()
        if cjk_font is None:
            raise ProcessingError(
                "Chinese labels require a CJK-capable font. Install Noto Sans SC or set "
                f"{CJK_FONT_ENV} to an OFL-compatible font file.",
                "cjk-font-unavailable",
            )
        resolved_font_family = cjk_font[0]
        resolved_font_properties = cjk_font_properties(cjk_font, "sans-serif")
    sizes = {
        "single-column": (3.35, 2.6),
        "double-column": (7.1, 4.4),
        "a4": (8.27, 11.69),
        "custom": (6.0, 4.0),
    }
    figure_size = sizes[export.size_preset]
    if export.size_preset == "custom":
        assert export.width is not None and export.height is not None
        unit_scale = {"in": 1.0, "cm": 1 / 2.54, "mm": 1 / 25.4}[export.unit]
        figure_size = (export.width * unit_scale, export.height * unit_scale)
    if tiff_dpi is not None:
        from .research_tiff import check_raster_size

        check_raster_size(*figure_size, tiff_dpi)
    if figure_size[0] * figure_size[1] * (tiff_dpi or export.dpi) ** 2 > 50_000_000:
        raise ProcessingError(
            "The requested dimensions and DPI would use too much memory. Choose a smaller size.",
            "figure-too-large",
        )

    figure = _target_figure or Figure(figsize=figure_size, dpi=export.dpi)
    column_count = 1 if chart.panel_count == 1 else 2
    row_count = math.ceil(chart.panel_count / column_count)
    axes = _target_axes or [
        figure.add_subplot(
            row_count,
            column_count,
            index + 1,
            projection="3d" if chart.type == "surface3d" else None,
        )
        for index in range(chart.panel_count)
    ]
    derived = _frozen_analysis or analyze_chart(frame, chart)
    if cancellation is not None:
        cancellation.check()
    analyses = derived["series"]
    preview = derived["preview"]
    if chart.type == "surface3d":
        invalid_diagnostics = [
            diagnostic
            for diagnostic in preview["surfaceDiagnostics"]
            if diagnostic["status"] != "valid"
        ]
        if invalid_diagnostics:
            raise _surface_diagnostic_error(invalid_diagnostics[0])
    plan = _plan or classic_plan(frame, chart, derived, series_colors=_series_colors)
    if plan is None:
        raise ProcessingError(
            "The selected 3D points do not span a surface.",
            "invalid-chart-fields",
            reason="other",
            where="",
        )

    for panel_index, axis in enumerate(axes, start=1):
        if cancellation is not None:
            cancellation.check()
        panel_series = [
            (series_index, item)
            for series_index, item in enumerate(chart.series)
            if item.panel == panel_index
        ]
        if not panel_series:
            axis.set_axis_off()
            continue
        secondary_axis: Any | None = None
        if (
            chart.secondary_y_axis.enabled
            and chart.type in {"line", "scatter", "bar"}
            and any(item.y_axis == "secondary" for _, item in panel_series)
        ):
            secondary_axis = axis.twinx()

        draw_panel(
            axis,
            next(p for p in plan["panels"] if p["id"] == str(panel_index)),
            secondary=secondary_axis,
            dense=plan["rendering"]["rasterizePoints"],
        )

        if chart.panel_count == 1:
            axis.set_title(f"{chart.title}\n{chart.subtitle}" if chart.subtitle else chart.title)
        else:
            axis.set_title(f"Panel {panel_index}")
        _configure_legend(axis, export.legend_position)
        if secondary_axis is not None:
            _configure_legend(secondary_axis, export.legend_position)

    if cancellation is not None:
        cancellation.check()
    if _target_axes is not None:
        return b""

    if chart.panel_count > 1:
        figure.suptitle(
            f"{chart.title}\n{chart.subtitle}" if chart.subtitle else chart.title,
            fontsize=export.font_size + 2,
        )
    footer_parts: list[str] = []
    if provenance:
        acquisition = [f"Experiment: {provenance['title']}", f"run: {provenance['runLabel']}"]
        if provenance.get("replicateId"):
            acquisition.append(f"replicate: {provenance['replicateId']}")
        if provenance.get("batchId"):
            acquisition.append(f"batch: {provenance['batchId']}")
        acquisition.extend(
            [
                f"experiment ID: {provenance['experimentId']}",
                f"run ID: {provenance['experimentRunId']}",
            ]
        )
        footer_parts.append("; ".join(acquisition) + ".")
    analysis_note = _analysis_export_note(analyses)
    if analysis_note:
        footer_parts.append(analysis_note)
    footer_note = "\n".join(footer_parts)
    if footer_note:
        figure.text(
            0.01,
            0.01,
            footer_note,
            color="#4B5563",
            fontsize=max(6, export.font_size - 2),
            ha="left",
            va="bottom",
            wrap=True,
        )
    for text in figure.findobj(match=lambda item: hasattr(item, "set_fontfamily")):
        styled_text = cast(Any, text)
        if tiff_dpi is not None and isinstance(styled_text, matplotlib.text.Text):
            from .label_markup import prepare_label

            prepare_label(styled_text)
        if resolved_font_properties is not None:
            styled_text.set_fontproperties(resolved_font_properties)
        else:
            styled_text.set_fontfamily(resolved_font_family)
        if hasattr(styled_text, "get_fontsize") and styled_text.get_fontsize() == 10:
            styled_text.set_fontsize(export.font_size)
    if chart.type == "surface3d":
        # A 3D axis places fixed tick labels only when it is drawn; unplaced, they make
        # tight_layout give up with a warning.
        figure.draw_without_rendering()
    figure.tight_layout(rect=(0, 0.1, 1, 1) if footer_note else None)
    if tiff_dpi is not None:
        from .research_tiff import encode_tiff

        with RENDER_LOCK:
            if cancellation is not None:
                cancellation.check()
            payload = encode_tiff(
                figure,
                tiff_dpi,
                background=export.background_color,
                transparent=export.transparent_background,
            )
        if cancellation is not None:
            cancellation.check()
        return payload
    output = io.BytesIO()
    save_kwargs: dict[str, Any] = {
        "format": export.format,
        "dpi": export.dpi,
        "bbox_inches": "tight",
        "facecolor": "none" if export.transparent_background else export.background_color,
        "transparent": export.transparent_background,
    }
    with RENDER_LOCK:
        if cancellation is not None:
            cancellation.check()
        if export.format == "svg":
            with matplotlib.rc_context({"svg.fonttype": "none"}):
                figure.savefig(output, **save_kwargs)
            if resolved_font_properties is not None:
                if cancellation is not None:
                    cancellation.check()
                output = io.BytesIO(
                    embed_svg_font(
                        output.getvalue(),
                        figure,
                        str(resolved_font_properties.get_file()),
                        resolved_font_family,
                    )
                )
        elif export.format == "pdf":
            with matplotlib.rc_context({"pdf.fonttype": 42}):
                figure.savefig(output, **save_kwargs)
        else:
            figure.savefig(output, **save_kwargs)
    if cancellation is not None:
        cancellation.check()
    return output.getvalue()


def _configure_legend(axis: Any, position: str) -> None:
    handles, labels = axis.get_legend_handles_labels()
    if not handles or position == "none":
        return
    locations = {
        "auto": "best",
        "top": "upper center",
        "bottom": "lower center",
        "left": "center left",
        "right": "center right",
    }
    location = locations[position]
    if location == "best" and dense_bars(axis):
        # The search for the best place tests every bar; see BAR_PATCH_LIMIT.
        location = "upper right"
    axis.legend(handles, labels, loc=location)
