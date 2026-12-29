"""Inspectable, immutable research output ZIPs; not project backups."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from pydantic import Field

from . import saved_work
from .dates import date_text
from .engine.layers import LAYERS, xy
from .engine.layers.counts import count_text, drawn_summary, given_text, holds_means, unit_counts
from .engine.layers.peaks import no_peaks
from .engine.stats import SUMMARIES, summary_label
from .engine.stats.fit_comparison import (
    INTERVALS_METHOD,
    METHOD_LABELS,
    UNIT_METHOD,
    not_compared,
    pooling_notice,
    ratio_text,
)
from .engine.stats.methods import METHODS
from .engine.stats.methods.base import level_name
from .engine.text import Text
from .figure_spec import as_figure, layer_ids, styled_label
from .output_workbook import workbook_bytes
from .preflight import MESSAGES
from .refusals import PreparationError
from .reproduction_bundle import build_bundle
from .research_contract import ResearchModel
from .research_figure_board import read_board
from .research_figure_sources import source
from .research_figure_store import artifact_row, read_panel_plan, tiff_is_redrawn
from .research_output_store import insert_output, output_draft, stage_output
from .research_preparation import UNSPECIFIED_UNIT
from .research_reuse import now
from .research_store import ResearchStore
from .research_tiff import tiff_resolution
from .table_charts import TableChart, group_sizes, number, table_chart

#: `manifest_json` names the kind of an output; those saved before bundles existed have none.
RESEARCH_OUTPUT, REPRODUCTION = "research", "reproduction"


class OutputNotes(ResearchModel):
    legend_en: str = Field(max_length=20000)
    legend_zh: str = Field(max_length=20000)
    methods_en: str = Field(max_length=20000)
    methods_zh: str = Field(max_length=20000)


def encoded(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def csv_bytes(rows: list[dict[str, Any]], headers: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=headers)
    writer.writeheader()
    for row in rows:
        clean = {}
        for key in headers:
            value = row.get(key)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@", "\t", "\r")
            ):
                value = "'" + value
            clean[key] = value
        writer.writerow(clean)
    return stream.getvalue().encode("utf-8-sig")


def data_files(
    contents: dict[str, Any], sheets: list[tuple[str, list[Any]]], created_at: str
) -> dict[str, bytes]:
    """The files of a package that are as long as its data, written where drawings are made:
    rows with their headers as CSV, other values as JSON, and the workbook."""
    files = {
        name: csv_bytes(*value) if isinstance(value, tuple) else encoded(value)
        for name, value in contents.items()
    }
    return {**files, SOURCE_WORKBOOK: workbook_bytes(sheets, created_at)}


def chart_method(science: dict[str, Any]) -> dict[str, Any]:
    """How a research chart was computed; density grids stay in the analysis file."""
    return {
        "chart": science["spec"],
        "algorithmVersion": science["algorithmVersion"],
        "densityMethods": [
            {
                k: v
                for k, v in d.items()
                if k not in {"grid", "density", "halfWidths", "observationIds"}
            }
            for d in science["densities"]
        ],
    }


def named_unit(unit: str | None) -> str | None:
    """A unit as an output shows it: nothing when nobody named one."""
    return None if unit == UNSPECIFIED_UNIT else unit


def method_detail(chart: dict[str, Any], locale: str) -> str:
    return (
        f"summary={summary_label(chart['summary'], locale)}; summaryUnit={chart['summaryUnit']}; "
        f"pairTimes={chart['pairTimes']}; bandwidth={chart['bandwidth']}; "
        f"densityScale={chart['densityScale']}"
    )


UNIT_NAMES = {
    "observation": Text("observations", "观测值"),
    "sample": Text("samples", "样本"),
    "experimental_unit": Text("experimental units", "独立实验单位"),
}
ALTERNATIVES = {
    "two-sided": Text("two-sided", "双侧"),
    "less": Text("one-sided, less", "单侧，较小"),
    "greater": Text("one-sided, greater", "单侧，较大"),
}
FOLLOW_UPS = {
    "dunnett": Text("Dunnett", "Dunnett"),
    "tukey": Text("Tukey–Kramer", "Tukey–Kramer"),
    "games_howell": Text("Games–Howell", "Games–Howell"),
    "dunn": Text("Dunn", "Dunn"),
    "within_group": Text("comparisons within each group", "各组内比较"),
    "per_time": Text("comparisons at each time", "各时间点比较"),
    "levels_first": Text("each level with the first", "各水平与第一个水平比较"),
    "levels_all": Text("every pair of levels", "各水平两两比较"),
}
ADJUSTMENTS = {"holm": "Holm", "sidak": "Šidák", "bh": "Benjamini–Hochberg", "none": None}


def analysis_method(analysis: dict[str, Any], locale: str) -> str:
    key, params, result = analysis["method"], analysis["parameters"], analysis["result"]
    if key == INTERVALS_METHOD:
        fitted = (
            "We fitted one 4PL curve to each group."
            if locale == "en"
            else "对每组拟合一条 4PL 曲线。"
        )
        text = (" " if locale == "en" else "").join([fitted, *not_compared(analysis, locale)])
        return text.removesuffix(".").removesuffix("。")
    method = METHODS.get(key)
    title = method.label if method else METHOD_LABELS.get(key, Text(key, key))
    details = []
    sided = {"one_sample", "two_groups", "paired_readings", "association"}
    if method and method.family in sided:
        details.append(getattr(ALTERNATIVES[params["alternative"]], locale))
        if method.family == "one_sample":
            mean = number(params["mu"])
            details.append(f"null mean = {mean}" if locale == "en" else f"原假设均值 = {mean}")
    if method and method.family == "two_factor":
        details.append("Type III sums of squares" if locale == "en" else "III 型平方和")
    if any(effect.get("epsilon") is not None for effect in result.get("effects") or []):
        details.append(
            "Greenhouse–Geisser correction" if locale == "en" else "Greenhouse–Geisser 校正"
        )
    if key == "mixed_model":
        details.append(
            "Kenward–Roger degrees of freedom" if locale == "en" else "Kenward–Roger 自由度"
        )
        if missing := result["missing"]["readings"]:
            possible = result["units"] * len(result["levels"])
            details.append(
                f"{missing} of {possible} readings missing"
                if locale == "en"
                else f"{possible} 个读数中缺失 {missing} 个"
            )
        if result["missing"]["dropOut"]:
            left = result["missing"]["leftEarly"]
            details.append(
                f"{left} units without readings after some level"
                if locale == "en"
                else f"{left} 个单位从某个水平起不再有读数"
            )
    if "yates" in params:
        enabled = params["yates"]
        if locale == "en":
            details.append(f"Yates correction {'selected' if enabled else 'disabled'}")
        else:
            details.append(f"Yates 校正{'已选用' if enabled else '已关闭'}")
    if comparisons := result.get("comparisons"):
        follow_up = comparisons["method"]
        details.append(getattr(FOLLOW_UPS.get(follow_up, Text(follow_up, follow_up)), locale))
        if follow_up in {"levels_first", "levels_all"}:
            if follow_up == "levels_first":
                first = level_name(comparisons["rows"][0]["groups"][1])
                details[-1] = (
                    f"each level with {first}" if locale == "en" else f"各水平与 {first} 比较"
                )
            if len({group["group"] for group in analysis["groups"]}) > 1:
                details[-1] += " within each group" if locale == "en" else "（在各组内）"
        if key == "mixed_model":
            details[-1] += " on the fitted model" if locale == "en" else "（基于拟合的模型）"
        if follow_up == "dunnett":
            details.append(getattr(ALTERNATIVES[params["alternative"]], locale))
            control = comparisons["rows"][0]["groups"][1]
            if control is not None:
                details.append(f"control {control}" if locale == "en" else f"对照组 {control}")
        if adjustment := comparisons.get("adjustment"):
            name = ADJUSTMENTS.get(adjustment, adjustment)
            if name:
                details.append(f"{name} adjustment" if locale == "en" else f"{name} 校正")
            else:
                details.append("unadjusted comparisons" if locale == "en" else "比较未经校正")
    unit = getattr(UNIT_NAMES[analysis["analysisUnit"]], locale)
    if locale == "zh":
        details.append(f"按{unit}分析")
        sentence = f"采用{title.zh}（{'，'.join(details)}）"
        notice = pooling_notice(analysis, locale) if key in METHOD_LABELS else ""
        return f"{sentence}。{notice.removesuffix('。')}" if notice else sentence
    options = f" ({', '.join(details)})" if details else ""
    sentence = f"We used {title.en}{options} to analyse {unit}"
    notice = pooling_notice(analysis, locale) if key in METHOD_LABELS else ""
    return f"{sentence}. {notice.removesuffix('.')}" if notice else sentence


EFFECT_NAMES = {
    "group": Text("Group", "组别"),
    "factorB": Text("Factor B", "因素 B"),
    "repeated": Text("Repeated factor", "重复测量因素"),
    "interaction": Text("Interaction", "交互作用"),
}


def statistic_text(result: dict[str, Any]) -> str:
    parts = []
    if (estimate := result.get("estimate")) and estimate["name"] in {"r", "rho"}:
        parts.append(f"{estimate['name']} = {number(estimate['value'])}")
    if statistic := result.get("statistic"):
        df = result.get("df")
        degrees = df if isinstance(df, list) else ([] if df is None else [df])
        suffix = f"({', '.join(map(number, degrees))})" if degrees else ""
        parts.append(f"{statistic['name']}{suffix} = {number(statistic['value'])}")
    if result.get("p") is not None:
        parts.append(f"p = {number(result['p'])}")
    return ", ".join(parts)


def statistical_annotation(analysis: dict[str, Any], chart_id: str) -> dict[str, Any]:
    result = analysis["result"]
    effects = [
        {
            "term": row["term"],
            "statistic": row["statistic"],
            "df": row["df"],
            "p": row["p"],
            "text": statistic_text(row),
        }
        for row in result.get("effects") or []
    ]
    annotation: dict[str, Any] = {
        "generated": True,
        "chartId": chart_id,
        "method": analysis["method"],
        "groups": analysis["groups"],
        "effects": effects,
    }
    for locale in ("en", "zh"):
        punctuation = "." if locale == "en" else "。"
        rows = [
            f"{analysis_method(analysis, locale)}{punctuation}",
            group_sizes(analysis["groups"], locale),
        ]
        if summary := statistic_text(result):
            rows.append(summary)
        if analysis["method"] == UNIT_METHOD:
            rows.append(ratio_text(analysis, locale))
        for effect in effects:
            term = effect["term"]
            title = getattr(EFFECT_NAMES.get(term, Text(term, term)), locale)
            rows.append(f"{title}  {effect['text']}")
        annotation["textEn" if locale == "en" else "textZh"] = "\n".join(rows)
    return annotation


def chart_caption(chart: dict[str, Any], locale: str) -> str:
    science = chart.get("scientific")
    layer = LAYERS.get(chart["kind"]) if science else None
    kind: str = getattr(layer.title, locale) if layer else chart["kind"]
    description = kind
    if chart["title"] and chart["title"] != kind:
        description = f"{chart['title']} ({kind})"
    if science:
        spec = science["spec"]
        plotted = science["groups"]
        cells = [
            (group["label"], cell["label"] if "cells" in group else None, cell)
            for group in plotted
            for cell in group.get("cells", [group])
        ]
        means = holds_means(science)
        # Per-time summaries have no single summaryN for the whole group.
        if means:
            unit, groups = "observation", []
        elif (
            layer
            and not layer.readings
            and layer.x_axis == "numeric"
            and spec["summaryUnit"] == "experimental_unit"
            and all(group["independentUnits"] is not None for group in plotted)
        ):
            unit = "experimental_unit"
            groups = [
                {"group": group["label"], "n": group["independentUnits"]} for group in plotted
            ]
        elif all(cell.get("summaryN") is not None for _, _, cell in cells):
            unit = spec["summaryUnit"]
            groups = [
                {"group": group, "level": level, "n": cell["summaryN"]}
                for group, level, cell in cells
            ]
        else:
            unit = "observation"
            groups = [{"group": group["label"], "n": group["observations"]} for group in plotted]
        if means:
            given_n = [count for group in unit_counts(science).values() for count in group]
            if of_each := count_text(given_n, locale):
                description += (
                    f". {of_each} for each mean" if locale == "en" else f"。每个均值 {of_each}"
                )
        else:
            point_counts = group_sizes(groups, locale)
            unit_name = getattr(UNIT_NAMES[unit], locale)
            description += (
                f". {point_counts}, counted as {unit_name}"
                if locale == "en"
                else (f"。{point_counts}，按{unit_name}计")
            )
        if layer and (method := layer.method(science, locale == "zh")):
            description += f". {method}" if locale == "en" else f"。{method}"
        for notice in xy.notices(science, locale == "zh"):
            description += f". {notice[:-1]}" if locale == "en" else f"。{notice[:-1]}"
        given = given_text(science)
        if summary := SUMMARIES.get(drawn_summary(science)):
            description += f". {summary.label.en}" if locale == "en" else f"。{summary.label.zh}"
            if given:
                description += f" ({given.en})" if locale == "en" else f"（{given.zh}）"
        elif given:
            description += (
                f". {given.en[:1].upper()}{given.en[1:]}" if locale == "en" else f"。{given.zh}"
            )
        if named_unit(chart["unit"]):
            description += (
                f". Values shown in {chart['unit']}"
                if locale == "en"
                else f"。单位为 {chart['unit']}"
            )
    elif table := table_chart(chart):
        description = table.caption(chart, description, locale)
    else:
        if chart["kind"] in {"line", "scatter"}:
            groups = [
                {"group": series["label"], "n": len(series["points"])}
                for series in chart["analysis"]["series"]
            ]
            basis = Text("saved points", "已保存绘图点")
        else:
            groups = [{"group": mark["label"], "n": len(mark["rowIds"])} for mark in chart["marks"]]
            basis = Text("source rows", "源数据行")
        counts = group_sizes(groups, locale)
        description += f". {counts} ({basis.en})" if locale == "en" else f"。{counts}（{basis.zh}）"
        mode = chart["legacySpec"].get("uncertainty", {}).get("mode", "none")
        if mode != "none":
            description += f". Uncertainty: {mode}" if locale == "en" else f"。误差线类型为 {mode}"
    return description + ("." if locale == "en" else "。")


def table_annotation(table: TableChart, panel: dict[str, Any], chart_id: str) -> dict[str, Any]:
    """The test of a count or survival chart as `statistical_annotation` gives those of others."""
    groups = table.sizes(panel)
    annotation = {
        "generated": True,
        "chartId": chart_id,
        "method": table.analyses(panel)[-1]["method"],
        "groups": groups,
        "effects": [],
    }
    for locale, key in (("en", "textEn"), ("zh", "textZh")):
        annotation[key] = f"{table.method(panel, locale)}\n{group_sizes(groups, locale)}"
    return annotation


SOURCE_WORKBOOK = "Source Data.xlsx"
ANALYSIS_SHEET = "Stored analyses"
OUTPUT_DRAFT_VERSION = "source-data"
PLOT_COLUMNS = (
    "x",
    "y",
    "x0",
    "y0",
    "x1",
    "y1",
    "lower",
    "upper",
    "error",
    "position",
    "grid",
    "halfWidths",
    "halfWidth",
    "low",
    "q1",
    "median",
    "q3",
    "high",
    "outliers",
    "n",
    "value",
    "sourceRefs",
)


#: Calls a function with its arguments in another process.
type Apart = Callable[..., Any]


def sheet_name(label: str, used: set[str]) -> str:
    base = re.sub(r"[\\/*?:\[\]\x00-\x1f]", "_", label).strip().strip("'") or "Panel"
    name, index = base[:31].rstrip("'"), 1
    while name.casefold() in used:
        index += 1
        suffix = f" ({index})"
        name = base[: 31 - len(suffix)] + suffix
    used.add(name.casefold())
    return name


def plot_rows(
    marks: list[dict[str, Any]], axes: dict[str, Any] | None = None
) -> Iterator[tuple[Any, ...]]:
    """The numbers that are drawn; X as its axis tells it, a date or a dose of 0, and the cells
    of a heat map by the names of their row and column."""
    axes = axes or {"x": {}, "y": {}}
    dates, zero = (axes["x"].get(key) for key in ("dates", "zero"))
    names = {
        name: {tick["value"]: tick["label"] for tick in axes[name]["ticks"]}
        for name in ("x", "y")
        if axes[name].get("scale") == "category"
    }

    def place(x: float) -> float | str:
        return date_text(x) if dates else 0 if zero and x == zero["at"] else x

    def told(key: str, value: Any) -> Any:
        if not (dates or zero) or not key.startswith("x") or value is None:
            return value
        return [place(each) for each in value] if isinstance(value, list) else place(value)

    for mark in marks:
        columns = {key: told(key, mark.get(key)) for key in PLOT_COLUMNS}
        if mark["kind"] == "mesh":
            for y, row in zip(mark["y"], mark["values"], strict=True):
                for x, value in zip(mark["x"], row, strict=True):
                    cell = {
                        "x": names.get("x", {}).get(x, x),
                        "y": names.get("y", {}).get(y, y),
                        "value": value,
                    }
                    yield (
                        mark.get("layer"),
                        mark["id"],
                        mark["kind"],
                        mark.get("group"),
                        *(cell.get(key) for key in PLOT_COLUMNS),
                    )
            continue
        lengths = [len(value) for value in columns.values() if isinstance(value, list)]
        size = max([1, *lengths])
        for i in range(size):
            yield (
                mark.get("layer"),
                mark["id"],
                mark["kind"],
                mark.get("group"),
                *(
                    (value[i] if i < len(value) else None) if isinstance(value, list) else value
                    for value in columns.values()
                ),
            )


def fitted_rows(science: dict[str, Any]) -> list[list[Any]]:
    """The numbers of the fits and peaks of a chart as they are stored, not as a figure words
    them; none where nothing is fitted."""
    rows: list[list[Any]] = []
    if fits := science.get("fits"):
        rows += [["Fit parameters", fits["model"]]]
        rows += [["group", "parameter", "estimate", "se", "lower", "upper", "confidence", "note"]]
        for curve in fits["curves"]:
            for parameter in curve["parameters"]:
                doubtful = parameter["name"] in curve.get("undetermined", ())
                rows.append(
                    [curve["group"]]
                    + [parameter[key] for key in ("name", "estimate", "se", "lower", "upper")]
                    + [fits["confidence"], "not determined by the data" if doubtful else None]
                )
            if curve.get("r2") is not None:
                rows.append([curve["group"], "R²", curve["r2"]])
    curves = science.get("offsetCurves", {}).get("curves", [])
    found = [([curve["group"]], curve["peakFit"]) for curve in curves if "peakFit" in curve]
    if alone := science.get("peakFit"):
        found = [([], {"fit": alone})]
    for of, peaks in found:
        if of and (why := no_peaks(peaks)):
            rows.append(["Peaks", "none", why.en, *of])
            continue
        fitted = peaks["fit"]
        rows += [["Peaks", fitted["shape"], fitted["baseline"], *of]]
        rows += [["peak", "parameter", "estimate", "se"]]
        for index, peak in enumerate(fitted["components"], 1):
            rows += [
                [index, name, value["estimate"], value["se"]]
                for name, value in peak.items()
                if isinstance(value, dict)
            ]
            rows.append([index, "share of the area", peak["share"]])
    return rows


def materialize(
    store: ResearchStore, project_id: str, board_id: str, tiff: bytes, apart: Apart
) -> tuple[dict[str, Any], OutputNotes, dict[str, bytes]]:
    """The files of a package; `apart` calls a function outside this process. Many values take
    seconds to be written as text and as a workbook, and all other work would be slow meanwhile."""
    board = read_board(store, project_id, board_id)
    artifacts = artifact_row(store, project_id, board_id)
    files = {"figure." + kind: bytes(artifacts[kind]) for kind in ("svg", "png", "pdf")}
    files["figure.tiff"] = tiff
    contents: dict[str, Any] = {}
    panels: list[dict[str, Any]] = []
    legends_en, legends_zh, methods_en, methods_zh = [], [], [], []
    sheets: list[tuple[str, list[Iterable[Any]]]] = []
    used_sheet_names = {ANALYSIS_SHEET.casefold()}
    analysis_rows: list[list[Any]] = []
    if tiff_is_redrawn(store, board_id):
        _, zh, en = MESSAGES["tiff-redrawn"]
        methods_en.append(en)
        methods_zh.append(zh)
    rendering = json.loads(artifacts["scene_json"]).get("exportRendering")
    if rendering and rendering["rasterPanels"]:
        labels = ", ".join(rendering["rasterPanels"])
        dpi = number(rendering["imageDpi"])
        methods_en.append(
            f"Panels {labels}: full dense data layer embedded at {dpi} dpi in SVG/PDF; "
            "axes/text and density contours remain vector. "
            "Individual embedded points are not editable. Full source CSV retained."
        )
        methods_zh.append(
            f"面板 {labels}：SVG/PDF 中完整密集数据层以 {dpi} dpi 嵌入；"
            "坐标轴、文字和密度轮廓保留矢量。嵌入点无法逐个编辑，保留完整源数据 CSV。"
        )
    # Legends and methods name a panel as the figure draws it; files and CSV use its label.
    figure = as_figure(saved_work.figure(json.dumps(board["spec"])))
    names = [styled_label(figure, i) for i in range(len(figure.panels))]
    names_en = [name or f"Panel {i + 1}" for i, name in enumerate(names)]
    names_zh = [name or f"面板 {i + 1}" for i, name in enumerate(names)]
    drawn = layer_ids(figure)
    for i, placed in enumerate(board["panels"]):
        chart_id, label = placed["chartId"], placed["label"]
        panel = source(store, project_id, chart_id)
        table = table_chart(panel)
        panel["title"] = board["panels"][i]["title"]
        science = panel.get("scientific")
        observations = panel["rows"] + (science["excluded"] if science else [])
        if science:
            csv_rows = [
                {
                    "panel": label,
                    **row,
                    "unit": named_unit(row["unit"]),
                    "reportedUnit": named_unit(row["reportedUnit"]),
                    "derivedValue": row["value"],
                    "sourceReferences": row["lineage"],
                }
                for row in observations
            ]
            headers = [
                "panel",
                "id",
                "sampleId",
                "sampleLabel",
                "experimentalUnit",
                "group",
                *(["factorB"] if "factorLevels" in science or "heat" in science else []),
                "time",
                "batch",
                "technicalRepeat",
                "pairKey",
                "reportedText",
                "reportedUnit",
                "derivedValue",
                *(["error", "errorKind", "n"] if holds_means(science) else []),
                "unit",
                "state",
                "limit",
                "exclusionReason",
                "sourceReferences",
            ]
            prepared = json.loads(store.read_prepared(project_id, panel["revisionId"]))
            # Hashing the original files against these digests proves where rows came from.
            dataset = store.dataset(project_id, panel["revisionId"])
            plan, history = prepared["plan"], prepared["history"]
            computed = chart_method(science)
            method = {
                "chart": computed["chart"],
                "algorithmVersion": computed["algorithmVersion"],
                "preparation": plan,
                "processingHistory": history,
                "densityMethods": computed["densityMethods"],
            }
            analysis = science
            reported_role = (
                "Means calculated before, as the data give them; "
                "exclusions and source references retained. Original "
                "upload bytes are not included."
                if holds_means(science)
                else "Reported measurement text/unit plus derived value; "
                "exclusions and source references retained. Original "
                "upload bytes are not included."
            )
            count = len(science["points"])
            excluded: int | None = len(science["excluded"])
            units = {r.get("experimentalUnit") for r in panel["rows"]}
            independent = None if None in units else len(units)
        elif table:
            data = table.data(panel)
            headers = ["panel", "rowId", *data.columns]
            csv_rows = [
                {"panel": label, "rowId": row["id"], **row["values"]} for row in observations
            ]
            method = {"chart": panel[table.key]["request"], "sourcePolicy": data.policy}
            analysis = {**data.analysis, "resultSha256": panel["resultSha256"]}
            reported_role = data.role
            count, excluded, independent = data.count, data.excluded, None
            dataset = None
        else:
            csv_rows = [
                {
                    "panel": label,
                    "rowId": row["id"],
                    "sampleId": row.get("sampleId"),
                    "sampleLabel": row.get("sampleLabel"),
                    "capturedValues": row["values"],
                    "sourceReferences": row["lineage"],
                }
                for row in observations
            ]
            headers = [
                "panel",
                "rowId",
                "sampleId",
                "sampleLabel",
                "capturedValues",
                "sourceReferences",
            ]
            method = {
                "chart": panel["legacySpec"],
                "sampleField": panel.get("sampleField"),
                "sourcePolicy": (
                    "Frozen legacy chart input; original upload bytes and"
                    " prior cleaning records are not reconstructed."
                ),
            }
            analysis = {
                "analysis": panel["analysis"],
                "seriesColors": panel.get("seriesColors"),
                "resultSha256": panel["resultSha256"],
            }
            reported_role = (
                "Captured legacy input values, after the original "
                "workspace's exclusions; not a claim of original upload "
                "contents."
            )
            count, excluded, independent = len(observations), None, None
            dataset = None
        # Charts drawn with the panel's own one (S4e): same rows, their own result and method.
        added = []
        layers = [(chart_id, panel)]
        for identifier in drawn[i]:
            if identifier == chart_id:
                continue
            layer = source(store, project_id, identifier)
            layers.append((identifier, layer))
            added.append(
                {
                    "chartId": identifier,
                    "kind": layer["kind"],
                    "resultSha256": layer["resultSha256"],
                    "method": chart_method(layer["scientific"]),
                }
            )
        contents[f"panels/{label}-source.csv"] = csv_rows, headers
        contents[f"panels/{label}-analysis.json"] = analysis
        annotations = []
        test_methods_en, test_methods_zh = [], []
        tab_name = sheet_name(label, used_sheet_names)
        table_results = table.analyses(panel) if table else []
        if table:
            test_methods_en.append(table.method(panel, "en"))
            test_methods_zh.append(table.method(panel, "zh"))
            filename = f"panels/{label}-analysis.json"
            annotations.append(
                table_annotation(table, panel, chart_id)
                | {"source": filename, "resultSha256": panel["resultSha256"]}
            )
        for result in table_results:
            analysis_rows.append(
                [
                    label,
                    tab_name,
                    chart_id,
                    panel["revisionId"],
                    panel["resultSha256"],
                    result["method"],
                    result["methodVersion"],
                    filename,
                ]
            )
        for index, (identifier, layer) in enumerate(layers):
            if not (layer_science := layer.get("scientific")):
                continue
            filename = f"panels/{label}-analysis.json"
            if index:
                filename = f"panels/{label}-layer-{index + 1}-analysis.json"
                contents[filename] = layer_science
            if stored := layer_science.get("analysis"):
                annotation = statistical_annotation(stored, identifier)
                annotation["source"] = filename
                annotation["resultSha256"] = layer["resultSha256"]
                annotations.append(annotation)
                test_methods_en.append(analysis_method(stored, "en") + ".")
                test_methods_zh.append(analysis_method(stored, "zh") + "。")
                analysis_rows.append(
                    [
                        label,
                        tab_name,
                        identifier,
                        layer["revisionId"],
                        layer["resultSha256"],
                        stored["method"],
                        stored["methodVersion"],
                        filename,
                    ]
                )
            told = LAYERS[layer_science["spec"]["kind"]].method
            if words := told(layer_science, False):
                test_methods_en.append(f"{words}.")
                test_methods_zh.append(f"{told(layer_science, True)}。")
            test_methods_en += xy.notices(layer_science, False)
            test_methods_zh += xy.notices(layer_science, True)
        sheet: list[Iterable[Any]] = []
        sheets.append((tab_name, sheet))
        means = science is not None and holds_means(science)
        sheet.append(["Source means" if means else "Source observations"])
        sheet.append(headers)
        for row in csv_rows:
            sheet.append([row.get(key) for key in headers])
        sheet.append([])
        sheet.append(["Plot values"])
        sheet.append(["layer", "markId", "kind", "group", *PLOT_COLUMNS])
        try:
            plan = json.loads(read_panel_plan(store, project_id, board_id, label))
            marks = plan["panels"][0]["marks"]
        except PreparationError as error:
            if error.code != "figure-plan-missing":
                raise
            plan = None
            marks = [
                {
                    "id": "stored-points",
                    "kind": "points",
                    "layer": index or None,
                    "x": [p["x"] for p in rows],
                    "y": [p["y"] for p in rows],
                    "sourceRefs": [
                        p["observation"]["id"] if "observation" in p else p["rowIds"] for p in rows
                    ],
                }
                for index, (_, layer) in enumerate(layers)
                for rows in [
                    layer["scientific"]["points"] if "scientific" in layer else layer["marks"]
                ]
            ]
        sheet.extend(plot_rows(marks, plan and plan["panels"][0]["axes"]))
        if at_risk := plan and plan["panels"][0].get("riskTable"):
            ticks = plan["panels"][0]["axes"]["x"]["ticks"]
            sheet.append([])
            sheet.append(["Number at risk"])
            sheet.append(["group", *(tick["value"] for tick in ticks)])
            for row in at_risk["rows"]:
                sheet.append([row["group"], *row["counts"]])
        for _, layer in layers:
            if fitted := fitted_rows(layer.get("scientific") or {}):
                sheet.append([])
                sheet.extend(fitted)
        panels.append(
            {
                "label": label,
                "chartId": chart_id,
                "revisionId": panel["revisionId"],
                "resultSha256": panel["resultSha256"],
                "kind": panel["kind"],
                "observations": count,
                "excluded": excluded,
                "independentUnits": independent,
                "unit": named_unit(panel["unit"]),
                "dataRole": reported_role,
                "method": method,
                "dataset": dataset,
                "csvColumns": headers,
                "sourceCsvRows": len(csv_rows),
                "sourceDataSheet": tab_name,
                "statisticalAnnotations": annotations,
                **({"layers": added} if added else {}),
            }
        )
        captions_en = " ".join(chart_caption(layer, "en") for _, layer in layers)
        captions_zh = "".join(chart_caption(layer, "zh") for _, layer in layers)
        legends_en.append(f"{names_en[i]}: {captions_en}")
        legends_zh.append(f"{names_zh[i]}：{captions_zh}")
        if excluded is not None:
            omitted = number(excluded)
            processing_en = (
                f"Excluded {'means' if means else 'observations'}: {omitted}. "
                "Preparation details are in manifest.json."
            )
            processing_zh = (
                f"排除{'均值' if means else '观测'} {omitted} 条。数据准备细节见 manifest.json。"
            )
        else:
            processing_en = "Used the captured chart inputs and mappings."
            processing_zh = "使用保存的图表输入与映射。"
        for layer_method in added:
            kind = layer_method["kind"]
            spec = layer_method["method"]["chart"]
            test_methods_en.append(f"{names_en[i]}, layer {kind}: {method_detail(spec, 'en')}.")
            test_methods_zh.append(f"{names_zh[i]}，图层 {kind}：{method_detail(spec, 'zh')}。")
        kinds = dict.fromkeys(layer["kind"] for _, layer in layers)
        for entry in (LAYERS[kind] for kind in kinds if kind in LAYERS):
            if entry.output_note:
                test_methods_en.append(entry.output_note.en)
                test_methods_zh.append(entry.output_note.zh)
        methods_en.append(" ".join([f"{names_en[i]}:", *test_methods_en, processing_en]))
        methods_zh.append("".join([f"{names_zh[i]}：", *test_methods_zh, processing_zh]))
    head = ["panel", "sheet", "chartId", "revisionId", "resultSha256", "method"]
    head += ["methodVersion", "source"]
    sheets.append((ANALYSIS_SHEET, [head, *analysis_rows]))
    files |= apart(data_files, contents, sheets, board["createdAt"])
    notes = OutputNotes(
        legend_en="\n\n".join(legends_en),
        legend_zh="\n\n".join(legends_zh),
        methods_en="\n\n".join(methods_en),
        methods_zh="\n\n".join(methods_zh),
    )
    files["README.txt"] = (
        "LabViz research output / 研究输出\nThis ZIP is not a round-trip project backup. "
        "Original upload files are not included.\nScientific CSV: reported text/unit and "
        "derived values, including exclusions. Legacy CSV: captured chart input values "
        "only.\nIdentifiers, groups, source references, exclusion reasons and user notes "
        "may be included. Row 1 of a source table is its header row. CSV formula-like text "
        "is prefixed with an apostrophe; JSON "
        "retains recorded values.\nSource Data.xlsx includes source rows, saved plot values, "
        "the parameters of fits and peaks and an index of the tests. "
        "Workbook numeric cells use Excel precision.\n"
        "Generated statistical annotations in manifest.json refer to the stored analysis. "
        "Selection overlays are not exported.\n"
        "本包不是可恢复项目的备份。包含标识符、来源、排除理由及用户说明；"
        "不含原始上传文件。\n"
    ).encode()
    manifest = {
        "schemaVersion": 1,
        "kind": RESEARCH_OUTPUT,
        "role": "research-output-not-project-backup",
        "projectId": project_id,
        "boardId": board_id,
        "figureSpec": board["spec"],
        "exportRendering": rendering,
        "figureCreatedAt": board["createdAt"],
        "panels": panels,
        "originalUploadsIncluded": False,
        "identifiersIncluded": [
            "project/chart/revision IDs",
            "observation/sample IDs and labels",
            "group/time/batch",
            "source references",
            "exclusion reasons",
            "editable user notes",
        ],
        "csvFormulaTextEscaped": True,
    }
    return manifest, notes, files


def save_bundle(store: ResearchStore, project_id: str, board_id: str) -> dict[str, Any]:
    """Save a figure's reproduction bundle beside the project's other outputs."""
    bundle, payload = build_bundle(store, project_id, board_id)
    identifier, timestamp = uuid4().hex, now()
    insert_output(
        store,
        project_id,
        board_id,
        identifier,
        payload,
        timestamp,
        manifest=json.dumps({"kind": REPRODUCTION, "boardId": board_id}),
    )
    return {
        "id": identifier,
        "kind": REPRODUCTION,
        "boardId": board_id,
        "sha256": sha(payload),
        "createdAt": timestamp,
        "notReproducible": [chart.title for chart in bundle.charts if chart.kind == "classic"],
    }


def preview_output(
    store: ResearchStore, project_id: str, board_id: str, dpi: int, tiff: bytes, apart: Apart
) -> dict[str, Any]:
    """What a package will hold; `tiff` is the figure at `dpi`."""
    manifest, notes, files = materialize(store, project_id, board_id, tiff, apart)
    # Bind the resolution and file set the user saw in the opaque draft token.
    token = f"{uuid4().hex}.{dpi}.{OUTPUT_DRAFT_VERSION}"
    stage_output(store, project_id, token, board_id, now())
    return {
        "token": token,
        "manifest": manifest,
        "notes": notes.model_dump(),
        "files": [
            {"name": name, "bytes": len(value), "sha256": sha(value)}
            for name, value in files.items()
        ]
        + [
            {"name": name, "bytes": None, "sha256": None}
            for name in ["manifest.json", "notes.en.txt", "notes.zh.txt"]
        ],
    }


def previewed_output(store: ResearchStore, project_id: str, token: str) -> tuple[str, int]:
    """The figure and the resolution of the TIFF that a preview showed."""
    draft = output_draft(store, project_id, token)
    parts = token.split(".")
    if (
        draft is None
        or len(parts) != 3
        or parts[2] != OUTPUT_DRAFT_VERSION
        or datetime.fromisoformat(draft["created_at"]) < datetime.now(UTC) - timedelta(minutes=30)
    ):
        raise PreparationError("preview-expired", "Preview the included output data again.")
    return draft["board_id"], tiff_resolution(parts[1])


def freeze_output(
    store: ResearchStore, project_id: str, token: str, notes: OutputNotes, tiff: bytes, apart: Apart
) -> dict[str, Any]:
    board_id, _ = previewed_output(store, project_id, token)
    manifest, defaults, files = materialize(store, project_id, board_id, tiff, apart)
    identifier, timestamp = uuid4().hex, now()
    files["notes.en.txt"] = (notes.legend_en + "\n\n" + notes.methods_en).encode("utf-8")
    files["notes.zh.txt"] = (notes.legend_zh + "\n\n" + notes.methods_zh).encode("utf-8")
    manifest.update(
        outputId=identifier,
        frozenAt=timestamp,
        userEditedNotes=notes != defaults,
        files=[
            {"name": name, "bytes": len(value), "sha256": sha(value)}
            for name, value in sorted(files.items())
        ],
    )
    files["manifest.json"] = encoded(manifest)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload)
    payload = stream.getvalue()
    insert_output(
        store,
        project_id,
        board_id,
        identifier,
        payload,
        timestamp,
        manifest=json.dumps(manifest, ensure_ascii=False),
        notes=notes.model_dump_json(),
        token=token,
    )
    return {
        "id": identifier,
        "kind": RESEARCH_OUTPUT,
        "boardId": board_id,
        "sha256": sha(payload),
        "createdAt": timestamp,
        "manifest": manifest,
        "notes": notes.model_dump(),
    }
