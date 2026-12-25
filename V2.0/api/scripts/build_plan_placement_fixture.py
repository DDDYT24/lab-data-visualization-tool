"""Generate or check the placement fixture both renderers' tests read.

It holds axis positions for sample values on every scale, one plan with log axes and
every kind of note, and where that plan's points and bracket land along the axes; and a
histogram on a log count axis with where its bins land; and raw points over a violin with the
order their marks are drawn in; and the same data upright and lying, with where both renderers
put every mark and note of the lying chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from labviz_api.engine.layers import LAYERS
from labviz_api.models import ChartSpec
from labviz_api.plan_axes import apply_axis_controls
from labviz_api.plan_names import apart, beside_names, category_names, title_lines
from labviz_api.plan_notes import apply_notes
from labviz_api.plan_ticks import axis_position
from labviz_api.processing import analyze_chart, classic_plan

DESTINATION = (
    Path(__file__).resolve().parents[2] / "contracts" / "fixtures" / "v24" / "plan-placement.json"
)
SAMPLES = {
    "linear": [-3.5, 0.0, 42.0],
    "log10": [1e-6, 0.5, 1.0, 37.0, 1e9],
    "symlog": [-1e6, -9.0, -0.25, 0.0, 0.25, 9.0, 1e6],
}
NOTES: list[dict[str, Any]] = [
    {"kind": "text", "x": 2.0, "y": 500.0, "text": "peak"},
    {"kind": "hline", "value": 100.0, "label": "limit"},
    {"kind": "vline", "value": 3.0, "label": "start"},
    {"kind": "rect", "x": [1.5, 2.5], "y": [10.0, 400.0], "label": "window"},
    {"kind": "bracket", "x": [2.0, 4.0], "y": 800.0, "label": "p < 0.01"},
]

# Labels under a category axis with the room of one group and the size of the text: the plots of
# an 8 inch page, of a wide window and of a phone, 390 px wide.
DOSES = [f"Dose {i}\nn = 8" for i in range(10)]
LONG = ["Vehicle control\nn = 3\n(27 readings)", "Compound A + *in vivo* inhibitor\nn = 8"]
NAMES: list[tuple[list[str], float, float]] = [
    *((DOSES, pitch, size) for pitch, size in ((48.4, 10.0), (62.0, 12.0), (30.0, 12.0))),
    ([f"D{i}" for i in range(50)], 6.0, 12.0),
    ([f"处理组{i}\nn = 8" for i in range(6)], 50.0, 12.0),
    *((LONG, pitch, 12.0) for pitch in (160.0, 90.0, 40.0)),
    (["*Extraordinarily* long name of a CO_{2} treated group", "a $*b*$ c d e f g h"], 60.0, 12.0),
]

# Names left of a lying plot: the room for them, that of one group and the size of the text. An
# 8 inch page and a phone; with counts below and behind, broken, shortened, in Chinese.
BESIDE: list[tuple[list[str], float, float, float]] = [
    (LONG, 200.0, 90.0, 10.0),
    (LONG, 136.0, 40.0, 12.0),
    (DOSES, 200.0, 33.0, 10.0),
    (DOSES, 200.0, 16.0, 10.0),
    ([f"D{i}\nn = 3" for i in range(50)], 136.0, 6.0, 12.0),
    (["Compound with a very long name of its own\nn = 8", "B\nn = 8"], 136.0, 14.0, 12.0),
    (["对照组（溶剂处理，每日一次）\nn = 8", "低剂量化合物甲联合放射治疗四周"], 100.0, 60.0, 12.0),
    (["Pneumonoultramicroscopicsilicovolcanoconiosis", "$x*"], 100.0, 60.0, 12.0),
]
# Labels of a value axis along the bottom, the length of the axis and the size of the text.
VALUES: list[tuple[list[str], float, float]] = [
    (["0", "200", "400", "600"], 300.0, 10.0),
    (["100000", "200000", "300000", "400000", "500000"], 150.0, 12.0),
    (["10^{\u22122}", "10^{\u22121}", "10^{0}"], 60.0, 12.0),
    (["1000000000", "2000000000"], 20.0, 12.0),
]
# Names of the values below a lying plot, and the room for a line in sizes of its text.
TITLES: list[tuple[str, float]] = [
    ("Volume  (mm^{3})", 15.0),
    ("Phosphorylated EGFR (fold of vehicle, normalised)", 15.0),
    ("Volume of the tumour\n(10^{3} mm^{3}, *in vivo* and *ex vivo*)", 14.0),
    ("Pneumonoultramicroscopicsilicovolcanoconiosis score (V_{0} = 1)", 12.0),
    ("磷酸化表皮生长因子受体相对表达量（以总蛋白归一化，倍数）", 15.0),
    ("磷酸化EGFR相对*表达量*（以GAPDH归一化，每 mm体积^{3}）", 9.0),
    ("cost {a} *b with $ signs", 5.0),
]


def outline(mark: dict[str, Any]) -> list[tuple[float, float]]:
    """The points a renderer has to draw a mark through, in the x and y of the plan."""
    kind = mark["kind"]
    if kind in {"points", "polyline"}:
        return list(zip(mark["x"], mark["y"], strict=True))
    if kind == "errorbar":
        rows = zip(mark["x"], mark["y"], mark["error"], strict=True)
        return [(x, end) for x, y, error in rows for end in (y - error, y + error)]
    if kind == "summary":
        return [(mark["x0"], mark["y"]), (mark["x1"], mark["y"])]
    if kind == "rects":
        corners = zip(mark["x0"], mark["y0"], mark["x1"], mark["y1"], strict=True)
        return [point for x0, y0, x1, y1 in corners for point in ((x0, y0), (x1, y1))]
    if kind == "violin":
        sides = zip(mark["grid"][::32], mark["halfWidths"][::32], strict=True)
        return [(mark["position"] + s * w, y) for y, w in sides for s in (-1, 1)]
    assert kind == "box"
    left, right = (mark["position"] + s * mark["halfWidth"] for s in (-1, 1))
    ends = [(mark["position"], mark[end]) for end in ("low", "high")]
    return ends + [(x, mark[level]) for level in ("q1", "median", "q3") for x in (left, right)]


def lying(kind: str) -> dict[str, Any]:
    """One data set upright and lying, and where the lying chart has its marks and notes."""
    from labviz_api.render_plan import build_research_plan
    from labviz_api.research_charts import ScientificChartSpec, compute_chart
    from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

    rows = ["sample,group,level,value"]
    rows += [
        f"s{g}{b}{i},{group},{level},{(g + 1) * 20 + b * 7 + i * i}"
        for g, group in enumerate(("Control", "Low dose", "High dose"))
        for b, level in enumerate(("day 1", "day 2"))
        for i in range(4)
    ]
    mapping = {"value": "value", "group": "group", "factorB": "level"}
    mapping |= {"sample": "sample", "experimentalUnit": "sample"}
    prepared = prepare(
        parse_sources("fixture", [("lying.csv", "\n".join(rows).encode())]),
        PreparationPlan.model_validate({"mapping": mapping}),
    )
    spec = {"kind": kind, "summary": "mean_sd", "wording": "plain", "countLabels": "n"}
    plans = [
        build_research_plan(
            compute_chart(prepared, ScientificChartSpec.model_validate({**spec, **turned}))
        )
        for turned in ({}, {"orientation": "horizontal"})
    ]
    bars = any(mark["kind"] == "rects" for mark in plans[0]["panels"][0]["marks"])
    scale, domain = ("linear", [0.0, 100.0]) if bars else ("log10", [10.0, 100.0])
    notes: list[dict[str, Any]] = [
        {"kind": "hline", "value": 30.0, "label": "limit"},
        {"kind": "vline", "value": 0.5, "label": "start"},
        {"kind": "rect", "x": [0.6, 1.4], "y": [35.0, 60.0], "label": "window"},
        {"kind": "text", "x": 2.0, "y": 25.0, "text": "peak"},
        {"kind": "bracket", "x": [0.0, 1.0], "y": 80.0, "label": "p < 0.01"},
    ]
    controls: list[dict[str, Any] | None] = [{"y": {"scale": scale, "domain": domain}}]
    upright, turned = (apply_notes(apply_axis_controls(plan, controls), [notes]) for plan in plans)

    def along(value: float) -> float:
        # A place on paper: the last bit of a logarithm differs between math libraries.
        return round(axis_position(scale, value), 12)

    def place(x: float, y: float) -> list[float]:
        # Values run to the right, groups down.
        return [along(y), x]

    panel = turned["panels"][0]
    bracket = panel["notes"][4]
    left, right = bracket["x"]
    return {
        "upright": upright,
        "plan": turned,
        "marks": {mark["id"]: [place(*at) for at in outline(mark)] for mark in panel["marks"]},
        "notes": {
            "hline": along(30.0),
            "vline": 0.5,
            "rect": [place(0.6, 35.0), place(1.4, 60.0)],
            "rectLabel": place(*panel["notes"][2]["labelAt"]),
            "text": place(2.0, 25.0),
            "bracket": [
                place(x, y)
                for x, y in (
                    (left, bracket["foot"]),
                    (left, bracket["y"]),
                    (right, bracket["y"]),
                    (right, bracket["foot"]),
                )
            ],
            "bracketLabel": place(*bracket["labelAt"]),
        },
    }


def log_histogram() -> dict[str, Any]:
    """A histogram with empty bins on a log count axis, and where its bins land."""
    values = [1.0] * 4 + [1.5] * 30 + [2.0] + [4.0] * 2
    data = pd.DataFrame({"v": values})
    spec = ChartSpec.model_validate(
        {
            "schemaVersion": 1,
            "type": "histogram",
            "title": "Log counts",
            "xAxis": {"field": "v", "title": "V", "unit": ""},
            "yAxis": {"field": "v", "title": "Count", "unit": ""},
            "series": [{"field": "v", "label": "V", "color": "#2563EB"}],
            "panelCount": 1,
            "export": {
                "format": "png",
                "dpi": 300,
                "sizePreset": "single-column",
                "grayscalePreview": False,
            },
        }
    )
    plan = classic_plan(data, spec, analyze_chart(data, spec))
    assert plan
    plan = apply_axis_controls(plan, [{"y": {"scale": "log10"}}])
    bins = next(mark for mark in plan["panels"][0]["marks"] if mark["kind"] == "rects")
    return {
        "plan": plan,
        "placed": [
            [x0, axis_position("log10", y0), x1, axis_position("log10", y1)]
            for x0, y0, x1, y1 in zip(bins["x0"], bins["y0"], bins["x1"], bins["y1"], strict=True)
        ],
    }


def layered() -> dict[str, Any]:
    """Raw points over a violin of the same data, and the order Matplotlib draws the marks in."""
    from matplotlib.figure import Figure

    from labviz_api.render_plan import build_research_plan, merge_layers
    from labviz_api.render_plan_draw import draw_mark
    from labviz_api.research_charts import ScientificChartSpec, compute_chart
    from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

    rows = ["sample,group,value,unit"]
    rows += [f"s{i},{'Control' if i % 2 else 'Treated'},{i * 3},mV" for i in range(1, 9)]
    plan = PreparationPlan.model_validate(
        {
            "mapping": {
                "value": "value",
                "sample": "sample",
                "experimentalUnit": "sample",
                "group": "group",
                "unit": "unit",
            }
        }
    )
    prepared = prepare(parse_sources("fixture", [("layers.csv", "\n".join(rows).encode())]), plan)
    merged = merge_layers(
        [
            build_research_plan(
                compute_chart(prepared, ScientificChartSpec.model_validate({"kind": kind}))
            )
            for kind in ("violin", "grouped_strip")
        ]
    )
    marks = merged["panels"][0]["marks"]
    ax = Figure().subplots()
    depth = []
    for mark in marks:
        before = set(ax.get_children())
        draw_mark(ax, mark, False)
        depth.append(min(a.get_zorder() for a in ax.get_children() if a not in before))
    order = sorted(range(len(marks)), key=lambda index: (depth[index], index))
    return {"plan": merged, "drawOrder": [marks[index]["id"] for index in order]}


def build() -> dict[str, Any]:
    values = [1.0, 10.0, 100.0, 1000.0]
    data = pd.DataFrame({"x": [float(i + 1) for i in range(len(values))], "y": values})
    spec = ChartSpec.model_validate(
        {
            "schemaVersion": 1,
            "type": "scatter",
            "title": "Placement",
            "xAxis": {"field": "x", "title": "X", "unit": ""},
            "yAxis": {"field": "y", "title": "Y", "unit": ""},
            "series": [{"field": "y", "label": "Y", "color": "#2563EB"}],
            "panelCount": 1,
            "export": {
                "format": "png",
                "dpi": 300,
                "sizePreset": "single-column",
                "grayscalePreview": False,
            },
        }
    )
    plan = classic_plan(data, spec, analyze_chart(data, spec))
    assert plan
    scales = {"x": {"scale": "log10"}, "y": {"scale": "log10"}}
    plan = apply_notes(apply_axis_controls(plan, [scales]), [NOTES])
    panel = plan["panels"][0]
    points = next(mark for mark in panel["marks"] if mark["kind"] == "points")
    bracket = panel["notes"][4]

    def place(x: float, y: float) -> list[float]:
        return [axis_position("log10", x), axis_position("log10", y)]

    return {
        "positions": [
            {"scale": scale, "value": value, "position": axis_position(scale, value)}
            for scale, values_ in SAMPLES.items()
            for value in values_
        ],
        "plan": plan,
        "placed": {
            "points": [place(x, y) for x, y in zip(points["x"], points["y"], strict=True)],
            "bracket": [
                place(bracket["x"][0], bracket["foot"]),
                place(bracket["x"][0], bracket["y"]),
                place(bracket["x"][1], bracket["y"]),
                place(bracket["x"][1], bracket["foot"]),
            ],
            "bracketLabel": place(*bracket["labelAt"]),
            "rectLabel": place(*panel["notes"][3]["labelAt"]),
        },
        "names": [
            {
                "labels": labels,
                "pitch": pitch,
                "size": size,
                "written": category_names(labels, pitch, size)._asdict(),
            }
            for labels, pitch, size in NAMES
        ],
        "besideNames": [
            {
                "labels": labels,
                "room": room,
                "pitch": pitch,
                "size": size,
                "written": beside_names(labels, room, pitch, size)._asdict(),
            }
            for labels, room, pitch, size in BESIDE
        ],
        "valueLabels": [
            {"labels": labels, "places": places, "size": size, "shown": apart(labels, places, size)}
            for labels, length, size in VALUES
            for places in [[length * i / (len(labels) - 1) for i in range(len(labels))]]
        ],
        "valueTitles": [
            {"title": title, "room": room, "lines": title_lines(title, room)}
            for title, room in TITLES
        ],
        "lying": [lying(layer.kind) for layer in LAYERS.values() if "orientation" in layer.options],
        "logHistogram": log_histogram(),
        "layered": layered(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    built = json.loads(json.dumps(build()))
    if args.check:
        if json.loads(DESTINATION.read_text(encoding="utf-8")) != built:
            raise SystemExit("plan-placement.json differs from the Python contract")
        print("Plan placement fixture matches.")
    else:
        DESTINATION.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
