"""New drawings keep their texts, legends and marks apart; measured on the drawn figure."""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from typing import Any

import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from test_group_order import new_chart, prepared
from test_research_tests import R09, R12, r12_by_reading, reference

from labviz_api.plan_notes import marked_plan
from labviz_api.research_chart_render import draw_plan
from labviz_api.research_count_chart import CountChartRequest, count_chart
from labviz_api.research_preparation import PreparationPlan, parse_sources, prepare

TUKEY = {"method": "one_way_anova", "comparisons": "tukey"}
LONG = [
    "Vehicle control",
    "Low dose compound A",
    "High dose compound A",
    "Compound A + *in vivo* inhibitor",
]
CONDITIONS = {
    "groups": LONG,
    "rows": [
        {"label": "Compound A", "groups": LONG[1:]},
        {"label": "Inhibitor of the pathway", "groups": LONG[3:]},
    ],
}
CELLS = [["Outcome", "Control", "Drug"], ["Alive", "12", "20"], ["Dead", "18", "10"]]
DOSE = {
    "sample": "replicate",
    "group": "compound",
    "x": "concentration_uM",
    "value": "viability_pct",
}


def table(names: list[str], units: int = 8) -> dict[str, Any]:
    chance = random.Random(3)
    rows = [
        f"m{g}-{i},{name},{800 - 60 * g + chance.gauss(0, 60):.0f}"
        for g, name in enumerate(names)
        for i in range(units)
    ]
    mapping = {"sample": "mouse", "experimentalUnit": "mouse", "group": "arm", "value": "volume"}
    return prepared("\n".join(["mouse,arm,volume", *rows]).encode(), mapping)


def repeated() -> dict[str, Any]:
    mapping = R12 | {"sample": "reading", "factorB": "time_min"}
    return prepare(
        parse_sources("test", [("test.csv", r12_by_reading())]),
        PreparationPlan.model_validate({"mapping": mapping}),
    )


def pairs() -> dict[str, Any]:
    rows = [
        f"a{i},Drug,{time},{10 + i + (3 + i % 3) * after}"
        for i in range(8)
        for after, time in enumerate(("before", "after"))
    ]
    mapping = {
        "sample": "animal",
        "experimentalUnit": "animal",
        "pair": "animal",
        "time": "time",
        "group": "arm",
        "value": "v",
    }
    return prepared("\n".join(["animal,arm,time,v", *rows]).encode(), mapping)


def doses(count: int) -> list[str]:
    return [f"Dose {i}" for i in range(count)]


CHARTS: dict[str, Callable[..., dict[str, Any]]] = {
    "two": lambda **o: new_chart(
        table(["Vehicle", "Drug"]), kind="bar_points", test={"method": "welch_t"}, **o
    ),
    "three": lambda **o: new_chart(table(doses(3)), kind="grouped_strip", test=TUKEY, **o),
    "ten": lambda **o: new_chart(
        table(doses(10)), kind="bar_points", test={**TUKEY, "comparisons": "dunnett"}, **o
    ),
    "thirty": lambda **o: new_chart(table(doses(30), 3), kind="grouped_strip", **o),
    "factor": lambda **o: new_chart(
        reference("R09_two_factor", R09),
        kind="factor_bar",
        test={"method": "two_way_anova", "comparisons": "within_group"},
        **o,
    ),
    "repeated": lambda **o: new_chart(
        repeated(),
        kind="factor_strip",
        test={"method": "mixed_model", "comparisons": "levels_first"},
        **o,
    ),
    "fitted": lambda **o: new_chart(
        reference("R13_dose_response", DOSE),
        kind="xy",
        fit={"model": "four_parameter_logistic"},
        **o,
    ),
    "paired": lambda **o: new_chart(
        pairs(), kind="paired", pairTimes=["before", "after"], test={"method": "paired_t"}, **o
    ),
    "conditions": lambda **o: new_chart(
        table(LONG), kind="bar_points", conditions=CONDITIONS, test=TUKEY, **o
    ),
    "long": lambda **o: new_chart(table(LONG), kind="bar_points", **o),
}


def drawn_figure(monkeypatch: pytest.MonkeyPatch, draw: Callable[[], Any], look: Any) -> None:
    """Call `look` with the laid out figure and its renderer, just before its first export."""
    original = Figure.savefig
    looked: list[bool] = []

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not looked:
            looked.append(True)
            self.draw_without_rendering()
            look(self, self.canvas.get_renderer())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    draw()
    assert looked


def shown(texts: Any) -> list[Any]:
    return [text for text in texts if text.get_visible() and text.get_text().strip()]


def marks_under(ax: Any, box: Any, renderer: Any) -> list[Any]:
    """The marks of a plot that reach into a box."""
    lines = [
        line
        for line in ax.lines
        if line.get_path().transformed(line.get_transform()).intersects_bbox(box, filled=False)
    ]
    others = []
    for item in ax.collections:
        # Points have offsets; error bars, bands and violins have their own outlines.
        places = item.get_offset_transform().transform(item.get_offsets())
        shapes = [path.transformed(item.get_transform()) for path in item.get_paths()]
        if len(places) > 1 or places.any():
            hit = any(box.contains(x, y) for x, y in places)
        else:
            hit = any(shape.intersects_bbox(box, filled=True) for shape in shapes)
        others += [item] * hit
    others += [patch for patch in ax.patches if patch.get_window_extent(renderer).overlaps(box)]
    return lines + others


def collisions(figure: Any, renderer: Any) -> list[tuple[str, str]]:
    """Texts of a figure that lie on each other or run off the page."""
    texts = shown(figure.findobj(Text))
    boxes = []
    for text in texts:
        box = text.get_window_extent(renderer)
        if above := len(text.get_text()) - len(text.get_text().lstrip("\n")):
            # The name of a condition stands on its line below empty ones.
            lines = text.get_text().count("\n") + 1
            box = Bbox([(box.x0, box.y0), (box.x1, box.y1 - box.height * above / lines)])
        boxes.append((text.get_text(), box))
    page = figure.bbox
    off = [
        (name, "page")
        for name, box in boxes
        if box.x0 < -1 or box.y0 < -1 or box.x1 > page.x1 + 1 or box.y1 > page.y1 + 1
    ]
    return off + [
        (first, second)
        for (first, a), (second, b) in itertools.combinations(boxes, 2)
        # Half a point at 300 dpi: the empty ascent of two stacked lines may touch.
        if min(a.x1, b.x1) - max(a.x0, b.x0) > 2 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2
    ]


@pytest.mark.parametrize("locale", ["en", "zh"])
@pytest.mark.parametrize("name", CHARTS)
def test_a_new_chart_keeps_its_parts_apart(
    monkeypatch: pytest.MonkeyPatch, name: str, locale: str
) -> None:
    plan = marked_plan(CHARTS[name](locale=locale, title="Tumour volume 肿瘤体积"))

    def look(figure: Any, renderer: Any) -> None:
        ax = figure.axes[0]
        if name != "thirty":
            assert collisions(figure, renderer) == []
        legend = ax.get_legend()
        assert (legend is None) == (not plan["panels"][0]["legend"])
        if legend is not None:
            box = legend.get_window_extent(renderer)
            assert marks_under(ax, box, renderer) == []
            # Where the preview has it: above the plot.
            assert box.y0 >= ax.bbox.y1
        # The line of the chart stands right under what is above it.
        footer = figure.texts[0].get_window_extent(renderer)
        above = [
            text.get_window_extent(renderer)
            for text in shown(figure.findobj(Text))
            if text is not figure.texts[0]
        ]
        gap = min(box.y0 for box in above) - footer.y1
        assert 0 < gap / renderer.points_to_pixels(1) < 20
        assert footer.y0 / renderer.points_to_pixels(1) < 12
        assert ax.bbox.height > 0.5 * 5.5 * figure.dpi

    drawn_figure(monkeypatch, lambda: draw_plan(plan, formats=("png",)), look)


@pytest.mark.parametrize("name", ["ten", "thirty", "long"])
def test_every_group_is_named_under_its_tick(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    plan = marked_plan(CHARTS[name]())

    def look(figure: Any, renderer: Any) -> None:
        texts = figure.axes[0].get_xticklabels()
        wanted = [tick["label"] for tick in plan["panels"][0]["axes"]["x"]["ticks"]]
        plain = [" ".join(label.replace("*", "").split()) for label in wanted]
        rows = [
            " ".join(text.get_text().replace("*", "").replace("·", " ").split()) for text in texts
        ]
        assert rows == plain
        angles = {text.get_rotation() for text in texts}
        assert angles == {90.0 if name == "thirty" else 0.0}
        # Lines at one angle are apart when their boxes across that angle are.
        line = renderer.points_to_pixels(texts[0].get_fontsize())
        ticks = [text.get_window_extent(renderer) for text in texts]
        if name == "thirty":
            assert ticks[1].x0 - ticks[0].x0 >= line
        else:
            assert not any(a.overlaps(b) for a, b in itertools.pairwise(ticks))

    drawn_figure(monkeypatch, lambda: draw_plan(plan, formats=("png",)), look)


def test_the_counts_of_a_new_count_chart_and_its_legend_stand_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chart = count_chart(CountChartRequest(cells=CELLS).new())

    def look(figure: Any, renderer: Any) -> None:
        assert collisions(figure, renderer) == []
        legend = figure.axes[0].get_legend().get_window_extent(renderer)
        gap = legend.y0 - figure.texts[0].get_window_extent(renderer).y1
        assert 0 < gap / renderer.points_to_pixels(1) < 20

    drawn_figure(monkeypatch, lambda: draw_plan(chart["plan"], formats=("png",)), look)


def test_a_chart_saved_before_the_rule_is_drawn_as_before() -> None:
    spec = CHARTS["three"]()["spec"]
    assert spec["wording"] == "plain"
    new = marked_plan(CHARTS["three"]())
    old = marked_plan(CHARTS["three"](wording=None))
    assert new["geometry"]["layout"] == "clear-text-v1"
    assert "layout" not in old["geometry"]
    assert "layout" not in count_chart(CountChartRequest(cells=CELLS))["plan"]["geometry"]
