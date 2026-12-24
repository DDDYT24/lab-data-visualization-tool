"""Moving parts of a drawn figure: each lands where it was dropped, in every export format."""

from __future__ import annotations

import io
import re
import zlib
from threading import Lock
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image
from test_bound_brackets import bracket
from test_figure_draft import NOTES, opened  # noqa: F401  (a fixture)
from test_figure_layout import figure
from test_research_tests import R09, chart, r01, reference

import labviz_api.research_figure_draft as drafts
from labviz_api.figure_spec import FigureSpec, project_board, upgrade_board
from labviz_api.plan_notes import BRACKET_DROP
from labviz_api.refusals import PreparationError
from labviz_api.research_figure_moves import FigureMove, clamped
from labviz_api.research_figure_render import figure_inches, render_board
from labviz_api.research_figure_sources import scientific_source

#: Acceptance 4: how far from where it was dropped a part may be drawn.
LIMIT_MM = 0.5
MOSAIC = {"kind": "mosaic", "rows": 2, "cols": 2, "mosaic": ["AB", "CC"]}
#: A journal figure with a shared axis and Chinese text, and a canvas scaled up.
FIGURES: dict[str, dict[str, Any]] = {
    "journal": {
        "canvas": {"sizePreset": "journal_183", "dpi": 150},
        "axisMode": "shared_y",
        "title": "处理组与对照组",
    },
    "scaled": {
        "canvas": {"sizePreset": "custom", "width": 14.0, "height": 11.0, "unit": "in", "dpi": 100}
    },
}
# Not on a grid line or on each other, so that the points of each are its own.
ANNOTATIONS: list[dict[str, Any]] = [
    {"kind": "text", "x": 0.5, "y": 31.3, "text": "峰值 Peak"},
    {"kind": "hline", "value": 24.3, "label": "Limit"},
    {"kind": "vline", "value": 0.37, "label": "界限"},
    {"kind": "rect", "x": [0.11, 0.53], "y": [21.7, 34.9], "label": ""},
    {"kind": "bracket", "x": [0.0, 1.0], "y": 27.6, "label": "n.s."},
]


class Editor:
    """An editor's drafts of a figure whose charts are at hand."""

    def __init__(self, sources: dict[str, Any]) -> None:
        self.drafts = drafts.FigureDrafts(None, Lock())  # type: ignore[arg-type]
        self.drafts._sources = lambda _, ids: ({i: sources[i] for i in ids}, {}, 0)  # type: ignore
        self.sources, self.sequence = sources, 0

    def draw(self, spec: FigureSpec) -> dict[str, Any]:
        self.sequence += 1
        return self.drafts.render("p", "one", self.sequence, spec)

    def parts(self) -> Any:
        assert self.drafts.last is not None
        return self.drafts.last[2]

    def move(self, spec: FigureSpec, part: Any, by: tuple[float, float]) -> dict[str, Any]:
        self.sequence += 1
        kind, panel, index = part
        move = FigureMove(figure=spec, kind=kind, panel=panel, index=index, by=list(by))
        return self.drafts.render("p", "one", self.sequence, move)

    def files(self, spec: FigureSpec) -> dict[str, bytes]:
        panels = [self.sources[str(panel.layers[0].chart_id)] for panel in spec.panels]
        files = render_board(panels, spec)[0]
        return files | render_board(panels, spec, tiff_dpi=200)[0]


def editor() -> Editor:
    compared = scientific_source(chart(r01(), test={"method": "welch_t"}), "a")
    factors = scientific_source(chart(reference("R09_two_factor", R09), kind="factor_strip"), "b")
    factors["ySignature"] = compared["ySignature"]
    return Editor({"compared": compared, "factors": factors})


def drawn_figure(name: str) -> FigureSpec:
    spec = FigureSpec.model_validate(
        figure(["compared", "factors", "factors"], "ABC", layout=MOSAIC, **FIGURES[name])
    )
    spec.panels[0].annotations = [bracket(chartId="compared", labelStyle="p")]
    body = spec.panels[1].model_dump(by_alias=True) | {"annotations": ANNOTATIONS}
    spec.panels[1] = type(spec.panels[1]).model_validate(body)
    return spec


def apply(spec: FigureSpec, part: Any, change: dict[str, Any]) -> FigureSpec:
    """What the editor does with the answer to a move."""
    body = spec.model_dump(by_alias=True, mode="json")
    kind, label, index = part
    ((field, value),) = change.items()
    if kind.endswith("Edge"):
        body["layout"][field] = value
    else:
        panel = next(item for item in body["panels"] if item["label"] == label)
        if field == "annotation":
            panel["annotations"][index] = value
        else:
            panel[field] = value
    return FigureSpec.model_validate(body)


NUMBER = r"-?\d+(?:\.\d+)?"


def marks(kind: str, payload: bytes, size: tuple[float, float]) -> Any:
    """Everything a file draws, as places in millimetres from the top left: the coloured pixels
    of an image, and the points of the paths and texts of a vector file."""
    width, height = (side * 25.4 for side in size)
    if kind in ("png", "tiff"):
        with Image.open(io.BytesIO(payload)) as image:
            return np.asarray(image.convert("RGB")).astype(int)
    if kind == "svg":
        text = payload.decode()
        paths = re.findall(r'\sd="([^"]*)"', text)
        paths += [f"{x} {y}" for x, y in re.findall(r'\sx="([^"]*)" y="([^"]*)"', text)]
        pairs = [p for path in paths for p in re.findall(rf"({NUMBER})[ ,]({NUMBER})", path)]
        return {(float(x) / 72 * 25.4, float(y) / 72 * 25.4) for x, y in pairs}
    streams = re.findall(rb"stream\r?\n(.*?)endstream", payload, re.S)
    found = set()
    for stream in streams:
        try:
            text = zlib.decompressobj().decompress(stream).decode("latin-1")
        except zlib.error:
            continue
        for x, y in re.findall(rf"({NUMBER}) ({NUMBER}) (?:m|l|Td|cm)\b", text):
            found.add((float(x) / 72 * 25.4, height - float(y) / 72 * 25.4))
    return found


def moved_corners(
    kind: str, before: bytes, after: bytes, size: tuple[float, float], darker: int
) -> tuple[Any, Any]:
    """The left and top edge of what differs between two files, in each of them."""
    old, new = marks(kind, before, size), marks(kind, after, size)
    if kind in ("png", "tiff"):
        # A part is darker than the paper it uncovers or covers.
        corners = []
        for mine, other in ((old, new), (new, old)):
            rows, columns = np.nonzero((other - mine).sum(axis=2) > darker)
            corners.append(
                (
                    columns.min() / mine.shape[1] * size[0] * 25.4,
                    rows.min() / mine.shape[0] * size[1] * 25.4,
                )
            )
        return corners[0], corners[1]
    return tuple(  # type: ignore[return-value]
        (min(x for x, _ in own), min(y for _, y in own)) for own in (old - new, new - old)
    )


NOTE_PARTS = [("note", "A", 0), *(("note", "B", index) for index in range(len(ANNOTATIONS)))]


@pytest.mark.parametrize("name", FIGURES)
@pytest.mark.parametrize("part", [*NOTE_PARTS, ("legend", "C", None)])
def test_a_dropped_part_is_drawn_there_in_every_format(name: str, part: Any) -> None:
    view = editor()
    spec = drawn_figure(name)
    view.draw(spec)
    if part[0] == "note":
        # An automatic legend goes wherever a moved line leaves room for it.
        spec.panels[1].legend_at = [0.65, 0.98]
        view.draw(spec)
    if part == ("note", "A", 0):
        # At its automatic height its label moves the panel's title.
        spec = apply(spec, part, view.move(spec, part, (0.0, 0.1))["change"])
    if part[0] == "legend":
        # Once a legend is placed, the layout no longer depends on where it is.
        spec = apply(spec, part, view.move(spec, part, (0.0, 0.0))["change"])
    movable = view.parts()[part]
    by = clamped(movable, [0.0371, 0.0293])
    if not any(by):
        by = clamped(movable, [0.0371, -0.0293])
    moved = apply(spec, part, view.move(spec, part, by)["change"])
    size = figure_inches(spec)
    before, after = view.files(spec), view.files(moved)
    # The shade of a range is faint.
    darker = 45 if part == ("note", "B", 3) else 150
    for kind in ("png", "tiff", "svg", "pdf"):
        start, end = moved_corners(kind, before[kind], after[kind], size, darker)
        for axis in (0, 1):
            wanted = by[axis] * size[axis] * 25.4
            assert end[axis] - start[axis] == pytest.approx(wanted, abs=LIMIT_MM), (kind, axis)


def frames(monkeypatch: pytest.MonkeyPatch, view: Editor, spec: FigureSpec) -> dict[str, list[Any]]:
    """The panels' frames, in millimetres from the top left, as each format is written."""
    found: dict[str, list[Any]] = {}
    original = Figure.savefig

    def keep(drawn: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(drawn, target, *args, **kwargs)
        width, height = (side * 25.4 for side in drawn.get_size_inches())
        boxes = [ax.get_position() for ax in drawn.axes[: len(spec.panels)]]
        found[kwargs["format"]] = [
            (b.x0 * width, (1 - b.y1) * height, b.x1 * width, (1 - b.y0) * height) for b in boxes
        ]
        return result

    with monkeypatch.context() as patched:
        patched.setattr(Figure, "savefig", keep)
        view.files(spec)
    return found


@pytest.mark.parametrize("name", FIGURES)
@pytest.mark.parametrize("by", [0.05, -0.06])
def test_a_dropped_panel_edge_is_drawn_there(
    monkeypatch: pytest.MonkeyPatch, name: str, by: float
) -> None:
    view = editor()
    spec = drawn_figure(name)
    view.draw(spec)
    size = figure_inches(spec)
    before = frames(monkeypatch, view, spec)
    assert set(before) == {"png", "svg", "pdf", "tiff"}
    for part, step, (panel, side), other in (
        (("columnEdge", None, 0), (by, 0.0), (0, 2), (1, 0)),
        (("rowEdge", None, 0), (0.0, by), (0, 3), (2, 1)),
    ):
        moved = apply(spec, part, view.move(spec, part, step)["change"])
        after = frames(monkeypatch, view, moved)
        assert set(after) == set(before)
        wanted = (step[0] or step[1]) * size[side % 2] * 25.4
        for kind, boxes in after.items():
            for at, edge in ((panel, side), other):
                went = boxes[at][edge] - before[kind][at][edge]
                assert went == pytest.approx(wanted, abs=LIMIT_MM), (kind, part, at)
    # The figure as it stands says where its parts are, so the next drop starts from there.
    assert view.parts()


@pytest.mark.parametrize(
    ("preset", "rows", "fit_table"),
    [("journal_89", 1, "panel"), ("journal_183", 2, "none"), ("journal_183", 2, "below")],
)
def test_an_edge_is_drawn_where_it_stops(preset: str, rows: int, fit_table: str) -> None:
    """The margins follow the width of a column, so a small one is the hardest to place."""
    view = editor()
    spec = FigureSpec.model_validate(
        figure(
            ["compared", "factors"] * rows,
            "ABCD"[: 2 * rows],
            layout={"rows": rows, "cols": 2},
            canvas={"sizePreset": preset, "dpi": 150},
            fitTable=fit_table,
        )
    )
    size = figure_inches(spec)
    for kind, axis in (("columnEdge", 0), ("rowEdge", 1))[:rows]:
        part = (kind, None, 0)
        view.draw(spec)
        first = view.parts()[part]
        for far in (1.0, -1.0):
            step = clamped(first, [far, far])
            assert abs(step[axis]) > 0.1
            view.draw(spec)
            view.move(spec, part, step)
            went = view.parts()[part].at[axis] - first.at[axis]
            off = abs(went - step[axis]) * size[axis] * 25.4
            assert off <= LIMIT_MM, (part, far, off)


def test_what_is_dropped_is_drawn_once_unless_the_layout_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = editor()
    spec = drawn_figure("journal")
    view.draw(spec)
    drawn: list[FigureSpec] = []

    def seen(sources: Any, board: Any, **kwargs: Any) -> Any:
        drawn.append(board)
        return render_board(sources, board, **kwargs)

    monkeypatch.setattr(drafts, "render_board", seen)
    for _ in range(10):
        answer = view.move(spec, ("note", "B", 0), (0.01, -0.01))
        spec = apply(spec, ("note", "B", 0), answer["change"])
    # Ten drops in a row, each taken from the image of the one before it.
    assert len(drawn) == 10 and drawn[-1] == spec
    # The same figure asked for from another place is first drawn to see where its parts are.
    view.drafts.forget()
    view.move(spec, ("note", "B", 0), (0.01, 0.0))
    assert len(drawn) == 12


def test_parts_stop_at_the_edge_of_where_they_can_be_drawn() -> None:
    view = editor()
    spec = drawn_figure("journal")
    view.draw(spec)
    for part in [*NOTE_PARTS, ("legend", "B", None), ("columnEdge", None, 0), ("rowEdge", None, 0)]:
        for by in ((1.0, 1.0), (-1.0, -1.0)):
            answer = view.move(spec, part, by)
            assert apply(spec, part, answer["change"]), part
            for element in answer["elements"]:
                assert all(0 <= edge <= 1 for edge in element["box"])
            view.draw(spec)
    # A bound bracket keeps its feet inside the axes and the axes as they are.
    low = view.move(spec, ("note", "A", 0), (0.0, 1.0))
    assert low["change"]["annotation"]["offset"] < 0
    note = view.parts()["note", "A", 0]
    assert note.reach[3] == pytest.approx(0, abs=1e-3)
    ratios = view.move(spec, ("columnEdge", None, 0), (1.0, 0.0))["change"]["columnRatios"]
    assert ratios[1] == pytest.approx(0.4, abs=0.05)


def test_a_moved_bracket_leaves_the_others_where_they_are() -> None:
    three = chart(r01(), test={"method": "welch_t"})
    view = Editor({"chart": scientific_source(three, "a")})
    spec = FigureSpec.model_validate(figure(["chart"], "A"))
    spec.panels[0].annotations = [bracket(), bracket(labelStyle="p")]
    before = [box["box"] for box in view.draw(spec)["elements"] if box["kind"] == "note"]
    spec = apply(spec, ("note", "A", 0), view.move(spec, ("note", "A", 0), (0, 0.2))["change"])
    after = [box["box"] for box in view.draw(spec)["elements"] if box["kind"] == "note"]
    assert after[1] == before[1] and after[0][1] == pytest.approx(before[0][1] + 0.2, abs=0.002)
    offset = spec.panels[0].annotations[0].offset  # type: ignore[union-attr]
    assert offset is not None and -1 < offset < -BRACKET_DROP


def test_a_moved_legend_takes_no_room_and_lies_over_the_next_panel() -> None:
    view = editor()
    spec = drawn_figure("scaled")
    view.draw(spec)
    spec = apply(
        spec, ("legend", "B", None), view.move(spec, ("legend", "B", None), (0, 0.4))["change"]
    )
    boxes = {(e["kind"], e["panel"]): e["box"] for e in view.draw(spec)["elements"]}
    left, top, width, height = boxes["legend", "B"]
    assert top > boxes["panel", "B"][1] + boxes["panel", "B"][3]

    def drawn_there(figure: FigureSpec) -> Any:
        image = marks("png", view.files(figure)["png"], figure_inches(figure))
        rows = slice(int(top * len(image)) + 2, int((top + height) * len(image)) - 2)
        columns = slice(int(left * image.shape[1]) + 2, int((left + width) * image.shape[1]) - 2)
        return image[rows, columns]

    elsewhere = spec.model_copy(deep=True)
    elsewhere.panels[1].legend_at = [0.02, 0.98]
    assert (drawn_there(spec) != drawn_there(elsewhere)).any()
    # Also when the panel below it has a legend put by hand, whose own panel is drawn later.
    both = spec.model_copy(deep=True)
    both.panels[2].legend_at = [0.02, 0.98]
    assert (drawn_there(both) == drawn_there(spec)).mean() > 0.99


def test_a_moved_legend_stays_on_the_page() -> None:
    """Its place is one on its panel, which another arrangement may put at the other side."""
    view = editor()
    spec = drawn_figure("journal")
    for at in ([40.0, 0.5], [-40.0, 30.0]):
        spec.panels[1].legend_at = at
        boxes = {(e["kind"], e["panel"]): e["box"] for e in view.draw(spec)["elements"]}
        left, top, width, height = boxes["legend", "B"]
        assert width > 0.05 and height > 0.02
        assert min(left, top, 1 - left - width, 1 - top - height) > -0.002
        # One drag takes it from there.
        step = clamped(view.parts()["legend", "B", None], [0.3 if at[0] < 0 else -0.3, 0.2])
        view.move(spec, ("legend", "B", None), step)
        went = view.parts()["legend", "B", None].at[0] - left
        assert went == pytest.approx(step[0], abs=0.003)


def test_a_part_that_is_gone_is_refused() -> None:
    view = editor()
    spec = drawn_figure("journal")
    for part in (("note", "B", 9), ("legend", "Z", None), ("columnEdge", None, 4)):
        with pytest.raises(PreparationError) as refused:
            view.move(spec, part, (0.1, 0.1))
        assert refused.value.code == "figure-part-gone"


def test_a_figure_without_moves_keeps_its_stored_form() -> None:
    spec = drawn_figure("journal")
    body = spec.model_dump(mode="json")
    assert not {"columnRatios", "rowRatios"} & set(body["layout"])
    assert all("legendAt" not in panel for panel in body["panels"])
    assert "offset" not in body["panels"][0]["annotations"][0]
    plain = FigureSpec.model_validate(figure(["a", "b"], "AB", layout={"rows": 1, "cols": 2}))
    board = project_board(plain)
    assert board is not None and upgrade_board(board) == plain
    plain.panels[0].legend_at = [0.5, 0.5]
    assert project_board(plain) is None


@pytest.mark.parametrize("ratios", [[1.0], [1.0, 1.0, 1.0], [0.1, 1.9], [0.0, 2.0]])
def test_ratios_are_one_for_each_column_and_none_too_small(ratios: list[float]) -> None:
    with pytest.raises(ValueError):
        FigureSpec.model_validate(
            figure(["a"], "AB", layout={"rows": 1, "cols": 2, "columnRatios": ratios})
        )


def test_a_move_over_the_api_answers_with_the_image_and_stores_nothing(opened: Any) -> None:  # noqa: F811
    client, base, ids, draw, _ = opened
    body = figure(ids[:1], "AB", layout={"rows": 1, "cols": 2})
    body["panels"][1]["annotations"] = NOTES
    drawn = draw(body).json()
    reach = {(e["kind"], e["panel"], e["index"]): e["reach"] for e in drawn["elements"]}
    assert reach["panel", "A", None] is None
    assert reach["note", "B", 1][:2] == [0, 0] and reach["columnEdge", None, 0][2:] == [0, 0]
    boards = client.get(base + "/figure-boards").json()
    move = {"figure": body, "kind": "note", "panel": "B", "index": 0, "by": [0, 0.05]}
    answer = client.post(base + "/figure-moves?session=one&sequence=2", json=move)
    assert answer.status_code == 200, answer.text
    view = answer.json()
    assert view["superseded"] is False and view["sequence"] == 2
    assert view["change"]["annotation"]["y"] < 3 and view["image"] != drawn["image"]
    assert client.get(base + "/figure-boards").json() == boards
    for bad in ({"kind": "title"}, {"by": [2, 0]}, {"extra": 1}):
        refused = client.post(base + "/figure-moves?session=one&sequence=3", json=move | bad)
        assert refused.status_code == 422
    late = client.post(base + "/figure-moves?session=one&sequence=4", json=move | {"index": 8})
    assert late.status_code == 422 and late.json()["code"] == "figure-part-gone"
