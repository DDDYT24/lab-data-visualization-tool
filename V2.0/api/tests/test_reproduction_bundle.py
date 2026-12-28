"""A figure's reproduction bundle: the same when computed again; hostile ones refused."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from scipy import optimize
from test_count_figures import CELLS
from test_figure_layout import figure
from test_research_api import settings, unlock
from test_research_chart_api import applied
from test_template_difference import DESIGNS, Lab, lab, plan_of, source

from labviz_api import reproduction_bundle, research_figure_store
from labviz_api.main import create_app
from labviz_api.reproduce import Comparison, lost_tail, main, reproduce
from labviz_api.reproduction_bundle import BundleError, read_bundle, result_name

__all__ = ["lab"]

#: The R20 figure's designs and the fitted one, as in plan acceptance 3.
NAMES = ["R01", "R05", "R12", "R13", "R09"]


def saved_bundle(lab: Lab, board: str, path: Path, base: str | None = None) -> Path:
    base = base or lab.base
    made = lab.client.post(
        f"{base}/outputs/bundle", json={"boardId": board, "reviewedIncludedData": True}
    )
    assert made.status_code == 200, made.text
    response = lab.client.get(f"{base}/outputs/{made.json()['id']}/download")
    assert "reproduction-" in response.headers["content-disposition"]
    file = path / "bundle.zip"
    file.write_bytes(response.content)
    return file


def same(path: Path) -> list[Comparison]:
    comparisons = reproduce(read_bundle(path))
    assert comparisons
    for comparison in comparisons:
        assert (comparison.differences, comparison.rounded, comparison.added) == ([], {}, [])
        assert comparison.numbers
    return comparisons


@pytest.mark.parametrize("name", NAMES)
def test_a_design_computed_again_gives_the_stored_numbers(
    lab: Lab, name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    board = lab.board([lab.chart(name, source(name))], title="Figure")
    path = saved_bundle(lab, board, tmp_path)
    kind = DESIGNS[name][2].get("kind", "grouped_strip")
    assert [item.name for item in same(path)] == [
        f"result of panel A: {name} ({kind})",
        "drawing of panel A",
    ]
    assert main([str(path)]) == 0
    assert capsys.readouterr().out.endswith("The results are the same.\n")


def test_a_composed_figure_keeps_each_table_once(lab: Lab, tmp_path: Path) -> None:
    first = lab.chart("R01", source("R01"))
    violin = lab.post(
        "/charts", {"revisionId": first["revisionId"], "spec": {"kind": "violin", "title": "形状"}}
    )
    charts = [first, *(lab.chart(name, source(name)) for name in ("R05", "R12"))]
    board = lab.board(
        [*charts, violin],
        layout={"rows": 2, "cols": 2, "labelStyle": "journal"},
        canvas={"sizePreset": "journal_183"},
        palette={"categorical": "okabe_ito"},
        title="图 Batch",
    )
    path = saved_bundle(lab, board, tmp_path)
    bundle = read_bundle(path)
    assert (bundle.manifest.tables, len(bundle.manifest.revisions)) == (3, 3)
    assert len(same(path)) == 8


@pytest.mark.parametrize(("moved", "code"), [(5e-4, 3), (0.002, 1)])
def test_dunnetts_numbers_of_2_6_are_set_aside_when_near(
    lab: Lab, moved: float, code: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = saved_bundle(lab, lab.board([lab.chart("R05", source("R05"))]), tmp_path)

    def random(result: Any) -> None:
        result["analysis"]["seed"] = 20261129
        row = result["analysis"]["result"]["comparisons"]["rows"][0]
        row.update(p=row["p"] + moved, lower=-450.0, upper=460.0)

    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries["results/1.json"] = changed(entries["results/1.json"], random)
    # The stored drawing shows the stored p, and is drawn again from it.
    entries["drawings/1.json"] = entries["drawings/1.json"].replace(b"p = 0.1530", b"p = 0.1535")
    assert main([str(written(tmp_path, entries))]) == code
    assert ("not compared: the intervals of Dunnett" in capsys.readouterr().out) == (code == 3)


@pytest.mark.parametrize(
    ("stored", "exact", "set_aside"),
    [(0.0, 9.4e-28, True), (8.21565e-15, 8.0e-15, True), (0.0, 1e-9, False), (0.03, 0.03, False)],
)
def test_a_small_p_that_2_8_rounded_is_set_aside(
    stored: float, exact: float, set_aside: bool
) -> None:
    def result(p: float) -> dict[str, Any]:
        return {"analysis": {"method": "mann_whitney", "result": {"p": p, "exact": False}}}

    computed = result(exact)
    assert (lost_tail(result(stored), computed) is not None) == set_aside
    assert computed["analysis"]["result"]["p"] == (stored if set_aside else exact)


def test_layers_and_notes_are_computed_again(lab: Lab, tmp_path: Path) -> None:
    revision = applied(lab.client, lab.project, source("R05"), plan_of("R05"))
    boxes, dots = (
        lab.post("/charts", {"revisionId": revision, "spec": {**DESIGNS["R05"][2], "kind": kind}})
        for kind in ("box_points", "grouped_strip")
    )
    body = figure([boxes["id"]], "A", layout={"rows": 1, "cols": 1})
    body["panels"][0]["layers"].append({"kind": "chart", "chartId": dots["id"]})
    pair = boxes["analysis"]["result"]["comparisons"]["rows"][0]["groups"]
    body["panels"][0]["annotations"] = [
        {"kind": "hline", "value": 1.2, "label": "Limit"},
        {
            "kind": "bound_bracket",
            "chartId": boxes["id"],
            "method": "one_way_anova",
            "comparisonMethod": "dunnett",
            "pair": pair,
            "labelStyle": "stars",
        },
    ]
    board = lab.post("/figure-boards", body)["id"]
    assert len(same(saved_bundle(lab, board, tmp_path))) == 3


def test_a_count_chart_is_computed_from_its_cells(lab: Lab, tmp_path: Path) -> None:
    captured = lab.post("/figure-sources/counts", {"cells": CELLS})
    board = lab.post("/figure-boards", figure([captured["id"]], "A"))["id"]
    assert len(same(saved_bundle(lab, board, tmp_path))) == 2


def test_a_classic_panel_is_named_and_not_run(
    lab: Lab, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    classic = lab.post("/figure-sources", {"panel": 1})["id"]
    alone = lab.post("/figure-boards", figure([classic], "A"))["id"]
    request = {"boardId": alone, "reviewedIncludedData": True}
    refused = lab.client.post(lab.base + "/outputs/bundle", json=request)
    assert refused.json()["code"] == "bundle-classic"
    chart = lab.chart("R01", source("R01"))
    board = lab.post(
        "/figure-boards", figure([chart["id"], classic], "AB", layout={"rows": 1, "cols": 2})
    )["id"]
    made = lab.post("/outputs/bundle", {**request, "boardId": board})
    assert len(made["notReproducible"]) == 1
    path = saved_bundle(lab, board, tmp_path)
    assert len(same(path)) == 1
    assert main([str(path)]) == 0
    shown = capsys.readouterr().out
    assert "(classic): saved without" in shown and "not run    drawings" in shown


def test_a_copied_project_gives_a_bundle_of_the_same_figure(lab: Lab, tmp_path: Path) -> None:
    board = lab.board([lab.chart("R05", source("R05"))])
    copy = lab.client.post(f"/api/v1/projects/{lab.project}/duplicate").json()["projectId"]
    base = f"/api/v1/projects/{copy}/research"
    (copied,) = lab.client.get(base + "/figure-boards").json()["boards"]
    assert copied["id"] != board
    same(saved_bundle(lab, copied["id"], tmp_path, base))


def test_the_list_tells_the_kinds_apart_and_data_must_be_reviewed(lab: Lab) -> None:
    board = lab.board([lab.chart("R01", source("R01"))])
    unread = {"boardId": board, "reviewedIncludedData": False}
    refused = lab.client.post(lab.base + "/outputs/bundle", json=unread)
    assert refused.json()["code"] == "output-review"
    lab.post("/outputs/bundle", {**unread, "reviewedIncludedData": True})
    draft = lab.post("/outputs/preview", {"boardId": board})
    lab.post(
        "/outputs",
        {"token": draft["token"], "notes": draft["notes"], "reviewedIncludedData": True},
    )
    listed = lab.client.get(lab.base + "/outputs").json()["outputs"]
    assert [item["kind"] for item in listed] == ["research", "reproduction"]


@pytest.fixture(scope="module")
def one_design(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    folder = tmp_path_factory.mktemp("bundle")
    with TestClient(create_app(settings(folder))) as client:
        unlock(client)
        lab = Lab(client)
        path = saved_bundle(lab, lab.board([lab.chart("R01", source("R01"))]), folder)
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.fixture
def entries(one_design: dict[str, bytes]) -> dict[str, bytes]:
    return dict(one_design)


def written(path: Path, entries: dict[str, bytes], **options: Any) -> Path:
    with zipfile.ZipFile(path / "other.zip", "w", **options) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path / "other.zip"


def changed(content: bytes, change: Callable[[Any], None]) -> bytes:
    value = json.loads(content)
    change(value)
    return json.dumps(value).encode()


def test_a_changed_number_is_found_and_a_last_digit_is_only_reported(
    entries: dict[str, bytes], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def scale(factor: float) -> dict[str, bytes]:
        def change(result: Any) -> None:
            result["analysis"]["result"]["p"] *= factor

        return {**entries, "results/1.json": changed(entries["results/1.json"], change)}

    assert main([str(written(tmp_path, scale(1.001)))]) == 1
    assert "analysis.result.p: " in capsys.readouterr().out
    assert main([str(written(tmp_path, scale(1 + 1e-15)))]) == 0
    assert "only the last digits of 1 of " in capsys.readouterr().out


def test_changed_data_give_another_result(entries: dict[str, bytes], tmp_path: Path) -> None:
    def change(table: Any) -> None:
        table["cells"][0][table["columns"].index("value")] = "99"

    entries["tables/1.json"] = changed(entries["tables/1.json"], change)
    assert main([str(written(tmp_path, entries))]) == 1


@pytest.mark.parametrize(
    "missing",
    [
        ("results/1.json", lambda result: result.pop("analysis")),
        ("results/1.json", lambda result: result.clear()),
        ("drawings/1.json", lambda drawing: drawing.clear()),
        ("bundle.json", lambda m: m["charts"][0]["spec"].update(levelOrder=["one"])),
    ],
)
def test_a_value_that_is_not_stored_is_never_called_the_same(
    entries: dict[str, bytes],
    missing: tuple[str, Callable[[Any], None]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, change = missing
    entries[name] = changed(entries[name], change)
    assert main([str(written(tmp_path, entries))]) in {1, 3}
    assert "The results are the same." not in capsys.readouterr().out


def test_a_figure_saved_by_2_5_without_a_unit_gives_the_same(
    entries: dict[str, bytes], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def older(drawing: Any) -> None:
        drawing["panels"][0]["axes"]["y"]["title"] = "unspecified"

    entries["results/1.json"] = changed(entries["results/1.json"], lambda r: r.pop("valueField"))
    entries["drawings/1.json"] = changed(entries["drawings/1.json"], older)
    assert main([str(written(tmp_path, entries))]) == 0
    assert "INCOMPLETE" not in capsys.readouterr().out


def test_another_digest_is_named_and_a_huge_number_differs(
    entries: dict[str, bytes], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = entries["results/1.json"]
    entries["results/1.json"] = changed(result, lambda r: r.update(resultSha256="0" * 64))
    assert main([str(written(tmp_path, entries))]) == 0
    assert "not the stored digest: resultSha256" in capsys.readouterr().out
    entries["results/1.json"] = changed(result, lambda r: r["analysis"]["result"].update(p=10**400))
    assert main([str(written(tmp_path, entries))]) == 1


Change = Callable[[dict[str, bytes]], None]


def put(name: str, content: bytes) -> Change:
    return lambda entries: entries.update({name: content})


def edit(name: str, change: Callable[[Any], None]) -> Change:
    return lambda entries: entries.update({name: changed(entries[name], change)})


@pytest.mark.parametrize(
    "change",
    [
        put("../outside.txt", b"x"),
        put("C:/outside.txt", b"x"),
        put("tables/2.json", b"{}"),
        put("bundle.json", b"[]"),
        put("bundle.json", b"[" * 100_000),
        put("tables/1.json", b"{}"),
        put("results/1.json", b'{"p": NaN}'),
        lambda entries: entries.pop("bundle.json"),
        lambda entries: entries.pop("results/1.json"),
        edit("bundle.json", lambda m: m.update(schemaVersion=2)),
        edit("bundle.json", lambda m: m.update(command="run")),
        edit("bundle.json", lambda m: m.update(tables=10**12)),
        edit("bundle.json", lambda m: m["charts"][0].update(revision=1)),
        edit("bundle.json", lambda m: m["charts"][0].update(kind="classic")),
        edit("bundle.json", lambda m: m["charts"][0].update(id="other")),
        edit(
            "bundle.json",
            lambda m: m.update(
                charts=[{**m["charts"][0], "kind": "classic", "spec": None, "revision": None}],
                revisions=[],
                tables=0,
            ),
        ),
        edit("bundle.json", lambda m: m["charts"][0]["spec"].update(jitterWidth=99)),
        edit("bundle.json", lambda m: m["drawings"].append("../A")),
        edit("bundle.json", lambda m: m["revisions"][0]["plan"].update(script="x")),
        edit("tables/1.json", lambda t: t["cells"][0].pop()),
        edit("tables/1.json", lambda t: t["ids"].pop()),
        edit("tables/1.json", lambda t: t["sourceIds"].__setitem__(0, "unknown")),
        edit("tables/1.json", lambda t: t["columns"].__setitem__(0, t["columns"][1])),
    ],
)
def test_a_bundle_that_does_not_fit_together_is_refused(
    entries: dict[str, bytes],
    change: Change,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    change(entries)
    path = written(tmp_path, entries)
    before = {item: item.stat().st_mtime_ns for item in tmp_path.rglob("*")}
    assert main([str(path)]) == 2
    assert capsys.readouterr().err.startswith("Not read: ")
    assert {item: item.stat().st_mtime_ns for item in tmp_path.rglob("*")} == before


def test_sizes_are_measured_not_believed(
    entries: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = sum(map(len, entries.values()))
    path = written(tmp_path, entries, compression=zipfile.ZIP_DEFLATED)
    monkeypatch.setattr(reproduction_bundle, "MAX_CONTENT", content)
    read_bundle(path)
    monkeypatch.setattr(reproduction_bundle, "MAX_CONTENT", content - 1)
    with pytest.raises(BundleError, match="content is too large"):
        read_bundle(path)
    monkeypatch.setattr(reproduction_bundle, "MAX_FILE", path.stat().st_size - 1)
    with pytest.raises(BundleError, match="larger than a bundle"):
        read_bundle(path)


def test_a_size_that_lies_is_refused(entries: dict[str, bytes], tmp_path: Path) -> None:
    path = written(tmp_path, entries, compression=zipfile.ZIP_DEFLATED)
    data = bytearray(path.read_bytes())
    start = data.rindex(b"PK\x01\x02")
    data[start + 24 : start + 28] = struct.pack("<I", 5)
    path.write_bytes(data)
    assert main([str(path)]) == 2


def test_many_small_values_are_refused_before_they_are_parsed(
    entries: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reproduction_bundle, "MAX_VALUES", 100_000)
    read_bundle(written(tmp_path, entries))
    entries["results/1.json"] = b"[" + b"[]," * 100_000 + b"[]]"
    with pytest.raises(BundleError, match="content is too large"):
        read_bundle(written(tmp_path, entries))


def test_a_damaged_file_list_is_refused(entries: dict[str, bytes], tmp_path: Path) -> None:
    path = written(tmp_path, entries)
    good = path.read_bytes()
    start = good.index(b"PK\x01\x02")
    offset = bytearray(good)
    offset[-6:-2] = struct.pack("<I", len(good))
    name = bytearray(good)
    name[start + 8 : start + 10] = struct.pack("<H", 0x800)
    name[start + 46] = 0xFF
    for content in (offset, name):
        path.write_bytes(content)
        assert main([str(path)]) == 2


def test_the_first_scenes_keep_the_projects_ids(
    lab: Lab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = lab.board([lab.chart("R01", source("R01"))])
    stored = research_figure_store.artifact_row

    def flat(*args: Any) -> dict[str, str]:
        scene = json.loads(stored(*args)["scene_json"])
        del scene["panelRowSets"], scene["rowSets"]
        return {"scene_json": json.dumps(scene)}

    monkeypatch.setattr(reproduction_bundle, "artifact_row", flat)
    same(saved_bundle(lab, board, tmp_path))


def test_a_long_file_list_or_another_format_is_refused_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = written(tmp_path, {f"{i}.json": b"" for i in range(300)}).read_bytes()

    def opened(*args: Any) -> None:
        raise AssertionError("The file list must not be read.")

    monkeypatch.setattr(zipfile, "ZipFile", opened)
    for content in (many, many + b"tail", b"", b"not a zip at all, only some text"):
        path = tmp_path / "file.zip"
        path.write_bytes(content)
        with pytest.raises(BundleError):
            read_bundle(path)


def test_other_compressions_and_repeated_names_are_refused(
    entries: dict[str, bytes], tmp_path: Path
) -> None:
    with pytest.raises(BundleError, match="compression"):
        read_bundle(written(tmp_path, entries, compression=zipfile.ZIP_LZMA))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive, pytest.warns(UserWarning):
        for content in (b"1", b"2"):
            archive.writestr("bundle.json", content)
    path = tmp_path / "twice.zip"
    path.write_bytes(stream.getvalue())
    with pytest.raises(BundleError, match="two entries"):
        read_bundle(path)


@pytest.mark.parametrize("name", ["r20", "violin"])
def test_a_bundle_made_on_another_computer_gives_the_same(name: str) -> None:
    """Made on Windows from the v25 designs with LabViz 2.5.0's numbers; never made again here."""
    path = Path(__file__).parent / f"fixtures/reproduction_{name}.zip"
    for comparison in reproduce(read_bundle(path)):
        assert comparison.differences == []
        assert comparison.largest < 1e-12


def test_what_2_8_did_not_say_of_its_numbers_is_no_difference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Made by LabViz 2.8.0; never made again. One EC50 the doses do not determine, and a median
    in a stretch at 50 %."""
    path = Path(__file__).parent / "fixtures/reproduction_v28_notes.zip"
    fit, ends, *drawn = reproduce(read_bundle(path))
    assert not any(item.differences for item in (fit, ends, *drawn))
    assert not any(item.added for item in drawn)
    assert {name.rsplit(".", 1)[-1] for name in fit.added} == {"undetermined"}
    assert ends.added == ["analysis.curves[0].medianStretch"]
    assert main([str(path)]) == 3
    assert "The results differ" not in capsys.readouterr().out


def test_a_fit_found_a_little_beside_the_stored_one_is_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As on another computer. The EC50 the data do not determine moves the most."""
    bundle = read_bundle(Path(__file__).parent / "fixtures/reproduction_v28_notes.zip")
    solve = optimize.least_squares

    def beside(residuals: Any, start: Any, **options: Any) -> Any:
        solved = solve(residuals, start, **options)
        solved.x = solved.x * (1 + 1e-7)
        return solved

    with monkeypatch.context() as patch:
        patch.setattr(optimize, "least_squares", beside)
        fit, _, *drawn = reproduce(bundle)
    assert not any(item.differences for item in (fit, *drawn))
    assert fit.largest > 1e-9
    assert fit.retired == ["numbers of fitted curves that the data do not determine"]

    name = result_name(0)
    stored = json.loads(bundle.entries[name])
    first, second = stored["fits"]["curves"]
    second["parameters"][2]["estimate"] *= 2
    first["parameters"][2]["estimate"] *= 1.001
    second["y"][5] *= 1.001
    bundle.entries[name] = json.dumps(stored).encode()
    fit, *_ = reproduce(bundle)
    assert [text.split(":")[0] for text in fit.differences] == [
        "fits.curves[0].parameters[2].estimate",
        "fits.curves[1].y[5]",
    ]


POOLED = Path(__file__).parent / "fixtures/reproduction_pooled_ec50.zip"


@pytest.fixture
def pooled() -> dict[str, bytes]:
    """Made by LabViz 2.6.0 from the R13 design without experimental units; never made again."""
    with zipfile.ZipFile(POOLED) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_a_pooled_ec50_test_is_named_as_no_longer_run(capsys: pytest.CaptureFixture[str]) -> None:
    result, drawing = reproduce(read_bundle(POOLED))
    assert not (result.differences or drawing.differences or drawing.added)
    assert main([str(POOLED)]) == 3
    out = capsys.readouterr().out
    assert "INCOMPLETE result of panel A: EC50 (xy)" in out
    assert "same       drawing of panel A" in out
    assert "not compared: the pooled EC50 test (p = 1.8736111892867205e-15 stored; " in out
    assert "LabViz no longer runs it" in out
    assert out.endswith("No result differs, but not everything could be compared.\n")
    assert "are the same" not in out and "The results differ" not in out


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["fits"]["curves"][0]["parameters"][0].update(value=1),
        lambda r: r["analysis"]["result"]["estimate"].update(value=-0.7),
        lambda r: r["analysis"]["ec50Fallback"].update(reason="too-few-units"),
        lambda r: r["analysis"]["groups"][0].update(n=26),
        lambda r: r["analysis"].update(result=None),
        lambda r: r["analysis"].update(result=[]),
        lambda r: r["analysis"].update(ec50Fallback=None),
    ],
)
def test_another_difference_beside_a_pooled_ec50_test_is_found(
    pooled: dict[str, bytes],
    change: Callable[[Any], None],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pooled["results/1.json"] = changed(pooled["results/1.json"], change)
    assert main([str(written(tmp_path, pooled))]) == 1
    assert capsys.readouterr().out.endswith("The results differ.\n")


def test_what_the_pooled_ec50_test_counted_is_part_of_it(
    pooled: dict[str, bytes], tmp_path: Path
) -> None:
    pooled["results/1.json"] = changed(
        pooled["results/1.json"],
        lambda r: r["analysis"].update(repeats={"observations": 54, "units": 6}),
    )
    assert main([str(written(tmp_path, pooled))]) == 3
