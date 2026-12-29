"""Compute the figure in a reproduction bundle again and say where the results differ.

    python -m labviz_api.reproduce <bundle.zip>

Exit code 0: the same results. 1: something differs or could not be computed. 2: not a bundle.
3: nothing differs, but something could not be compared: the report names it.
"""

from __future__ import annotations

import argparse
import io
import logging
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_core import from_json, to_json

from . import __version__
from .engine.fit.lines import METHOD as LINES_METHOD
from .engine.fit.nonlinear import METHOD as NONLINEAR_METHOD
from .engine.stats.fit_comparison import INTERVALS_METHOD, POOLED_METHOD
from .figure_spec import as_figure, chart_ids, layer_ids
from .refusals import PreparationError
from .render_plan import plan_hash
from .reproduction_bundle import (
    Bundle,
    BundleChart,
    BundleError,
    drawing_name,
    package_versions,
    read_bundle,
    result_name,
)
from .research_charts import compute_chart
from .research_figure_render import render_board
from .research_figure_sources import scientific_source
from .research_preparation import prepare
from .research_survival_chart import median_notes
from .table_charts import requested

#: Processors round the last digits differently. A larger relative difference is a difference.
ROUNDING = 1e-9
#: A curve found by iteration stops a little beside the best one, and where depends on the last
#: digits (measured on 410 curves whose parameters the data determine: up to 8e-7).
FITTED = 1e-5
#: The numbers of a result that come from such a curve.
FIT_METHODS = (NONLINEAR_METHOD, LINES_METHOD)
FROM_FITS = ("fits.curves", "analysis.result")
#: These digests cover numbers compared one by one here; one last digit changes them.
DIGESTS = frozenset({"resultSha256", "planHash"})
#: What a result says of its own numbers since 2.9.
SAID_SINCE_2_9 = frozenset({"undetermined", "medianStretch"})
#: How far a p-value of the random integration may be from the exact one (measured: 6e-4).
RANDOM_P = 1e-3
#: Until 2.9 these took an upper tail as 1 minus the lower one, which rounds it by up to this.
RANK_TESTS = frozenset({"mann_whitney", "wilcoxon_paired", "wilcoxon_one_sample"})
LOST_TAIL = 4e-16
SHOWN = 10
VERDICTS = {
    0: "The results are the same.",
    1: "The results differ.",
    3: "No result differs, but not everything could be compared.",
}


@dataclass
class Comparison:
    """Stored against computed values, by where they are."""

    name: str
    numbers: int = 0
    differences: list[str] = field(default_factory=list)
    #: Numbers that differ by rounding only, counted by the field they are in.
    rounded: dict[str, int] = field(default_factory=dict)
    largest: float = 0.0
    #: Computed here but not stored: by an older version, or because it was taken out.
    added: list[str] = field(default_factory=list)
    digests: list[str] = field(default_factory=list)
    #: Set aside on purpose, with the reason.
    retired: list[str] = field(default_factory=list)
    #: Where the numbers come from curves found by iteration.
    fitted: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not (self.added or self.retired)

    def check(self, stored: Any, computed: Any, at: str = "") -> None:
        if isinstance(stored, dict) and isinstance(computed, dict):
            for key in [*stored, *(key for key in computed if key not in stored)]:
                here = f"{at}.{key}" if at else str(key)
                if key in DIGESTS:
                    if stored.get(key) != computed.get(key):
                        self.digests.append(here)
                elif key not in computed:
                    self.differences.append(f"{here}: stored, but not computed")
                elif key not in stored:
                    self.added.append(here)
                else:
                    self.check(stored[key], computed[key], here)
        elif isinstance(stored, list) and isinstance(computed, list):
            if len(stored) != len(computed):
                self.differences.append(f"{at}: {len(stored)} items stored, {len(computed)} now")
                return
            for index, (was, now) in enumerate(zip(stored, computed, strict=True)):
                self.check(was, now, f"{at}[{index}]")
        elif is_number(stored) and is_number(computed):
            self.numbers += 1
            if stored == computed:
                return
            try:
                relative = abs(stored - computed) / max(abs(stored), abs(computed))
            except OverflowError:  # An integer beyond any number computed here.
                relative = math.inf
            if relative <= (FITTED if at.startswith(self.fitted) else ROUNDING):
                place = at.split("[")[0]
                self.rounded[place] = self.rounded.get(place, 0) + 1
                self.largest = max(self.largest, relative)
            else:
                self.differences.append(f"{at}: {stored!r:.120} stored, {computed!r:.120} now")
        elif type(stored) is not type(computed) or stored != computed:
            self.differences.append(f"{at}: {stored!r:.120} stored, {computed!r:.120} now")

    def lines(self) -> Iterator[str]:
        state = "DIFFERENT" if self.differences else "same" if self.complete else "INCOMPLETE"
        yield f"{state:11}{self.name}"
        for text in self.differences[:SHOWN]:
            yield f"           {text}"
        if len(self.differences) > SHOWN:
            yield f"           and {len(self.differences) - SHOWN} more"
        if self.rounded:
            yield (
                f"           only the last digits of {sum(self.rounded.values())} of "
                f"{self.numbers} numbers differ, by at most {self.largest:.0e} of their size: "
                f"{', '.join(self.rounded)}"
            )
        if self.added:
            more = f" and {len(self.added) - SHOWN} more" if len(self.added) > SHOWN else ""
            yield f"           not stored, so not compared: {', '.join(self.added[:SHOWN])}{more}"
        for text in self.retired:
            yield f"           not compared: {text}"
        if self.digests:
            yield f"           not the stored digest: {', '.join(self.digests)}"


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def as_stored(value: Any) -> Any:
    """What saving and reading a value gives, so both sides have the same types."""
    return from_json(to_json(value))


def named(bundle: Bundle, chart: BundleChart) -> str:
    """A chart by the panels it is in, since several may have one title."""
    figure = as_figure(bundle.manifest.figure)
    panels = [
        panel.label
        for panel, stack in zip(figure.panels, layer_ids(figure), strict=True)
        if chart.id in stack
    ]
    title = f": {chart.title}" if chart.title else ""
    return f"panel {', '.join(panels)}{title} ({chart.recipe})"


def pooled_test(stored: Any, computed: dict[str, Any]) -> str | None:
    """Set aside an EC50 test on pooled curves, which 2.6 ran where there is now no p-value.

    What the two versions say in another form is compared in the stored one: the difference of
    the EC50s, and why the curves could not be compared by experimental unit.
    """
    was, now = (r.get("analysis") if isinstance(r, dict) else None for r in (stored, computed))
    if not (
        isinstance(was, dict)
        and isinstance(was.get("result"), dict)
        and was.get("method") == POOLED_METHOD
        and now
        and now["method"] == INTERVALS_METHOD
    ):
        return None
    p = was["result"].get("p")
    # Of `repeats`: how many readings of how many units the test counted.
    for key in ("method", "methodVersion", "repeats"):
        now[key] = was.get(key)
    now["ec50Fallback"] = now.pop("ec50NotCompared")
    first, second = now["result"].pop("curveEc50s")
    now["result"]["estimate"] = {
        "name": "ec50_difference",
        "value": first["ec50"] - second["ec50"],
        "lower": None,
        "upper": None,
        "level": first["level"],
    }
    for key in ("statistic", "df", "p", "models"):
        now["result"][key] = was["result"].get(key)
    shown = f"p = {p!r:.24}" if is_number(p) else "no p-value"
    return (
        f"the pooled EC50 test ({shown} stored; its statistic, df, models and counted repeats). "
        "LabViz no longer runs it: it can report a difference between experiments as one "
        "between groups"
    )


def lost_tail(stored: Any, computed: dict[str, Any]) -> str | None:
    """Set aside the last digits of a small p-value of a rank test, which 2.8 could store as 0."""
    was, now = (r.get("analysis") if isinstance(r, dict) else None for r in (stored, computed))
    if not (isinstance(was, dict) and now and now["method"] in RANK_TESTS):
        return None
    result, before = now["result"], was.get("result")
    p = before.get("p") if isinstance(before, dict) else None
    if result.get("exact") or not is_number(p) or abs(p - result["p"]) > LOST_TAIL:
        return None
    exact, result["p"] = result["p"], p
    if abs(p - exact) <= ROUNDING * exact:
        return None
    return (
        f"the last digits of p = {p!r:.24}, which is {exact:.6g}. LabViz took it from 1 minus "
        "the other tail until 2.9, which loses the digits of very small values"
    )


def random_dunnett(stored: Any, computed: dict[str, Any]) -> str | None:
    """Set aside Dunnett's numbers that 2.6 integrated at random, if its p-values are near enough.

    Its intervals are not compared: at 99 % they could be wrong many times over.
    """
    was, now = (r.get("analysis") if isinstance(r, dict) else None for r in (stored, computed))
    if not (isinstance(was, dict) and was.get("seed") and now and now["seed"] == 0):
        return None
    try:
        before, after = (a["result"]["comparisons"]["rows"] for a in (was, now))
        pairs = list(zip(before, after, strict=True))
        if any(abs(a["p"] - b["p"]) > RANDOM_P for a, b in pairs):
            return None
        kept = [{key: a[key] for key in ("p", "lower", "upper")} for a, _ in pairs]
    except (KeyError, TypeError, ValueError):  # Not what 2.6 stores: compared as it is.
        return None
    now.update(seed=was["seed"], methodVersion=was.get("methodVersion"))
    for (_, row), numbers in zip(pairs, kept, strict=True):
        row.update(numbers)
    return (
        f"the intervals of Dunnett's comparisons; their p-values agree within {RANDOM_P}. LabViz "
        "2.6 integrated both at random, and its intervals at 99 % confidence could be far too wide"
    )


def undetermined_fit(stored: Any, computed: dict[str, Any]) -> str | None:
    """Set aside the parameters the data do not determine: any of many values fits as well, and
    which one comes out differs between computers. The drawn curve and its residuals do not."""
    try:
        curves = zip(stored["fits"]["curves"], computed["fits"]["curves"], strict=True)
        was, now = stored["analysis"], computed["analysis"]
        found = [(a, b) for a, b in curves if a.get("undetermined") or b.get("undetermined")]
        for before, after in found:
            after["parameters"] = before["parameters"]
        if now and any(row.get("undetermined") for row in now["result"].get("unitEc50s", [])):
            # Every number of the comparison is made from the EC50s of the units.
            now["result"] = was["result"]
        elif now and found:
            names = {after["group"] for _, after in found}
            old, new = (a["result"].get("curveEc50s", []) for a in (was, now))
            now["result"]["curveEc50s"] = [
                a if b["group"] in names else b for a, b in zip(old, new, strict=True)
            ]
        elif not found:
            return None
    except (KeyError, TypeError, ValueError, AttributeError):  # Not a fit: compared as it is.
        return None
    return "numbers of fitted curves that the data do not determine"


def not_yet_said(stored: Any, computed: Any, at: str = "") -> list[str]:
    """Take out what 2.8 did not say about its own numbers, so that the drawing is the same too."""
    if isinstance(stored, list) and isinstance(computed, list):
        items = zip(stored, computed, strict=False)
        return [
            name
            for index, pair in enumerate(items)
            for name in not_yet_said(*pair, f"{at}[{index}]")
        ]
    if not (isinstance(stored, dict) and isinstance(computed, dict)):
        return []
    found = []
    for key in list(computed):
        here = f"{at}.{key}" if at else key
        if key in stored:
            found += not_yet_said(stored[key], computed[key], here)
        elif key in SAID_SINCE_2_9:
            del computed[key]
            found.append(here)
    return found


def without_median_notes(stored: Any, computed: dict[str, Any]) -> None:
    """The plan of a survival chart is a part of its result, and names the rule of a median too."""
    said = {text for note in median_notes(computed["analysis"]) for text in (note.en, note.zh)}
    before = stored.get("plan") if isinstance(stored, dict) else None
    notes = before.get("disclosures") if isinstance(before, dict) else None
    if isinstance(notes, list) and not any(note in said for note in notes):
        plan = computed["plan"]
        plan["disclosures"] = [note for note in plan["disclosures"] if note not in said]


def without_later_fields(saved: Any, computed: dict[str, Any]) -> None:
    """Take out of a chart's result what the version that saved it did not store."""
    if not isinstance(saved, dict):
        return
    # LabViz 2.5 did not store the column that names the y axis, and drew "unspecified".
    if "valueField" not in saved:
        computed.pop("valueField", None)
    # Nor did 2.8 store that a curved baseline came out straight.
    if "straightCurve" not in (saved.get("peakFit") or {}):
        (computed.get("peakFit") or {}).pop("straightCurve", None)


def compared(
    name: str, chart: BundleChart, saved: Any, computed: dict[str, Any], *copies: dict[str, Any]
) -> Comparison:
    """The stored result of a chart against the computed one. That one, and `copies` of it, lose
    what the version that saved the chart said otherwise."""
    comparison = Comparison(name)
    if (computed.get("fits") or {}).get("method") in FIT_METHODS:
        comparison.fitted = FROM_FITS
    for set_aside in (pooled_test, random_dunnett, lost_tail, undetermined_fit):
        if retired := set_aside(saved, computed):
            comparison.retired.append(retired)
    added: list[str] = []
    for result in (*copies, computed):
        if chart.survival:
            without_median_notes(saved, result)
        added = not_yet_said(saved, result)
    comparison.added += added
    comparison.check(saved, computed)
    return comparison


def reproduce(bundle: Bundle) -> list[Comparison]:
    """Compute each chart's result from its rows, then draw each panel from those results."""
    manifest = bundle.manifest
    comparisons: list[Comparison] = []
    prepared: dict[int, dict[str, Any]] = {}
    loaded: dict[str, dict[str, Any]] = {}
    for index, chart in enumerate(manifest.charts):
        if chart.kind == "classic":
            continue
        name = f"result of {named(bundle, chart)}"
        saved = bundle.stored(result_name(index))
        try:
            if asked := chart.counts or chart.survival:
                table = requested(asked)
                loaded[chart.id] = table.capture(asked)
                computed = as_stored(loaded[chart.id][table.key])
            else:
                assert chart.spec is not None and chart.revision is not None
                revision = manifest.revisions[chart.revision]
                if chart.revision not in prepared:
                    raw = bundle.table(revision.table)
                    prepared[chart.revision] = as_stored(prepare(raw, revision.plan))
                computed = as_stored(compute_chart(prepared[chart.revision], chart.spec))
                without_later_fields(saved, computed)
                loaded[chart.id] = scientific_source(computed, revision.id)
        except PreparationError as error:
            comparisons.append(Comparison(name, differences=[f"could not be computed: {error}"]))
        else:
            # What is drawn from a table is a copy of its own.
            copies = [loaded[chart.id][table.key]] if asked else []
            comparisons.append(compared(name, chart, saved, computed, *copies))
            if asked and isinstance(saved, dict):
                # A figure names a table's chart by the digest of its result, compared above.
                kind = "survival" if chart.survival else "counts"
                stored = plan_hash({key: item for key, item in saved.items() if key != "request"})
                loaded[chart.id]["revisionId"] = f"{kind}:{stored[:12]}"
    if manifest.drawings and len(loaded) == len(manifest.charts):
        comparisons += drawings(bundle, loaded)
    return comparisons


def drawings(bundle: Bundle, loaded: dict[str, dict[str, Any]]) -> Iterator[Comparison]:
    figure = bundle.manifest.figure
    try:
        artifacts, _ = render_board(
            [loaded[key] for key in chart_ids(figure)],
            figure,
            layers=[[loaded[key] for key in stack] for stack in layer_ids(figure)],
        )
    except PreparationError as error:
        yield Comparison("drawing", differences=[f"could not be drawn: {error}"])
        return
    # Every place of a drawing starts with "": its curves are not named apart from the rest.
    fits = (source.get("scientific", {}).get("fits") or {} for source in loaded.values())
    fitted = ("",) if any(fit.get("method") in FIT_METHODS for fit in fits) else ()
    for index, label in enumerate(bundle.manifest.drawings):
        comparison = Comparison(f"drawing of panel {label}", fitted=fitted)
        comparison.check(bundle.stored(drawing_name(index)), from_json(artifacts["plan:" + label]))
        yield comparison


def report(bundle: Bundle, comparisons: list[Comparison]) -> Iterator[str]:
    manifest = bundle.manifest
    yield f"LabViz {__version__}; the bundle was made by LabViz {manifest.labviz_version}"
    here = package_versions()
    for name, pinned in manifest.packages.items():
        if here.get(name) != pinned:
            yield f"note       {name} is {here.get(name)} here and was {pinned}"
    for comparison in comparisons:
        yield from comparison.lines()
    for chart in manifest.charts:
        if chart.kind == "classic":
            yield f"not run    {named(bundle, chart)}: saved without the steps before it"
    if not manifest.drawings:
        yield "not run    drawings: the bundle has none to compare with"
    yield VERDICTS[exit_code(comparisons)]
    if len(comparisons) < len(manifest.charts) + len(as_figure(manifest.figure).panels):
        yield "This covers only what was run."


def exit_code(comparisons: list[Comparison]) -> int:
    if any(comparison.differences for comparison in comparisons):
        return 1
    return 0 if all(comparison.complete for comparison in comparisons) else 3


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m labviz_api.reproduce",
        description="Compute the figure in a LabViz reproduction bundle again.",
    )
    parser.add_argument("bundle", type=Path)
    path = parser.parse_args(arguments).bundle
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            # A title may hold characters the terminal cannot show.
            stream.reconfigure(errors="backslashreplace")
    # A missing bold weight of a font changes no number.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    try:
        bundle = read_bundle(path)
        comparisons = reproduce(bundle)
    except (BundleError, OSError) as error:
        print(f"Not read: {error}", file=sys.stderr)
        return 2
    for line in report(bundle, comparisons):
        # Titles come from the file; a control character could rewrite what the terminal shows.
        print("".join(letter if letter.isprintable() else "\ufffd" for letter in line))
    return exit_code(comparisons)


if __name__ == "__main__":
    sys.exit(main())
