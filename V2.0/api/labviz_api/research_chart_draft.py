"""A chart that is not saved yet: what a table and its settings would give, with nothing stored."""

from __future__ import annotations

from time import perf_counter
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator
from pydantic_core import from_json

from .cancellation import Cancelled, LatestDrafts, checkpoint, stopped_by
from .plan_notes import marked_plan
from .preflight import unlike_quantities
from .refusals import PreparationError
from .research_chart_render import draw_plan
from .research_chart_store import chart_row, result_view
from .research_charts import (
    ScientificChartSpec,
    comparison_follows,
    compute_chart,
    new_chart_spec,
)
from .research_contract import ResearchModel
from .research_preparation import (
    ConvertStep,
    FilterStep,
    LongStep,
    PreparationPlan,
    WideStep,
    parse_sources,
    prepare,
)
from .research_store import ResearchStore, listed_labels
from .research_tables import TableRequest, read_pasted
from .research_trace import trace

#: The settings no test reads: a chart that differs in these alone compares as before.
LOOKS = {
    "title",
    "locale",
    "category_styles",
    "palette",
    "value_title",
    "error_label",
    "conditions",
    "marks",
    "count_labels",
    "wording",
    "notes",
    "orientation",
    "legend",
    "line_scale",
    "marker_scale",
    "point_rendering",
    "jitter_seed",
    "jitter_width",
    "jitter_method",
}

UserStep = Annotated[
    FilterStep | ConvertStep | WideStep | LongStep,
    Field(discriminator="kind"),
]


class DraftTable(TableRequest):
    """A measurement table, with what the browser adds to its plan and its import when it is saved.

    Counts and survival tables are not among them: `research/table/chart` draws those unsaved.
    """

    table_type: Literal["column", "grouped", "xy"]
    #: The user's own steps, which follow the one that reads the table.
    steps: Annotated[list[UserStep], Field(max_length=29)] = Field(default_factory=list)
    analysis_unit: Literal["experimental_unit", "sample", "observation"] = "experimental_unit"
    batch_label: Annotated[str, Field(max_length=128)] | None = None


class ChartDraftRequest(ResearchModel):
    spec: ScientificChartSpec
    table: DraftTable | None = None
    #: The applied revision, instead of a table.
    revision_id: str | None = None
    #: A saved chart whose data are drawn, instead: those of its revision, applied or not.
    chart_id: str | None = None

    @model_validator(mode="after")
    def one_source(self) -> ChartDraftRequest:
        if sum(given is not None for given in (self.table, self.revision_id, self.chart_id)) != 1:
            raise ValueError("Send a table, a revision or a saved chart.")
        return self


def read_or_refuse(table: TableRequest, project_id: str) -> dict[str, Any]:
    """The table as it is read; one that cannot be is refused instead of handed back."""
    read = read_pasted(table, project_id)
    checkpoint()
    if (refusal := read["refusal"]) is not None:
        raise PreparationError(refusal["code"], refusal["message"], **refusal["params"])
    return read


def read_draft_table(table: DraftTable, project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The table prepared as a save would prepare it, IDs included, and the notices about it."""
    read = read_or_refuse(table, project_id)
    source = read["table"]
    plan = PreparationPlan.model_validate(source["plan"])
    plan = plan.model_copy(
        update={"steps": [*plan.steps, *table.steps], "analysis_unit": table.analysis_unit}
    )
    raw = parse_sources(
        project_id,
        [(source["name"], source["text"].encode())],
        batch=(table.batch_label or "").strip() or None,
    )
    checkpoint()
    notices = {name: read[name] for name in ("notice", "exclusionNotice") if name in read}
    return prepare(raw, plan), notices


class ChartDrafts(LatestDrafts):
    """Computes one editor's chart at a time, by the functions that make a saved one."""

    def __init__(self, store: ResearchStore, execution: Any) -> None:
        super().__init__(execution)
        self.store = store
        #: What the latest test was made of, and its analysis. Without it the marks of a chart
        #: would leave the figure and come back with every letter of its title.
        self._compared: tuple[Any, dict[str, Any]] | None = None
        #: The latest data and what they were read from. The comparison, the next title and the
        #: small pictures of the types are of the same table; reading it takes half their time.
        self._latest: tuple[Any, tuple[dict[str, Any], dict[str, Any]]] | None = None

    def answer(
        self,
        project_id: str,
        session: str,
        sequence: int,
        request: ChartDraftRequest,
        *,
        compare: bool,
        idle: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """The chart, or `superseded` once a newer draft came, and the timings as a header.

        Without `compare`, a chart whose comparison follows is answered without it, `pending`,
        unless the latest one was of the same test on the same values.
        An `idle` one is asked for while nobody waits: other work ends it, as a newer draft would.
        A chart that cannot be drawn is answered with its `refusal`: while somebody types that is
        no failure. `data` says what the settings can name, as soon as the data could be read.
        """
        times = [perf_counter()]
        data: dict[str, Any] | None = None
        try:
            with (
                self.turn(project_id, session, sequence, idle=idle) as token,
                stopped_by(token),
            ):
                times.append(perf_counter())
                prepared, notices = self._read(project_id, request)
                checkpoint()
                data = {"mapping": prepared["plan"]["mapping"], **listed_labels(prepared)}
                times.append(perf_counter())
                result, pending = self._computed(
                    project_id, request, prepared, compare=compare, keep=not idle
                )
                times.append(perf_counter())
                plan = marked_plan(result)
                if unlike := unlike_quantities(plan["panels"][0]):
                    notices = {**notices, "unlike": unlike}
                view = {
                    "pending": pending,
                    "plan": plan,
                    "chart": result_view(result)
                    | {name: result[name] for name in ("fits", "auc", "xKind") if name in result},
                    "data": data,
                    **trace(prepared, result),
                    **notices,
                }
                times.append(perf_counter())
        except Cancelled:
            return {"sequence": sequence, "superseded": True}, ""
        except PreparationError as error:
            # Another revision is current: the editor is out of date, not the chart.
            if error.code == "research-conflict":
                raise
            refused = {"refusal": error.body(), "data": data}
            return {"sequence": sequence, "superseded": False, **refused}, ""
        spent = zip(("wait", "read", "compute", "plan"), times, times[1:], strict=False)
        timings = ", ".join(f"{name};dur={(end - at) * 1000:.2f}" for name, at, end in spent)
        return {"sequence": sequence, "superseded": False, **view}, timings

    def picture(
        self, project_id: str, session: str, sequence: int, request: ChartDraftRequest
    ) -> tuple[bytes, str] | None:
        """The PNG a save would store of this chart and the hash of its result; None once a newer
        picture was asked for."""
        try:
            with self.turn(project_id, session, sequence) as token, stopped_by(token):
                prepared, _ = self._read(project_id, request)
                checkpoint()
                result, _ = self._computed(project_id, request, prepared, compare=True)
                plan = marked_plan(result)
                checkpoint()
                return draw_plan(plan, formats=("png",))["png"], result["resultSha256"]
        except Cancelled:
            return None

    def _read(
        self, project_id: str, request: ChartDraftRequest
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The data of a draft, and the notices about its table. Nobody may change them."""
        if request.revision_id is not None:
            self.store.require_head(project_id, request.revision_id)
        of = (project_id, request.revision_id, request.chart_id, request.table)
        last = self._latest
        if last is not None and last[0] == of:
            return last[1]
        # One table at a time: the one before is let go of first.
        self._latest = last = None
        read: tuple[dict[str, Any], dict[str, Any]]
        if request.table is not None:
            read = read_draft_table(request.table, project_id)
        elif request.chart_id is not None:
            read = self._charted(project_id, request.chart_id), {}
        else:
            assert request.revision_id is not None
            read = self._snapshot(project_id, request.revision_id), {}
        self._latest = (of, read)
        return read

    def _computed(
        self,
        project_id: str,
        request: ChartDraftRequest,
        prepared: dict[str, Any],
        *,
        compare: bool,
        keep: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """The chart's result, and whether its comparison is still to come. With `keep`, the
        comparison is the one the editor's next draft looks at first."""
        spec = new_chart_spec(prepared, request.spec)
        asked = (
            project_id,
            request.revision_id,
            request.chart_id,
            request.table,
            spec.model_dump(exclude=LOOKS),
        )
        last = self._compared
        known = last[1] if last is not None and last[0] == asked else None
        compare = compare or known is not None
        result = compute_chart(prepared, spec, compare=compare, analysis=known)
        if keep and spec.test is not None and "analysis" in result:
            self._compared = (asked, result["analysis"])
        return result, not compare and comparison_follows(spec)

    def _charted(self, project_id: str, chart_id: str) -> dict[str, Any]:
        """The data a saved chart was made of, to look at them in another way."""
        revision_id = chart_row(self.store, project_id, chart_id, header_only=True)["revision_id"]
        return self._snapshot(project_id, revision_id)

    def _snapshot(self, project_id: str, revision_id: str) -> dict[str, Any]:
        text = self.store.read_prepared(project_id, revision_id, keep=False)
        prepared: dict[str, Any] = from_json(text, cache_strings="all", allow_inf_nan=False)
        return prepared
