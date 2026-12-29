"""A newer version of the workbook the data come from: what it changed, and what taking it over
gives. Nothing is stored; the browser puts the answer into its draft."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError, model_validator

from .refusals import PreparationError
from .research_chart_draft import DraftTable, read_draft_table, read_or_refuse
from .research_charts import ScientificChartSpec, compute_chart, new_chart_spec
from .research_contract import ResearchModel
from .research_count_chart import CountChartRequest, count_chart, counted
from .research_preparation import (
    ExclusionDecision,
    FilterStep,
    PreparationPlan,
    Step,
    TableStep,
    WideStep,
    WorkbookOrigin,
    parse_sources,
    prepare,
    source_reader,
    transform,
)
from .research_reuse import Renames, map_plan, renamed_chart
from .research_store import ResearchStore, listed_labels
from .research_survival_chart import SurvivalChartRequest, survival_chart
from .research_tables import TableRequest, excluded_cells, grid, labels_open
from .result_difference import count_facts, difference, result_facts, survival_facts
from .table_changes import LISTED, Changes, Table, compare_tables, place_cells, plain
from .table_labels import labels_in_files
from .table_rules import LIMITS, canonical, struck_values, with_points
from .workbook_files import read_workbook
from .workflow_template import TemplateChart

Place = tuple[int, int]
Marks = dict[Place, str]


class CellPlace(ResearchModel):
    """A cell as an answer of this service names it: row 0 is the header."""

    row: Annotated[int, Field(ge=1)]
    column: Annotated[int, Field(ge=0)]


class ExclusionAnswer(CellPlace):
    """What the user says of an excluded value that could not be found again for certain."""

    #: Its cell in the new table; None when it is to be excluded no longer.
    to: CellPlace | None = None


class WorkbookRequest(ResearchModel):
    """The data as the browser has them, and what is drawn of them."""

    sheet: Annotated[str, Field(min_length=1, max_length=255)] | None = None
    header_row: Annotated[int, Field(ge=1, le=LIMITS["aggregateRows"] + 1)] = 1
    #: The grid.
    table: DraftTable | TableRequest | None = None
    #: Or the plan of files: those sent along, or the ones of the applied revision.
    plan: PreparationPlan | None = None
    revision_id: str | None = None
    spec: ScientificChartSpec | None = None
    count_method: Literal["chi_square", "fisher_exact"] = "chi_square"
    answers: Annotated[list[ExclusionAnswer], Field(max_length=LIMITS["aggregateRows"])] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def one_source(self) -> WorkbookRequest:
        if (self.table is None) == (self.plan is None):
            raise ValueError("Send either a table or a plan.")
        return self


@dataclass
class NewVersion:
    """The sheet as it is in the workbook now."""

    origin: WorkbookOrigin
    #: Its name and text as a source file.
    name: str
    text: bytes
    #: The rows from that of the column names on, blank ones included.
    rows: list[list[str]]
    #: The merged cells and hidden rows, which the text does not show.
    marks: dict[str, Any]
    #: The rows of units and comments that are no longer among `rows`.
    labels: int = 0


#: The longest file name Windows keeps, and that the data record.
NAME_LENGTH = 255


def read_version(name: str, payload: bytes, sheet: str | None, header_row: int) -> NewVersion:
    # A browser may send a path along; only the name is ever kept.
    name = re.split(r"[\\/:]", name)[-1] or "workbook"
    if len(name) > NAME_LENGTH:
        raise PreparationError(
            "workbook-name-long", f"The file name is longer than {NAME_LENGTH} characters."
        )
    marks: dict[str, Any] = {}
    source, text = name, payload
    if name.lower().endswith((".xlsx", ".xlsm")):
        try:
            book = read_workbook(name, payload, sheet, header_row)
        except PreparationError as error:
            if error.code == "workbook-empty" and sheet is not None:
                names = read_workbook(name, payload, None, None)["sheets"]
                if sheet not in names:
                    raise PreparationError(
                        "workbook-sheet-gone", f"The workbook has no sheet {sheet}.", sheet=sheet
                    ) from error
            raise
        if book["sheet"] is None:
            raise PreparationError(
                "workbook-sheet-gone", "Choose a sheet of the workbook.", sheet=sheet or "—"
            )
        sheet = book["sheet"]
        source, text = f"{name} [{sheet}].tsv", book["text"].encode()
        marks = {key: book[key] for key in ("merged", "hidden") if key in book}
    else:
        sheet = None
    rows: list[list[str]] = []
    reader = source_reader(source, text)
    first = 1
    try:
        while True:
            line = reader.line_num + 1
            cells = next(reader, None)
            if cells is None:
                break
            if not rows and not cells:
                continue
            first = first if rows else line
            rows.append(cells)
    except Exception as error:
        raise PreparationError("invalid-csv", f"{name}: invalid CSV/TSV.", file=name) from error
    if not rows:
        raise PreparationError("empty-input", "No measurement rows were found.")
    if reader.dialect.delimiter == ";":
        rows[1:] = with_points(rows[1:])
    width = len(rows[0])
    for at, cells in enumerate(rows):
        # In the grid a value beside the named columns would join the last group unsaid.
        beyond = [column for column, cell in enumerate(cells) if column >= width and cell.strip()]
        if beyond and sheet is not None:
            # The header ends where its cells are empty: one that was cleared, or a stray value.
            from openpyxl.utils import get_column_letter

            column = get_column_letter(beyond[0] + 1)
            cell, header = f"{column}{first + at}", f"{column}{first}"
            raise PreparationError(
                "workbook-header-blank",
                f"{name}: {cell} holds a value; header cell {header} is empty.",
                cell=cell,
                header=header,
            )
        if beyond:
            raise PreparationError(
                "row-width",
                f"{name}, row {first + at}: column count differs.",
                file=name,
                row=first + at,
            )
    return NewVersion(
        origin=WorkbookOrigin(
            file=name, sheet=sheet, header_row=first, sha256=hashlib.sha256(payload).hexdigest()
        ),
        name=source,
        text=text,
        rows=[cells[:width] for cells in rows],
        marks=marks,
    )


def distinct(names: list[str]) -> list[str]:
    """Names for columns that cannot be read as a table yet."""
    seen: set[str] = set()
    out = []
    for at, name in enumerate(names):
        while not name or name in seen:
            name = f"{name} [{at + 1}]"
        seen.add(name)
        out.append(name)
    return out


def grid_table(request: TableRequest, rows: list[list[str]], first_line: int) -> Table:
    """The grid's rows below its header, their columns named as they are read."""
    kind = request.table_type
    header = [cell.strip() for cell in rows[0]]
    blocks: list[list[str]] = []
    if kind == "survival":
        names = distinct([name.lower() for name in header])
    elif kind == "contingency":
        names = distinct([header[0] or request.row_header or "", *header[1:]])
    else:
        try:
            names, _, named = canonical(kind, header, request.row_header, request.replicates)
            blocks = [block.columns for block in named]
        except PreparationError:
            names = distinct(header)
    row_names = kind not in {"column", "survival"}
    return Table(
        names=names,
        rows=rows[1:],
        lines=[first_line + at for at in range(1, len(rows))],
        keys=[(names[0],)] if row_names else [],
        measured=set(names[1:] if row_names else names),
        blocks=blocks,
        row_names=row_names,
    )


def source_table(raw: dict[str, Any], plan: PreparationPlan) -> Table:
    """The cells of source files, and what the plan says of their columns."""
    names = [name for name in raw["columns"] if not name.startswith("__labviz_")]
    rows = [[row["cells"][name] for name in names] for row in raw["rows"]]
    lines = [row["origins"][names[0]][0]["row"] for row in raw["rows"]]
    first = plan.steps[0] if plan.steps else None
    if isinstance(first, TableStep):
        field = first.row_field
        return Table(
            names=names,
            rows=rows,
            lines=lines,
            keys=[(field,)] if field else [],
            measured={name for name in names if name != field},
            blocks=[block.columns for block in first.blocks],
            row_names=field is not None,
        )
    role = plan.mapping
    sets: list[tuple[str | None, ...]] = [
        (role.sample,),
        (role.experimental_unit,),
        (role.pair,),
        (role.sample, role.time),
        (role.sample, role.x),
        (role.sample, role.factor_b),
        (role.sample, role.technical_repeat),
        (role.pair, role.time),
        (role.experimental_unit, role.time),
        (role.sample, role.time, role.technical_repeat),
        (role.sample, role.x, role.technical_repeat),
    ]
    keys = [tuple(name for name in key if name) for key in sets if all(n in names for n in key)]
    measured = {name for name in (role.value, role.limit, role.reported) if name}
    for step in plan.steps:
        if isinstance(step, WideStep):
            measured |= set(step.fields)
    return Table(names=names, rows=rows, lines=lines, keys=keys, measured=measured)


def measured_cells(raw: dict[str, Any], plan: PreparationPlan, table: Table) -> dict[str, Place]:
    """The cell that each observation was read from, by the observation's id."""
    places = {
        (row["origins"][table.names[0]][0]["sourceId"], line): at
        for at, (row, line) in enumerate(zip(raw["rows"], table.lines, strict=True))
    }
    columns = {name: at for at, name in enumerate(table.names)}
    found: dict[str, Place] = {}
    # A value that a filter leaves out keeps its exclusion for when the filter goes.
    unfiltered: list[Step] = [step for step in plan.steps if not isinstance(step, FilterStep)]
    for steps in (unfiltered, plan.steps):
        try:
            _, rows, _ = transform(raw, steps, order=plan.date_order)
        except PreparationError:
            continue
        for row in rows:
            for ref in row["origins"].get(plan.mapping.value, [])[:1]:
                found[row["id"]] = places[ref["sourceId"], ref["row"]], columns[ref["column"]]
    return found


def new_names(before: Table, after: Table, changes: Changes) -> dict[str, str]:
    """What the new table calls the columns, and the groups named by them, that were renamed."""
    if not before.blocks:
        return dict(changes.renamed)
    old_of, new_of = (
        {name: names[0] for names in table.blocks for name in names} for table in (before, after)
    )
    votes: dict[str, dict[str, int]] = {}
    for old, new in changes.columns.items():
        name, other = before.names[old], after.names[new]
        if name in old_of and other in new_of:
            count = votes.setdefault(old_of[name], {})
            count[new_of[other]] = count.get(new_of[other], 0) + 1
    # A group is the new one that has most of its columns.
    names = {old: max(count, key=lambda new: count[new]) for old, count in votes.items()}
    if before.row_names and after.row_names:
        names[before.names[0]] = after.names[0]
    return {old: new for old, new in names.items() if old != new}


def renamed_plan(plan: PreparationPlan, before: Table, names: dict[str, str]) -> PreparationPlan:
    """The plan under the new names. Where two names that differed became one, such as a group
    renamed to another's name, the plan cannot tell them apart: the old data stay."""
    try:
        return map_plan(plan, names)
    except ValidationError as error:
        now = [names.get(name, name) for name in dict.fromkeys(before.names)]
        if len(set(now)) == len(now):
            raise
        raise PreparationError(
            "workbook-same-name", "Two groups or columns now have the same name."
        ) from error


def renamed_spec(
    spec: ScientificChartSpec, renames: Renames, prepared: dict[str, Any]
) -> ScientificChartSpec:
    """The chart's settings under the new names. What was left to the defaults stays so."""
    recipe = TemplateChart(source=0, expected_unit="", chart=spec)
    chart = renamed_chart(recipe, renames, prepared, style_every_group=False)
    named = spec.model_fields_set
    return ScientificChartSpec.model_validate(chart.model_dump(include=named))


def listed(items: list[Any]) -> dict[str, Any]:
    return {"total": len(items), "items": items[:LISTED]}


def describe(before: Table, after: Table, changes: Changes, marks: Marks) -> dict[str, Any]:
    """The changes in words' order: rows by the numbers Excel gives them, columns by name."""
    old_row = {new: old for old, new in changes.rows.items()}
    old_column = {new: old for old, new in changes.columns.items()}

    def row(table: Table, at: int) -> dict[str, Any]:
        cells = [cell.strip() for cell in table.rows[at] if cell.strip()]
        return {"line": table.lines[at], "cells": cells[:4], "more": len(cells) > 4}

    cells = [
        {
            "line": after.lines[at],
            "column": after.names[column],
            "before": before.rows[old_row[at]][old_column[column]].strip(),
            "after": after.rows[at][column].strip(),
            "excluded": (old_row[at], old_column[column]) in marks,
        }
        for at, column in changes.cells
    ]
    renamed = new_names(before, after, changes)
    replicates = {name for table in (before, after) for names in table.blocks for name in names[1:]}
    # A replicate has no name of its own that could change.
    shown = {
        old: new
        for old, new in {**dict(changes.renamed), **renamed}.items()
        if old not in replicates and (not before.blocks or old in renamed)
    }
    return {
        "cells": listed(cells),
        "added": listed([row(after, at) for at in changes.added]),
        "inserted": listed([row(after, at) for at in changes.inserted]),
        "removed": listed([row(before, at) for at in changes.removed]),
        "reordered": {"by": changes.sorted_by, "descending": changes.descending}
        if changes.reordered
        else None,
        "renamed": [{"before": old, "after": new} for old, new in shown.items()],
        "columnsAdded": changes.columns_added,
        "columnsRemoved": changes.columns_removed,
        "columnsMoved": changes.columns_moved,
        "matchedBy": changes.by,
        "unclear": listed([after.lines[at] for at in changes.unclear_after]),
    }


def cell_view(table: Table, at: Place) -> dict[str, Any]:
    return {
        "row": at[0] + 1,
        "column": at[1],
        "line": table.lines[at[0]],
        "name": table.names[at[1]],
        "value": table.rows[at[0]][at[1]].strip(),
    }


def settle(
    before: Table,
    after: Table,
    changes: Changes,
    marks: Marks,
    answers: list[ExclusionAnswer],
) -> tuple[Marks, set[Place], dict[str, Any], list[dict[str, Any]]]:
    """The exclusions in the new table, those the user put on another value, what became of
    them, and those only the user can place."""
    placed = place_cells(before, after, changes, marks)
    answered = {(item.row - 1, item.column): item.to for item in answers}
    new = {to: marks[old] for old, to in placed.found.items()}
    gone = list(placed.gone)
    # Ended by the user, whose answer was that it no longer holds.
    ended = 0
    # Put by the user on a value that is not the one excluded before.
    chosen: set[Place] = set()
    questions = []
    for old, options in placed.unclear.items():
        if old not in answered:
            questions.append(
                cell_view(before, old)
                | {"reason": marks[old], "options": [cell_view(after, at) for at in options]}
            )
        elif (to := answered[old]) is None:
            ended += 1
        elif (at := (to.row - 1, to.column)) in options:
            if at not in new:
                new[at] = marks[old]
                if plain(after.rows[at[0]][at[1]]) != plain(before.rows[old[0]][old[1]]):
                    chosen.add(at)
        else:
            raise PreparationError(
                "unknown-exclusion", "The answer names a cell that was not offered."
            )
    facts = {
        "kept": len(new) - len(chosen),
        "placed": len(chosen),
        "ended": ended,
        "gone": listed([cell_view(before, at) | {"reason": marks[at]} for at in sorted(gone)]),
    }
    return new, chosen, facts, questions


def facts_of(read: Callable[[], Any]) -> tuple[Any, dict[str, Any] | None]:
    try:
        return read(), None
    except PreparationError as error:
        return None, error.body()


def readable(read: Callable[[], Any]) -> dict[str, Any] | None:
    """Without a chart there is no result, but data that cannot be read are told."""
    _, refusal = facts_of(read)
    return {"difference": None, "refusal": refusal} if refusal else None


def compared(
    before: Callable[[], Any], after: Callable[[], Any], renames: Renames | None = None
) -> dict[str, Any]:
    """The two results. Data that cannot be drawn yet have none, and that is no failure."""
    old, _ = facts_of(before)
    new, refusal = facts_of(after)
    if new is None:
        return {"difference": None, "refusal": refusal}
    names = (renames.group, renames.level) if renames else ()
    return {"difference": difference(old, new, *names), "refusal": None}


def compare_workbook(
    store: ResearchStore,
    project_id: str,
    request: WorkbookRequest,
    name: str,
    payload: bytes,
    files: list[tuple[str, bytes]],
) -> dict[str, Any]:
    version = read_version(name, payload, request.sheet, request.header_row)
    if request.table is not None:
        version = read_as_before(version, request.table)
        answer = compare_grid(project_id, request, request.table, version)
    else:
        answer = compare_files(store, project_id, request, version, files)
    origin = version.origin.model_dump(mode="json", by_alias=True)
    return {"workbook": origin, "marks": version.marks, **answer}


def nothing_before(answer: dict[str, Any]) -> dict[str, Any]:
    """The answer when there are no data yet to compare with."""
    return {
        "first": True,
        "same": False,
        "changes": None,
        "exclusions": None,
        "questions": [],
        "data": None,
        "result": None,
        "next": answer,
    }


def read_as_before(version: NewVersion, table: TableRequest) -> NewVersion:
    """The new version with its names and label rows read as the user has confirmed them for the
    one before. Where one of these cells is another, the reading does not hold."""
    labels = table.workbook.labels if table.workbook else None
    if labels is None:
        return version
    width = max(len(labels.names), *map(len, (*labels.rows, *version.rows)))
    rows = [[*row, *[""] * (width - len(row))] for row in version.rows]
    held = [[*row, *[""] * (width - len(row))] for row in labels.rows]
    if [list(map(str.strip, row)) for row in rows[: len(held)]] != held:
        return version
    below = zip(rows[1 : len(held)], labels.roles, strict=True)
    data = [row for row, role in below if role == "data"]
    return replace(
        version,
        origin=version.origin.model_copy(update={"labels": labels}),
        rows=[[*labels.names, *[""] * (width - len(labels.names))], *data, *rows[len(held) :]],
        labels=len(labels.roles) - len(data),
    )


def compare_grid(
    project_id: str, request: WorkbookRequest, table: TableRequest, version: NewVersion
) -> dict[str, Any]:
    changed = {"cells": version.rows, "excluded": [], "struck": [], "origin": None}
    new = table.model_copy(update=changed | {"workbook": version.origin})
    new_rows = grid(new)
    # It can be taken over all the same; the user is asked there, and until then has no result.
    unread = labels_open(new, new_rows)
    if not unread:
        read_or_refuse(new, project_id)
    rows = grid(table)
    chart_table = table.table_type in {"contingency", "survival"}
    steps: list[Any] = list(table.steps) if isinstance(table, DraftTable) else []
    if len(rows) < 2:
        return nothing_before(grid_answer(new_rows, {}, steps, None, chart_table=chart_table))
    old_line = table.workbook.header_row if table.workbook else 1
    if table.workbook and (labels := table.workbook.labels):
        old_line += sum(role != "data" for role in labels.roles)
    before = grid_table(table, rows, old_line)
    after = grid_table(new, new_rows, version.origin.header_row + version.labels)
    if chart_table:
        marks = {(row - 1, column): "" for row, column in struck_values(rows, table.struck, 0)}
    else:
        marks = {(r - 1, c): reason for (r, c), reason in excluded_cells(table, rows).items()}
    changes = compare_tables(before, after)
    placed, _, exclusions, questions = settle(before, after, changes, marks, request.answers)

    renames = None
    if isinstance(table, DraftTable):
        plan = PreparationPlan.model_validate(
            {
                "mapping": {"value": "value", "group": "group"},
                "steps": [
                    {
                        "kind": "table_to_long",
                        "tableType": table.table_type,
                        "rowField": before.names[0] if before.row_names else None,
                        "blocks": [{"label": b[0], "columns": b} for b in before.blocks]
                        or [{"label": before.names[-1], "columns": [before.names[-1]]}],
                    },
                    *(step.model_dump(mode="json", by_alias=True) for step in table.steps),
                ],
            }
        )
        # What the columns are called now is not known before the user has read the labels.
        names = {} if unread else new_names(before, after, changes)
        steps = renamed_plan(plan, before, names).steps[1:]
        renames = Renames(plan, names)
    answer = grid_answer(new_rows, placed, steps, renames, chart_table=chart_table)
    result = None
    if not questions and not changes.nothing and not unread:
        result = grid_result(project_id, request, table, new, answer, renames)
    return {
        "first": False,
        "same": changes.nothing,
        "changes": describe(before, after, changes, marks),
        "exclusions": exclusions,
        "questions": questions,
        "data": named_data(lambda: read_draft_table(table, project_id)[0])
        if isinstance(table, DraftTable) and request.spec is None
        else None,
        "result": result,
        "next": answer,
    }


def grid_answer(
    rows: list[list[str]], marks: Marks, steps: Any, renames: Renames | None, *, chart_table: bool
) -> dict[str, Any]:
    """What takes the place of the grid's cells, exclusions and steps."""
    cells = [(row + 1, column, reason) for (row, column), reason in sorted(marks.items())]
    return {
        "cells": rows,
        "excluded": []
        if chart_table
        else [{"row": row, "column": column, "reason": why} for row, column, why in cells],
        "struck": [[row, column] for row, column, _ in cells] if chart_table else [],
        "steps": [step.model_dump(mode="json", by_alias=True) for step in steps],
        "groups": {old: new for old, new in renames.groups.items() if old != new}
        if renames
        else {},
    }


def grid_result(
    project_id: str,
    request: WorkbookRequest,
    old: TableRequest,
    new: TableRequest,
    answer: dict[str, Any],
    renames: Renames | None,
) -> dict[str, Any] | None:
    if old.table_type == "contingency":

        def counts(cells: list[list[str]], struck: list[list[int]]) -> Any:
            chart = CountChartRequest(cells=cells, struck=struck)
            table = counted(chart)
            # The chart offers Fisher's test for a 2 x 2 table only, and draws another with the
            # chi-square: each side is tested as its chart will be.
            if len(table["groups"]) == len(table["outcomes"]) == 2:
                chart = chart.model_copy(update={"method": request.count_method})
            return count_facts(count_chart(chart)["analysis"], table)

        return compared(
            lambda: counts(old.cells, old.struck),
            lambda: counts(answer["cells"], answer["struck"]),
        )
    if old.table_type == "survival":

        def curves(cells: list[list[str]], struck: list[list[int]]) -> Any:
            return survival_facts(
                survival_chart(
                    SurvivalChartRequest(table_type="survival", cells=cells, struck=struck)
                )
            )

        return compared(
            lambda: curves(old.cells, old.struck),
            lambda: curves(answer["cells"], answer["struck"]),
        )
    spec = request.spec
    if renames is None or not isinstance(old, DraftTable):
        return None
    after = DraftTable.model_validate(
        new.model_dump(mode="json", by_alias=True)
        | {"excluded": answer["excluded"], "steps": answer["steps"]}
    )

    if spec is None:
        return readable(lambda: read_draft_table(after, project_id))

    def drawn_before() -> Any:
        return drawn(read_draft_table(old, project_id)[0], lambda _: spec)

    def drawn_after() -> Any:
        prepared = read_draft_table(after, project_id)[0]
        return drawn(prepared, lambda data: renamed_spec(spec, renames, data))

    return compared(drawn_before, drawn_after, renames)


def named_data(read: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    """What the settings of a chart can name in the data as they are now, to ask for its result."""
    prepared, _ = facts_of(read)
    return prepared and {"mapping": prepared["plan"]["mapping"], **listed_labels(prepared)}


def drawn(prepared: dict[str, Any], spec: Callable[[dict[str, Any]], ScientificChartSpec]) -> Any:
    return result_facts(compute_chart(prepared, new_chart_spec(prepared, spec(prepared))))


def compare_files(
    store: ResearchStore,
    project_id: str,
    request: WorkbookRequest,
    version: NewVersion,
    files: list[tuple[str, bytes]],
) -> dict[str, Any]:
    plan = request.plan
    assert plan is not None
    new_raw = parse_sources(project_id, [(version.name, version.text)])
    if files:
        raw = parse_sources(project_id, files)
    elif request.revision_id is None or not plan.mapping.value:
        # No files were chosen here yet; what is applied may be the table.
        plan = plan.model_copy(update={"exclusions": [], "workbook": version.origin})
        return nothing_before(files_answer(version, plan, {}))
    else:
        store.require_head(project_id, request.revision_id)
        raw = store.read_raw(project_id, request.revision_id)
    before = source_table(raw, plan)
    # The roles of the new columns are not known yet, and only the old ones are asked for.
    after = source_table(new_raw, PreparationPlan(mapping=plan.mapping))
    reasons = {item.observation_id: item.reason for item in plan.exclusions}
    ids = measured_cells(raw, plan, before) if reasons else {}
    marks = {ids[key]: reason for key, reason in reasons.items() if key in ids}
    changes = compare_tables(before, after)
    placed, chosen, exclusions, questions = settle(before, after, changes, marks, request.answers)

    names = new_names(before, after, changes)
    renames = Renames(plan, names)
    mapped = renamed_plan(plan.model_copy(update={"exclusions": []}), before, names)
    mapped.workbook = version.origin
    if placed:
        cells = {at: key for key, at in measured_cells(new_raw, mapped, after).items()}
        lost = [at for at in placed if at not in cells]
        for at in lost:
            exclusions["placed" if at in chosen else "kept"] -= 1
        exclusions["gone"]["total"] += len(lost)
        exclusions["gone"]["items"] += [
            cell_view(after, at) | {"reason": placed[at]} for at in lost[:LISTED]
        ]
        mapped.exclusions = [
            ExclusionDecision(observation_id=cells[at], reason=reason)
            for at, reason in sorted(placed.items())
            if at in cells
        ]
    spec = request.spec
    result = None
    unread = labels_in_files(new_raw, plan.data_rows)
    if questions or changes.nothing or not plan.mapping.value or unread:
        pass
    elif spec is None:
        result = readable(lambda: prepare(new_raw, mapped))
    else:
        result = compared(
            lambda: drawn(prepare(raw, plan), lambda _: spec),
            lambda: drawn(prepare(new_raw, mapped), lambda data: renamed_spec(spec, renames, data)),
            renames,
        )
    return {
        "first": False,
        "same": changes.nothing,
        "changes": describe(before, after, changes, marks),
        "exclusions": exclusions,
        "questions": questions,
        "data": named_data(lambda: prepare(raw, plan))
        if spec is None and plan.mapping.value
        else None,
        "result": result,
        "next": files_answer(version, mapped, renames.groups),
    }


def files_answer(
    version: NewVersion, plan: PreparationPlan, groups: dict[str, str]
) -> dict[str, Any]:
    """What takes the place of the files and their plan."""
    return {
        "name": version.name,
        "text": version.text.decode("utf-8-sig"),
        "plan": plan.model_dump(mode="json", by_alias=True),
        "groups": {old: new for old, new in groups.items() if old != new},
    }
