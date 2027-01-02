"""Projects that start from a table instead of an imported file: pasted, empty, or an example.

Such a project holds no preview, quality report or quick plot. Its table is an ordinary research
revision, and the charts and figures of an example are saved by the functions the browser's own
requests use, so they take the defaults of a new chart. `example_projects.json` names only what
an example is about.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from .engine.text import Text
from .figure_spec import FigureSpec
from .models import ExampleProject
from .refusals import PreparationError
from .research_charts import ScientificChartSpec
from .research_contract import ResearchModel
from .research_figure_store import save_source
from .research_new_chart import save_new_chart
from .research_preparation import PreparationPlan, parse_sources, prepare
from .research_store import ResearchStore
from .research_tables import TableRequest, read_pasted, saved_table
from .saved_work import recipe
from .table_charts import TABLE_CHARTS
from .table_rules import PASTED_NAME, ROW_HEADERS

EXAMPLES_PATH = Path(__file__).with_name("example_projects.json")
Locale = Literal["en", "zh"]
UNTITLED = Text("Untitled table", "未命名表格")
#: How long a title made of the names in a table can get.
TITLE_LETTERS = 48
#: Where the project list shows the name of an imported file.
TABLE_SOURCE = Text("Table entered in LabViz", "在 LabViz 中录入的表格")
#: Also the batch of an example's table, so its exports say it too.
EXAMPLE_SOURCE = Text("Synthetic example data", "合成示例数据")


class NewTableProject(ResearchModel):
    title: str = Field(default="", max_length=200)
    locale: Locale = "en"
    #: None starts with an empty table.
    table: TableRequest | None = None
    #: The file that the new project opens, named where the project list shows an imported one.
    file_name: str | None = Field(default=None, max_length=255)
    batch_label: Annotated[str, Field(max_length=128)] | None = None


class NewExampleProject(ResearchModel):
    locale: Locale = "en"


def table_source(read: dict[str, Any]) -> dict[str, Any]:
    """What `read_pasted` gives to save: a chart table has its own entry beside its numbers."""
    source: dict[str, Any] = read.get("source") or read["table"]
    return source


def titled(headers: Iterable[str]) -> str:
    """A title from the names above a table's columns, each once, as many as fit in it."""
    names = [name for name in dict.fromkeys(" ".join(name.split()) for name in headers) if name]
    title = ""
    for name in names:
        longer = f"{title}, {name}" if title else name[:TITLE_LETTERS]
        if len(longer) > TITLE_LETTERS:
            return f"{title} …"
        title = longer
    return title


def title_of(headers: list[str], table_type: str) -> str:
    """The same of a table as it is kept. A name that stands for an empty corner was not given."""
    first, *others = headers
    unnamed = first == ROW_HEADERS.get(table_type)
    return titled(others if unnamed else [first, *others])


def saved_title(store: ResearchStore, project_id: str, title: str) -> str | None:
    """What a project that still has no name of its own is called after its first table."""
    revision = store.head(project_id)
    if title not in UNTITLED or revision is None:
        return None
    sources = [source["name"] for source in store.dataset(project_id, revision)["sources"]]
    if sources != [PASTED_NAME]:
        return Path(sources[0]).stem[:200] or None
    table = saved_table(
        store.read_raw(project_id, revision),
        recipe(store.read_revision(project_id, revision)["plan_json"]),
    )
    return title_of(table["cells"][0], table["tableType"]) or None if table else None


def save_table(
    store: ResearchStore,
    project_id: str,
    source: dict[str, Any],
    batch: str | None,
    expected: str | None = None,
) -> str:
    """Prepare and apply a read table: the research preview and apply in one step."""
    raw = parse_sources(project_id, [(source["name"], source["text"].encode())], batch=batch)
    prepared = prepare(raw, PreparationPlan.model_validate_json(json.dumps(source["plan"])))
    return store.save(project_id, expected, raw, prepared)


@cache
def _examples() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    return document


def _worded(value: Any, locale: Locale) -> Any:
    """The value with each {"en", "zh"} pair replaced by its text in the language."""
    if isinstance(value, dict):
        if value.keys() == {"en", "zh"}:
            return value[locale]
        return {key: _worded(item, locale) for key, item in value.items()}
    return [_worded(item, locale) for item in value] if isinstance(value, list) else value


def list_examples() -> list[ExampleProject]:
    return [
        ExampleProject(slug=slug, title=example["title"], view=example["view"])
        for slug, example in _examples()["examples"].items()
    ]


def example_title(slug: str, locale: Locale) -> str:
    example = _examples()["examples"].get(slug)
    if example is None:
        raise PreparationError("example-not-found", "This example does not exist.")
    return str(example["title"][locale])


def build_example(
    store: ResearchStore,
    project_id: str,
    slug: str,
    locale: Locale,
    evict_scene: Callable[[], None],
    progress: Callable[[float], None],
    execution: AbstractContextManager[Any],
) -> FigureSpec | None:
    """Fill a new project: the example's tables, one revision each, and its charts.

    Tells `progress` the percentage of its charts that are drawn, and returns the example's
    figure, which the figure queue draws like a saved one. Holds `execution` for each chart anew.
    """
    document = _worded(_examples(), locale)
    example = document["examples"][slug]
    saved: dict[str, str] = {}
    revision = head = table_name = None
    for drawn, name in enumerate(example["charts"]):
        progress(100 * drawn / len(example["charts"]))
        with execution:
            chart = document["charts"][name]
            cells = document["tables"][chart["table"]]["cells"]
            if chart["table"] != table_name:
                table_name = chart["table"]
                request = TableRequest.model_validate(document["tables"][table_name])
                source = table_source(read_pasted(request, project_id))
                revision = save_table(
                    store, project_id, source, getattr(EXAMPLE_SOURCE, locale), head
                )
                # A counts or survival table stays beside the measurements and is not current.
                current = store.current(project_id, prepared_only=True)
                head = current["id"] if current else None
            assert revision is not None
            table = next((table for table in TABLE_CHARTS if table.recipe in chart), None)
            if table:
                asked = table.request(cells=cells, locale=locale, **chart[table.recipe])
                saved[name] = save_source(store, project_id, table.capture(asked.new()))
            else:
                spec = ScientificChartSpec.model_validate({"locale": locale, **chart["spec"]})
                view, *_ = save_new_chart(store, project_id, revision, spec, evict_scene)
                saved[name] = view["id"]
    figure = example.get("figure")
    if figure is None:
        return None
    panels = [
        {
            "id": label,
            "label": label,
            "title": title,
            "layers": [{"kind": "chart", "chartId": saved[name]}],
        }
        for label, (name, title) in zip("ABCDEF", figure["panels"].items(), strict=False)
    ]
    return FigureSpec.model_validate({**figure["spec"], "panels": panels})
