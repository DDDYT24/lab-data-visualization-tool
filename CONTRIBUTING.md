# Contributing

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

This guide is for people who want to change the source code, the documents or the tests of LabViz.
If you only use LabViz, the README in the root folder and the local deployment documents in
`V2.0/docs/` are all you need.

Where the project status lives: the maintainer keeps the to-do list (`V2.0/TODO.md`) and the version
plans (`V2.0/V<version>_PLAN.md`) locally. They are listed in `.gitignore` and do not enter the
repository. What each version delivered is recorded in [`VERSION_BASELINE.md`](VERSION_BASELINE.md).
Documents in the repository describe stable contracts, user operations or historical evidence; they
hold no to-do lists.

## Development environment

- Python 3.12 or 3.13
- Node.js 22.22.2 or later
- A modern browser
- Docker, only for the PostgreSQL/MinIO integration tests

Run the start script in the root folder first, or install the dependencies of
`V2.0/api/requirements-dev.txt` and `V2.0/web/package-lock.json` yourself.

## Verification before a commit

Web:

```powershell
Set-Location .\V2.0\web
$env:NEXT_TELEMETRY_DISABLED = "1"
npm ci
npm run verify
npm run test:e2e
```

API:

```powershell
Set-Location .\V2.0\api
python -m pip install -r requirements-dev.lock.txt
ruff check labviz_api tests migrations scripts
ruff format --check labviz_api tests migrations scripts
mypy labviz_api tests migrations scripts
python -m pytest
```

On Windows the source data recovery test (`tests/test_v23_phase6_recovery.py`) calls
`V2.0/api/.venv/Scripts/python.exe`, so install the dependencies into that virtual environment
(create it with `python -m venv .venv`, then install and run with it).

Tests that need PostgreSQL or MinIO require the test services started as `V2.0/api/README.md`
describes, and their temporary volumes removed afterwards. Do not commit `.labviz/`, `outputs/`,
test results, real experimental data or keys.

The installer ships Python 3.13, and the CI job `v2-windows` runs the API and desktop tests on
Windows with 3.13. The desktop tests run in the root folder of the repository (Python 3.12 or 3.13):

```powershell
python -m unittest discover -s desktop/tests -p "test_*.py"
```

Dependency audit (the CI job `frontend` runs it too; it needs a network connection and passes only
findings that have been reviewed):

```powershell
python -m unittest discover -s .github/scripts -p "test_*.py"
python .github/scripts/npm_audit_gate.py
```

## Adding a chart kind, a summary method or a refusal code

The engine in `V2.0/api/labviz_api/engine/` only calculates and registers. It imports no routes, no
storage and no drawing code (`tests/test_architecture_boundaries.py` checks this).

- **Research chart kind:** add one entry module in `engine/layers/` and list it in the `__init__.py`
  of that folder. The entry holds the name in English and Chinese, the spec fields that apply, the
  calculation and the function that plans the drawing. A plan may use only marks that RenderPlan
  already has; a new mark changes the contract and is reviewed on its own. No other file may name
  the kind (`tests/test_capabilities.py` checks this). Add parity fixtures and answer key tests with
  it. If the kind needs a new spec field, change `ScientificChartSpec` and the controls of the chart
  workspace as well.
- **Summary method:** add an entry in `engine/stats/` and list it in the `__init__.py` of that folder.
- **Any change to how a number is computed:** say it in `docs/STATISTICS.md` and
  `docs/STATISTICS.zh-CN.md`, with the source of its answer key.
- **Refusal code:** list it in `labviz_api/refusals.py` and name the values its text needs in
  `PARAMS`; add one text each to `refusals` in `V2.0/web/src/messages/zh.json` and `en.json`. A test
  fails while one of them is missing. The import, cleaning, fits and export of a single file raise
  `ProcessingError(message, code, value=…)` under the same rules; where one code has several causes,
  `reason` picks the sentence.
- **Numbers that go through exp, log, pow or SciPy:** round them where they are computed with
  `canonical` from `engine/precision.py`, so that every processor gives the same hash. The data
  themselves are not rounded, nor are drawing positions such as the start of a log axis or the place
  of an annotation.

Afterwards generate the contracts again in `V2.0/api` and run the verification above. With `--check`
the scripts only compare and write nothing:

```powershell
python -m scripts.export_capabilities
python -m scripts.export_render_plan_schema
```

## Research tables (pasted or typed)

- **Defaults:** choose “Table” under “Data” in the research workspace. The types are column, grouped
  and XY tables (measurement tables), and counts and survival tables. The replicate columns of a
  measurement table are separate experimental units by default, and so is the unit of analysis.
- **Pasting:** Ctrl+V in the grid writes from the selected cell and adds rows and columns as needed.
  A paste over an untouched template replaces the whole template (from A1). A paste of several cells
  and “Clear table” can be undone.
- **Reading:** for the preview the cells of the grid go to the API
  (`POST /api/v1/projects/{id}/research/table`). It returns canonical headers for the table type (a
  blank header, or one that repeats the group to its left, continues that group: `WT`, `WT (2)`) and
  the preparation plan that reads the table (step `table_to_long`); steps the user adds come after
  it. A table has no pair key and no time column, so table mode offers no pairing. Line breaks
  inside a cell become spaces.
- **Saving:** the table goes through the usual preview and apply as `pasted-table.tsv`, and the batch
  label is written into every observation. Once applied it is frozen in the dataset version like a
  file; when the project is opened again, `GET .../research/table` gives the table back to the grid.
  Undo, redo and discarding a draft take the grid back to the table of that revision. Exclusions stay
  only while neither the cells nor the table type change; otherwise the preview removes them and says so.
- **Counts and survival tables:** they too go through preview and apply and are stored as a research
  revision. In the `source` that `POST .../research/table` returns, the preparation plan has a single
  `chart_table` step that records the table type, the headers and the replicate setting; the cells
  are stored in the dataset by position (`column_1`, `column_2`, …). Such a revision yields no
  measurement observations, and `chart_table` cannot be combined with other preparation steps,
  exclusions or pairing. On reopening, `GET .../research/table` rebuilds the grid from the headers in
  the plan and the cells in the dataset. Discarding a draft with unsaved changes asks first.
- **Failures:** if the headers cannot be read, the grid keeps its content and shows the reason. If a
  cell is not a number, the refusal names the row and the column; the row is the number shown at the
  left of the grid (the header is row 1).
- **Verification:** run `python -m pytest tests/test_research_tables.py` in `V2.0/api` and
  `npx vitest run src/features/workspace/research-workspace.test.tsx table-charts` in `V2.0/web`. The live
  end-to-end specs are `e2e/live-research-tables.spec.ts` and `e2e/live-research-statistics.spec.ts`
  (CI job `live-charts`). After changing the preparation plan, the research contract or a refusal
  code, generate again in `V2.0/api`:

```powershell
python -m scripts.export_preparation_schema
python -m scripts.export_research_schema
python -m scripts.export_capabilities
```

## Accepting a desktop candidate

Build and freeze the candidate as `desktop/README.md` describes, then run the drivers below from the
root folder of the same checkout. `<candidate>` is the folder that holds `bundle/` and `build/`; it
must lie under `outputs/desktop-d06` of that checkout and have a short name. Use a new `<label>` each
time; only `installer` reuses the label of the `session` that passed. The Python that runs the
drivers needs `psutil`; `V2.0/web` needs its dependencies and the Chromium of Playwright. After a
failure, run again with a new label. No native window is opened, and these runs do not replace the
acceptance of the native window.

```powershell
python -B -X utf8 desktop/scripts/release_acceptance.py session --candidate <candidate> --label <label>
# a session that passes writes <candidate>/background-evidence.json; pass it with --evidence when compiling the installer
python -B -X utf8 desktop/scripts/release_acceptance.py installer --candidate <candidate> --label <label>
python -B -X utf8 desktop/scripts/release_acceptance.py large --candidate <candidate> --label <another label>
python -B -X utf8 desktop/scripts/release_upgrade.py --old-build <old candidate>/build --new-build <candidate>/build --old-package <old package id> --old-setup-sha <SHA-256 of the old setup> --output <new folder>
```

## Conventions for code and documents

- Documents for users use product names, feature names and public deployment instructions.
- Public documents, screenshots, test data and commit messages do not contain local editing tools,
  personal paths, internal session information, access tokens or service addresses that are not public.
- No file content or path, commit message, commit author, branch name, pull request title or body
  names a code generation tool or a chat assistant, and no such tool is credited as a co-author. The
  list of restricted terms is not in the repository: CI (`.github/workflows/public-text.yml`) reads
  it from the repository secret `RESTRICTED_TERMS`, and locally it is read from
  `.git/info/restricted-terms`, one term a line; ask the repository owner for it. After
  `pre-commit install` has run once, every commit is checked by
  `.github/scripts/check_public_text.py`: the staged changes, the commit message and the branch name.
  A match reports only its position and the number of the term.
- A new feature states its default behaviour, where data are saved, how it fails and the command
  that verifies it.
- Keep the path of local deployment simple; mark remote databases, object storage and multi-host
  setups clearly as extensions for maintainers.
- Keep the regression tests of real compatibility problems, and do not loosen an assertion to get
  past a failure.
