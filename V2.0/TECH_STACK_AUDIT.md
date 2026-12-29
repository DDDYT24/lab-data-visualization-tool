# V2.0 Technology Stack Audit

**Closed:** 2026-08-09

## Decision

The current direct dependencies are justified by implemented V2.0 behavior. Removing one would
either break a runtime path, a supported file/chart format, the persistence boundary, or a
verification gate. No Redis, Kafka, Celery, microservice framework, or duplicate state/chart
library is present.

## Frontend

- Next.js and React provide the website runtime; TypeScript is the compile-time contract gate.
- MUI Core, icons, Data Grid, and the MUI Next.js integration provide the application shell,
  controls, virtualized preview table, and App Router style cache. Emotion packages are the
  required MUI styling/SSR peers, including the server package used by the Next.js integration.
- ECharts, its React adapter, and ECharts GL provide the interactive 2D and optional 3D preview.
- TanStack Query owns remote state; Zustand owns only local workspace state. They are not
  competing stores.
- Zod validates every remote and persisted frontend contract; next-intl owns English/Chinese
  rendering.
- Playwright, Vitest, ESLint, axe-core, JSDOM, and type packages are verification-only tools.

## API

- FastAPI, Uvicorn, Pydantic, email-validator, and python-multipart provide the HTTP runtime,
  validated email models, and multipart upload/form parsing.
- pandas, NumPy, SciPy, Matplotlib, openpyxl, and PyArrow implement parsing, scientific analysis,
  publication export, XLSX support, and immutable Parquet datasets.
- SciPy's floor is 1.18.0 since V2.5 M4, the version the statistics answer keys were checked on
  against R 4.6.2 (Welch's ANOVA needs 1.16 and r×c `fisher_exact` 1.15); the locks already pinned
  1.18.0. The statistical methods take no other package: the two-way and repeated-measures ANOVA,
  the mixed model for repeated readings with gaps (REML, Kenward-Roger, V2.6), Dunn's test, the adjustments, the exact Wilcoxon and Spearman distributions and the Games-Howell
  intervals are written in `engine/stats/methods` on SciPy and NumPy (no statsmodels; R packages
  are answer keys only, never shipped).
- Pillow (MIT-CMU licence) reads and writes images for stored previews (`persistence/sqlite.py`,
  `research_preview.py`). It shipped before as a Matplotlib dependency and is declared directly
  since V2.5 M1. The locks have 13.0.0 since V2.7, for its security fixes.
- SQLAlchemy, Alembic, psycopg, and boto3 implement the selectable persistence boundary,
  migrations, PostgreSQL, and S3-compatible storage.
- pytest, Ruff, and MyPy are verification-only tools. `httpx2` remains intentional because the
  installed Starlette TestClient selects it.
- Python 3.12 runtime and development lock files are hash-pinned; range files remain the reviewed
  dependency inputs.

## API Layers

A module of `labviz_api` imports its own layer or a lower one, never a higher one, and no module
imports itself through others. Imports inside functions count; those under `TYPE_CHECKING` do not.

| Layer, lowest first | Holds |
| --- | --- |
| base | settings, refusals, cancellation and other tools that know nothing of charts or projects |
| contracts | request models, project files, the render contract, colours |
| engine | statistics, fits and the registry of chart kinds |
| compute | preparation, tables, analysis, FigureSpec, RenderPlan and its axes and notes |
| render | Matplotlib drawing, fonts, TIFF and SVG output, preflight of the drawn figure |
| storage | databases, stored objects, Parquet, local schema and migrations |
| services | figures, reuse, outputs and reproduction, sign-in, maintenance workers |
| entry | HTTP routes, the application and the programs that are started |

- The first four layers import no web, database or drawing library, so a number never depends on
  how it is served, stored or drawn.
- The map is data in `api/tests/test_layers.py`, and the test enforces it: a new module is added
  there. The few imports that still break the rule are listed there with their reason. That list
  only gets shorter: the test also fails when a listed import is gone.
- What two layers share moves down into the lower one. Folders do not follow the layers, because
  packaging and desktop scripts name the present paths.

## Web Layers

A file of `web/src` imports its own layer or a lower one, never a higher one, and no file imports
itself through others. Imports of types and imports in tests count too.

| Layer, lowest first | Holds |
| --- | --- |
| messages | texts in both languages |
| domain | what projects, tables, charts and figures are, and the shapes the API answers with |
| lib | calls to the API, the state of the open project, tools without a look of their own |
| theme | the MUI theme |
| components | what more than one feature shows |
| features | the screens, one folder each |
| app | the routes |

- One feature does not import another. `features/workspace` is the screen of a project and holds its
  subjects together: `table`, `chart`, `figure-board`, `reuse` and `classic`, the older flow from a
  file to an export. A subject imports neither another one nor the screen; what several of them use
  stands in `shared`.
- The map is data in `web/src/layers.test.ts`, and the test enforces it: a new folder is added there.
  An import that still breaks the rule is listed there with its reason, and that list only gets shorter.

## Architecture Boundaries

- SQLite is the default local/reference repository and a candidate for the deferred desktop
  mode. It is not the production website system of record.
- The production website data route is PostgreSQL metadata plus S3-compatible objects and
  immutable Parquet versions. Exactly one persistence backend is selected; there is no runtime
  dual-write.
- ProjectSpec v1 is generated from Pydantic into committed JSON Schema and consumed by Zod with
  shared valid/invalid fixtures.
- ECharts preview and Matplotlib export share `contracts/chart-render-v1.json` for palette, line,
  grid, and confidence-band semantics. Pixel equality is not promised across SVG/canvas and
  Matplotlib; data, labels, series assignment, grayscale precedence, and styling intent are.
- A project travels as one `.labviz` file (`project_file.py`, since V2.9.5): a ZIP with the tables,
  the preparation steps with their undo and redo, and the settings of charts, figures and
  templates. Opening one computes and draws everything again and only compares the stored results,
  so nothing drawn or computed elsewhere enters the store. The file is untrusted input: read in
  memory within measured limits, exactly the entries its manifest calls for, each recipe by a
  strict model. Not taken: a copy of the database rows and stored objects, which would tie the
  file to one schema and carry foreign numbers into the store unseen.
- The files of a saved figure, every research TIFF and the workbook of an output package are made in
  one child process of the API
  (`export_process.py`, standard `multiprocessing`, since V2.9.5), because Matplotlib and an edit
  otherwise wait for each other's Python. The child gets plain data and returns bytes: it opens no
  store and decides nothing. It is ended by a cancel, after five minutes without work and with the
  API. Not taken: a queue product (one user, one computer), `ProcessPoolExecutor` (Python 3.12 has
  no public way to end its worker) and `multiprocessing.Pool` (it waits for ever for a worker
  that died).
- PostgreSQL leases remain the worker/queue mechanism. Redis, Kafka, and Celery stay deferred
  until measured load demonstrates a need.

## Revisit Rule

Add or replace a dependency only for an implemented requirement, record the boundary change,
regenerate the relevant lock file, and run the complete API/frontend gates.
