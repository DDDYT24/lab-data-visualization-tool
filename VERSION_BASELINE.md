# LabViz Version Baseline

- **Last reviewed:** 2026-12-29
- **Current release:** V2.9.0 Windows desktop release (dated on its GitHub release; single Windows profile; unsigned)
- **Previous release:** V2.8.0 Windows desktop release (2026-12-26)
- **Never released on its own:** V2.6.0; its content is part of V2.7.0
- **Future backlog and completion status:** kept by the maintainer outside this repository

V2.3.0 is the first desktop release: one window, native file dialogs, an embedded PDF preview and
one installer, carrying the research workspace, scientific charts, composed figures and frozen
research outputs of V2.3.0-rc.1 and rc.2. Clean-machine, offline, screen-reader and a full
keyboard pass remain unchecked. See the GitHub release for its verification record.

V2.4.0 makes one drawing plan the source of every chart (preview equals export), makes
research charts interactive, extends composed figures to six panels with axis controls,
annotations and layers, and exports PDF and SVG with real text and a choice of font. It raises
the data epoch to 3, which V2.3.0 refuses. See the [V2.4 notes](V2.0/RELEASE_NOTES_V2.4.md), and
the GitHub release for its verification record.

V2.5.0 takes a table of measurements to a submission figure with the statistics computed on
the server. Tables are pasted or typed into a grid (column, grouped, XY, survival and counts);
tests run per experimental unit and are checked against R; significance brackets are bound to
stored results; research XY charts carry nonlinear fits, EC50 comparison and area under the
curve; Kaplan-Meier, log-rank, Fisher and chi-square cover survival and counts; journal width
presets, TIFF, rich-text labels, a final-size preflight check, generated legend and methods
paragraphs and a Source Data workbook cover submission. It raises the data epoch to 4, which
V2.4.0 refuses. No researcher outside the project has tried V2.5. See the
[V2.5 notes](V2.0/RELEASE_NOTES_V2.5.md), and the GitHub release for its verification record.

V2.7.0 is about the first minutes and about trust. A pasted table, a file or an example opens in one
workspace with the table beside the figure; an edited cell redraws it, and every number leads back to
its cells. A linked Excel workbook is followed and never written to. Single charts can lie on their
side, survival charts go on figures, Dunnett intervals are exact, and numbers pasted from Excel keep
all their digits. The data epoch stays 4. No researcher outside the project has tried it. See the
[V2.7 notes](V2.0/RELEASE_NOTES_V2.7.md), and the GitHub release for its verification record.

V2.8.0 fits peaks: those of one curve and the baseline under them together, found in the data or placed
on the figure, checked against NIST reference data and R. Horizontal charts go on figures. The data epoch
stays 4. No researcher outside the project has tried it. See the [V2.8 notes](V2.0/RELEASE_NOTES_V2.8.md),
and the GitHub release for its verification record.

V2.9.0 takes tables as people have them: long tables, pairs, dates, a dose of 0, means with their errors, and
files from R and pandas. It suggests the first chart and draws histograms, heat maps and offset curves with
peaks. Saved work is copied once a day, a deleted project can be restored for 30 days, and a project can be
saved as one file. It raises the data epoch to 5, which V2.8.0 refuses. No researcher outside the project has
tried it. See the [V2.9 notes](V2.0/RELEASE_NOTES_V2.9.md), and the GitHub release for its verification record.

V2.6.0 was not released on its own; it came out with V2.7.0. It is about coming in, doing it again and editing in place. Prism `.pzfx` tables and Excel sheets
open in the research workspace; repeated measures with missing readings use a mixed model checked
against R; templates redo a figure on new data and list what changed; a reproduction bundle can be
computed again from the tagged source; legends, notes, brackets and panel edges are dragged on the
figure; edits can be undone step by step. The data epoch stays 4. No researcher outside the project has tried
it. See the [V2.6 notes](V2.0/RELEASE_NOTES_V2.6.md).

This file is a short version history, not a second backlog. It records what each
major version actually delivered and the boundary that version did not claim.

V2.2.0 is published for one ordinary Windows profile. The owner accepted the preceding
candidate's clean/offline/restart workflow; real two-account isolation is untested and not
claimed. Source/version freeze and exact final build verification are reconciled in the
[release notes](V2.0/RELEASE_NOTES_V2.2.md) and GitHub release assets. The installer is unsigned.
The [2026-10-07 P7 report](V2.0/docs/V2.2_P7_TEST_REPORT.md) retains the full preceding audit
and distinguishes owner testimony from agent-observed and final-artifact evidence.

## Version summary

| Version | Position | Main updates | Explicit boundary |
| --- | --- | --- | --- |
| **V1.0 / early baseline** | Initial Python tool; the repository has no formal `v1.0` tag | Streamlit interactive app and CLI; CSV-oriented cleaning, duplicate/missing-value handling, basic line/scatter/histogram charts, CSV output, tests, and GitHub Actions/Codecov setup | No Next.js website, FastAPI contract, project history workflow, structured 3D contract, or publication export pipeline |
| **V1.1** | Legacy local Streamlit release | Added bounded CSV/TSV/TXT/JSON/XLSX loading, data profiling, explicit cleaning choices, seven 2D/3D chart types, 200-row previews and large-plot sampling, SQLite plot history, CLI compatibility, PNG figure export, and Windows/macOS/Linux usage documentation | Still a single-process Streamlit/CLI application; the current website and FastAPI workflow were not part of V1.1 |
| **V2.0.0** | First supported Next.js + FastAPI local self-hosted release | Added the browser workflow `Import → Inspect → Clean → Chart → Export`, real API-backed upload/progress/preview/quality/cleaning flows, seven chart types, fitting and publication controls, PNG/SVG/PDF export, local history, email-code sessions, descriptions, read-only sharing, bilingual UI/docs, one-command launchers, local SQLite/object storage, and the PostgreSQL/S3-compatible/Worker production route | Ordinary use remains local; AWS, public DNS, paid mail, Docker, external databases, and public hosting are optional maintainer paths, not user prerequisites |
| **V2.1.0** | Structured 3D and research-workflow release | Added structured-grid/surface validation with explicit X/Y/Z roles, grid-aware quality findings and chart recommendations, browser/export parity for 3D surfaces, beginner guidance, ordinary/weighted fitting with Student-t and residual-bootstrap pointwise bands, residual diagnostics and limitations, minimum `Experiment`/`ExperimentRun` lineage, UTF-8 BOM handling, Unicode-safe downloads, migration-name reconciliation, and the local privacy/offline/backup documentation set | Prediction intervals, simultaneous bands, robust regression, multiplicity correction, desktop installers, team features, billing, and AWS Phase 6C/6D live acceptance remain deferred |
| **V2.1.1** | Historical security patch release | Updated Next.js, Sharp, Nanoid, Vitest and related dependencies; aligned API and website version metadata; preserved V2.1.0 behavior and local data paths | No new scientific workflow or data-format change; it does not claim a deployed cloud service |
| **V2.2.0** | Windows local release | Ready-to-run per-user installer; account-free SQLite/local-object history and figure gallery; seven synthetic examples; bilingual Help/About; themes/accessibility; prediction/Working–Hotelling bands and linear Huber; categorical/single-value chart defaults; histogram/axis content parity; WebKit navigation and production dependency patches | Single ordinary Windows profile; unsigned installer. Two-account ACL/loopback isolation is untested, authentic V2.1.1 installer upgrade/rollback is owner-waived, and preceding-candidate manual acceptance is owner testimony rather than independent final-hash proof. Exact commit/build/hash and fresh checks are in release assets. Cloud collaboration and native macOS/Linux packages remain deferred. |
| **V2.3.0** | Windows desktop release | Native desktop window with Open/Save dialogs, embedded PDF preview and one installer; close-and-continue checkpoints; research workspace with explicit sample, experimental-unit, group, time-point and pair mappings; grouped raw-point, paired-change and violin charts; figures of up to four panels; frozen research outputs; Alembic-managed local SQLite with Parquet dataset versions and data epoch 2 | Single ordinary Windows profile; unsigned installer. Full keyboard pass, export step at 200% zoom, restore through the data tools, upgrade from rc.2 with rollback, clean machine, disconnected workflow and screen reader unchecked. Native macOS/Linux and hosted collaboration deferred |
| **V2.4.0** | Windows desktop release | One server-side RenderPlan drawn by both the preview and the export for every chart kind; interactive research charts linked to source rows; exports draw every row and the full surface grid; FigureSpec v2 figures with up to six panels, grid or mosaic, log/symlog axes, manual domains and ticks, annotations and layered panels; TrueType fonts in PDF and text in SVG, a figure font choice, provenance off the figure by default; chart settings in Data/Method/Appearance tabs with appearance edits drawn without recomputation; data epoch 3 | V2.3.0 refuses profiles V2.4 has opened; the way back is the pre-upgrade backup. Unsigned. Full keyboard pass, clean machine, disconnected workflow and screen reader unchecked. Known issues are listed in the V2.4 notes |
| **V2.5.0** | Windows desktop release | Paste-and-type tables (column, grouped with a second factor, XY with replicates, survival, counts); statistics per experimental unit, computed on the server, stored with the chart and checked against R answer keys: one-sample, two-group, paired, one-way and Welch ANOVA with Tukey-Kramer, Dunnett and Games-Howell, Kruskal-Wallis with Dunn, two-way ANOVA, repeated measures with Greenhouse-Geisser, Pearson, Spearman, normalisation to control; bar, box and strip with points, summary intervals, significance brackets bound to stored results; research XY with nonlinear fits (four-parameter logistic, Michaelis-Menten, decay, growth), EC50 comparison and area under the curve; Kaplan-Meier with log-rank, Fisher and chi-square on counts; 89 and 183 mm presets, Okabe-Ito palette, rich-text labels, LZW TIFF, a final-size preflight check, generated zh/en legend and methods text, Source Data workbook; faster reopen at 100,000 rows and cancellable exports; data epoch 4 | V2.4.0 refuses profiles V2.5 has opened; the way back is the pre-upgrade backup. Unsigned. No researcher outside the project has tried V2.5; the first outside trial follows the release. Mixed models, image panels, horizontal charts and compact letters are not included. Checked by the maintainer: native and offline use, a Narrator pass of the V2.5 flows and a clean-machine install. Keyboard-only pass of older screens, disconnected workflow and a full screen-reader pass unchecked. Known issues are listed in the V2.5 notes |
| **V2.6.0** | Part of V2.7.0, no release of its own | Prism `.pzfx` tables (column, grouped and XY with struck values as exclusions, survival, contingency) and Excel sheets in the research workspace; mixed model for repeated measures with missing readings, comparisons between levels, natural or chosen level order; templates of up to six panels with one file per source table and a view of what changed; reproduction bundle and its command; figure drawn as it is edited, with parts dragged or nudged on it; undo and redo of edits in the table grid, chart settings and figure editor; "+ / −" condition table; Regular weight for Chinese labels; data epoch 4, unchanged | Unsigned. No researcher outside the project has tried V2.6, and no file saved by a recent Prism was available. `.prism` files, horizontal charts, insets, broken axes and image panels are not included. Known issues are listed in the V2.6 notes |
| **V2.7.0** | Windows desktop release | One home screen and one workspace for pasted tables, text files, Excel and Prism tables, with six examples; the figure redrawn as a cell is edited, chart types drawn from the user's own table, one undo history over table and chart; points, means, brackets and curves traced to their cells and back; a linked Excel workbook compared with the data after each save; bar, box, strip and violin charts lying on their side; survival charts on figures; exact Dunnett integration; the stored digits of numbers pasted from Excel; no p-value for EC50 without a full curve per experiment; drafts kept through forced exits; a guide and an account of the statistics in English and Chinese; a problem report without data; an update check on request; data epoch 4, unchanged | Unsigned. No researcher outside the project has tried V2.7. Clean Windows installation, two accounts, screen reader and OneDrive folders unchecked. Horizontal charts on figures, peaks, insets, broken axes and image panels are not included. Known issues are listed in the V2.7 notes |
| **V2.8.0** | Windows desktop release | Peaks of one curve: Gaussian, Lorentzian or pseudo-Voigt, fitted together with a level, straight or curved baseline, found automatically or placed on the figure, with centre, width, height, area, standard errors and share, on single charts, figures and in templates; bar, strip, box and violin charts lying on their side on figures; every reader of saved work refuses what a later version wrote by name; data epoch 4, unchanged | Unsigned. No researcher outside the project has tried V2.8. Clean Windows installation, two accounts, screen reader and OneDrive folders unchecked. Several curves in one peak chart, offset spectra, insets, broken axes and image panels are not included. Known issues are listed in the V2.8 notes |
| **V2.9.0** | Windows desktop release | One set of rules for files, pasted cells and workbooks: long tables, pairs in columns, row names, dates as X, words for no value, signs beside numbers; a dose of 0 beside a broken log axis; charts of given means with their errors; histograms, heat maps of means or correlations, offset curves with peaks; straight lines, polynomials, logarithmic and power fits with weights; a suggested first chart; packed storage with one owner of the schema; daily copies, deletion that can be undone for 30 days, a project as one file; exports in a process of their own | Data epoch 5; no return to V2.8.0 except from the snapshot taken before the upgrade; peaks point up only; installer unsigned |

## Release references

- V1.0 is represented by the early `Version-0`/initial implementation rather than a
  formal release tag.
- V1.1 is retained under [`V1.1/`](V1.1/) as the legacy Streamlit application.
- V2.0.0, V2.1.0, and V2.1.1 are the repository release tags.
- V2.2.0 is the Windows local release tag with an unsigned public installer; see its scoped acceptance record.
- V2.3.0 is the Windows desktop release tag; its verification record is in the GitHub release.
- User-facing installation instructions live in [`README.md`](README.md) and
  [`README.zh-CN.md`](README.zh-CN.md).
- Detailed release notes are [`V2.0/RELEASE_NOTES_V2.0.md`](V2.0/RELEASE_NOTES_V2.0.md),
  [`V2.0/RELEASE_NOTES_V2.1.md`](V2.0/RELEASE_NOTES_V2.1.md), [`V2.0/RELEASE_NOTES_V2.1.1.md`](V2.0/RELEASE_NOTES_V2.1.1.md), and
  [`V2.0/RELEASE_NOTES_V2.2.md`](V2.0/RELEASE_NOTES_V2.2.md), [`V2.0/RELEASE_NOTES_V2.3.md`](V2.0/RELEASE_NOTES_V2.3.md)
  (the V2.3 release candidates), [`V2.0/RELEASE_NOTES_V2.4.md`](V2.0/RELEASE_NOTES_V2.4.md),
  [`V2.0/RELEASE_NOTES_V2.5.md`](V2.0/RELEASE_NOTES_V2.5.md), [`V2.0/RELEASE_NOTES_V2.6.md`](V2.0/RELEASE_NOTES_V2.6.md)
  (part of V2.7.0), [`V2.0/RELEASE_NOTES_V2.7.md`](V2.0/RELEASE_NOTES_V2.7.md),
  [`V2.0/RELEASE_NOTES_V2.8.md`](V2.0/RELEASE_NOTES_V2.8.md) and [`V2.0/RELEASE_NOTES_V2.9.md`](V2.0/RELEASE_NOTES_V2.9.md).

## Maintenance rule

1. Future features, defects, compatibility issues, release gates, and deferred decisions
   are tracked in the maintainer's local backlog and version plan, not in this repository.
2. A task is not complete because an implementation note or an old report says so.
3. Update this file only when a released version changes the version baseline. Update
   `CHANGELOG.md` for the short public release note.
4. `PROJECT_PLAN.md` and `prd.md` describe architecture and product requirements;
   they do not own current completion status.
5. `PERSISTENCE_*`, `PHASE6*`, and runbook files are technical contracts or historical
   evidence. They must not hold a backlog.
6. Superseded planning drafts should be removed instead of copied into a new status file.

This file is the release-history authority.
