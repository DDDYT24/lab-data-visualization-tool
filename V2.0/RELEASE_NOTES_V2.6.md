# LabViz V2.6.0

**V2.6.0 was never released on its own.** What is described here came out with V2.7.0. To install it, to go back to V2.5.0 and for the current known issues, read the [V2.7 notes](RELEASE_NOTES_V2.7.md); this page is kept for its details.

V2.6 is about three costs that V2.5 left: bringing past work in, doing a figure again on new data, and changing a figure through forms. Prism tables and Excel sheets open directly, a template redoes a figure and shows what changed, and the parts of a figure are moved on the figure. Every number is still computed on the server, stored with the chart that shows it, and traces back to source rows.

No researcher outside the project has tried V2.6. Its scope was frozen without one (see Known issues).

## What is new since V2.5.0

**Coming in.**
- Prism `.pzfx` files: column, grouped, XY, survival and contingency tables of plain values open in the table grid. A file with several tables asks which one. Values struck out in Prism are shown struck out; in column, grouped and XY tables they are excluded from the analysis. In those tables each value records its Prism table and cell, until the table is edited.
- LabViz asks what side-by-side replicates mean (experimental units, technical repeats, or one unit measured in every row), because the file does not say.
- Excel workbooks (`.xlsx`, `.xlsm`) in the research workspace and in templates. A workbook with several sheets asks which one. A formula without a saved value is refused with its cell, not read as blank. Hidden sheets are left out. No macro is run.

**Statistics.**
- Repeated measures with missing readings are analysed with a mixed model: a random intercept per unit, REML and Kenward-Roger degrees of freedom. The result says that it was used instead of the ANOVA. It can also be chosen for complete data. Seven cases agree with R (F to 1e-6, degrees of freedom to 1e-7, p to 1e-5, relative).
- Comparisons between the levels of a repeated factor, all pairs or each against the first.
- Levels are ordered naturally ("Day 7" before "Day 14") or as you choose. Charts saved by V2.5 keep their order.
- Games-Howell comparisons are computed about four times faster.
- The method notes state where Prism differs in the Spearman p, quartiles, the adjustment after Dunn's test and the Kaplan-Meier interval, from GraphPad's own guide. Prism itself was not run.

**Doing it again.**
- Templates take figures of up to six panels, in a grid or a mosaic, with layers and every kind of annotation, and the places of moved parts. Each source table is replaced by one file.
- After applying a template, a view lists what changed against the saved figure: n, estimates and p-values. A changed method or unit of analysis is named as such, and its estimates are not compared.
- Templates saved by V2.5 apply as before. V2.5 cannot import a template file saved by V2.6.
- A reproduction bundle holds one figure with its data, settings and results. Someone with Python and the V2.6.0 source can compute it again and is told that the results are the same, or which ones differ. The bundle contains your raw data, and says so before it is saved.

**Editing on the figure.**
- The composed figure is drawn as you edit it. Click a part to open its setting.
- Drag legends, notes, reference lines, ranges, brackets and panel edges, or nudge them with the arrow keys. In exported PNG, TIFF, SVG and PDF files the parts are within 0.5 mm of where they were dropped.
- Measured on the development machine, a drop shows the new figure in at most 0.55 s for a six-panel figure of 40 rows and 2.8 s for six panels of 100,000 rows each. The first drawing takes longer, up to 3.9 s.
- Edits in the table grid, the chart settings and the figure editor can be undone and redone with buttons or the keyboard, 50 steps back, and saving a chart or a figure keeps the steps. Applying a table makes a new data revision: the steps start again from there, and the revision itself can be undone.

**Charts and figures.**
- A "+ / −" table of conditions under the axis of bar, box, strip and violin charts.
- The fit parameter table can go below the panel or be left out.
- Count charts can be placed on a figure, and count and survival charts have the check before export.
- Chinese labels are drawn at the Regular weight, so exports that contain Chinese text differ from those of V2.5.
- The y axis is titled with the measurement column when no unit is given.
- Chart titles, legends and results are easier to read in dark mode and on narrow windows.

## Data and the way back

The data epoch stays 4 and there is no data migration. Installing over V2.5.0 keeps the V2.5.0 program and a snapshot of your data taken just before the upgrade. To go back, exit LabViz and run this in PowerShell:

```powershell
$root = "$env:LOCALAPPDATA\Programs\LabVizDesktopPreview"
$id = (Get-Content "$root\current-candidate.json" | ConvertFrom-Json).packageId
$v = "$root\versions\$($id.Substring(0, 24))"
& "$v\app\runtime\python\python.exe" -B -X utf8 "$v\runtime\installation.py" rollback --install-root $root --profile-base "$env:LOCALAPPDATA\LabVizDesktopPreview" --payload "$v\app"
```

When it worked, it prints one line that contains `"activated": true` and `"explicitRollback": true`. Any other result means V2.5.0 did not become active; keep the output when you report it. Work saved in V2.6 is kept beside the restored data in a folder whose name starts with `data.retained-`.

Use this command rather than installing V2.5.0 over V2.6.0. V2.5.0 does not know the new settings. One chart or figure that uses them, or one template saved by V2.6.0, keeps it from listing any of that kind in the project, and an unsaved figure left open in V2.6.0 makes its Figures view fail. Nothing is changed or lost: V2.6.0 opens it all again.

## Install

Download the setup file and `SHA256SUMS.txt` from the release, check the SHA-256, and run the setup file. The installer is **not code-signed**, so Windows SmartScreen warns before it runs; keep Windows security controls enabled. It installs over V2.5.0 in place, bundles Python, Node.js, the scientific libraries and fonts, and uses the Microsoft Edge WebView2 runtime. Uninstalling keeps your data.

## Known issues

- The installer is unsigned.
- No researcher outside the project has tried V2.6, V2.5 or V2.4.
- Prism: no file saved by Prism 9 to 11 was available. The import was checked with files written by R `pzfx`, samples from older Prism versions, and hand-written files. `.prism` files, nested tables and other table types are refused with a message. In survival and contingency tables, struck values are marked but still used, and a notice says so.
- A template cannot be filled from a `.pzfx` file yet. Open the file as a table, or save the new data as Excel, CSV or TSV.
- Excel: only the first row of a merged cell carries its value, and rows hidden in Excel are read as data. Column names must be in row 1.
- The name and hash recorded for an Excel source are those of the table read from the sheet, not of the workbook file.
- A reproduction bundle needs the same version of the source as the one that saved it.
- A figure saved by an earlier version gets its TIFF in the current layout, which can differ from its stored PNG, SVG and PDF. Save the figure again before exporting TIFF.
- "Save table" for a counts or survival table replaces the project's current data revision, so charts of the earlier measurement table are unavailable until you undo. It asks first.
- Groups are drawn in alphabetical order. The order can be chosen for the levels of the second factor only.
- With a condition table, rows without a group must be left out or given one. Long condition names can reach into the neighbouring panel at 89 mm with two columns.
- Survival charts cannot be placed on a figure. Templates refuse figures with count charts.
- More than six outcomes in a count chart repeat colours. Several count panels in a very low row are squeezed; the check before export warns about text outside the page or overlapping.
- Three fitted panels side by side at 183 mm with their parameter tables below overlap; the check warns.
- Titles are cut on canvases about 40 mm high, and the check does not report it.
- A legend that explains significance stars can be wider than a narrow panel and cover the plot.
- More than about 12,000 exclusions in one table are refused with a message in English only.
- The pooled EC50 comparison can refuse when one experiment has an incomplete curve, and it rejects too often when experiments differ in EC50 among themselves (see the [V2.5 notes](RELEASE_NOTES_V2.5.md)).
- Fisher's exact test has size limits: a total count of 1,024 for 2 × 2 tables and 7 for larger ones. The chart request has no Yates correction choice.
- Games-Howell with 20 groups takes about 7 s on the development machine.
- Not in this release: horizontal charts, insets, broken axes, image panels, compact letter display, raincloud and estimation plots, Dunnett T3, formulas in cells.
- picomatch has a published advisory with no fixed release. It reaches only an unused part of one production package and development tools that are not shipped; see the [dependency review](docs/DEPENDENCY_SECURITY_REVIEW.md).
- Not done: a keyboard-only pass of every older screen, a physically disconnected workflow and a full screen-reader pass.
- Native macOS and Linux installers and hosted collaboration are outside this release.
