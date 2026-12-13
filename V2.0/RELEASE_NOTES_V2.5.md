# LabViz V2.5.0

The Windows desktop release of V2.5. It follows V2.4.0.

V2.5 takes a researcher from a table of measurements to a figure ready for submission without leaving LabViz. You paste or type the table, pick the chart and the test, and the figure carries its statistics. Every number on the figure, p-values included, is computed on the server, stored with the chart that shows it, and traces back to source rows.

No researcher outside the project has tried V2.5 or V2.4, and the scope was frozen without one. The first outside trial runs after this release (see Known issues).

## What is new since V2.4.0

**Tables.**
- Paste or type a table in a grid instead of preparing a file. Three table types: column (one group per column), grouped (two factors: factor A in column blocks, factor B in rows) and XY with replicate columns.
- Replicate columns can be declared as experimental units, technical repeats, or one unit measured in every row. Blank or repeated headers in a paste get canonical names.
- Pasting works as in a spreadsheet, from the focused cell, including a real Ctrl+V. A block paste and "Clear table" can be undone in the grid; Apply creates a revision, and revisions remain the undo boundary.
- Each value traces to its cell. A pasted table gives the same revision content as the same data in a file, apart from the source name and batch label.
- A revision stores a second design factor and a numeric x for every observation.
- Templates carry table plans. Reuse keeps renamed groups and filters.
- A paste of more than 100,000 rows, or a header over 255 characters, is refused.
- Details sit behind small info icons that can be reached with the keyboard.

**Statistics.**
- Tests run on experimental units by default. Counting technical repeats or samples as n is allowed but shows a warning with the unit count.
- One sample: t, Wilcoxon signed-rank against a value. Two groups: Student and Welch t, Mann-Whitney. Paired: t, Wilcoxon signed-rank (read as second minus first).
- Three or more groups: one-way and Welch ANOVA, with Tukey-Kramer, Dunnett or Games-Howell; Kruskal-Wallis with Dunn. Adjustments: Holm (default), Šidák, Bonferroni, Benjamini-Hochberg.
- Two factors: two-way ANOVA with Type III sums of squares, as Prism reports, with comparisons within each group.
- Repeated measures: one-way, or groups by a repeated factor, with the Greenhouse-Geisser correction and Šidák or other adjusted comparisons per time point. Every unit must be measured at every level; missing values need a mixed model, which is not in this release.
- Association: Pearson with an interval, Spearman.
- Shapiro-Wilk and Brown-Forsythe are shown beside a result and never used to choose the test. Nothing chooses a test for you.
- Normalisation to a control (fold change or percent), per batch when batches are declared, so each control reads exactly 1.
- Effect sizes with intervals where the method has one, including the Hodges-Lehmann shift.
- Each method was checked against R (car, multcomp, rstatix, FSA, afex, emmeans, drc, survival) on synthetic data of each reference design. Closed-form results agree to rounding. Where both sides integrate numerically the measured differences are: Tukey p 6.4e-12, Games-Howell p 4.8e-9, Dunnett p 1.6e-4 (both programs use randomised integration; LabViz fixes the seed and stores it), approximate rank-test estimates 3.8e-5.
- Where LabViz differs from R's default it says so in the method note. Spearman uses the exact p up to 9 pairs without ties and the t approximation after that; R switches to a series that reaches 0 in the tails. Dunn's Holm and Benjamini-Hochberg adjustments follow `p.adjust`, which differs from FSA's. The method notes also name the quantile rule (NumPy linear, R type 7), which can differ from Prism at small n.
- The results table shows the statistic, degrees of freedom, p, effect size with interval and n per group. A methods sentence in Chinese or English is copied with one button. The Help screen has a methods reference.
- Each test completed within 1 second at 10,000 observations on the development machine; the slowest was Games-Howell with five groups, 0.72 to 0.79 s.

**Charts and significance.**
- Summary intervals on research charts: mean with SD, SEM or 95% CI; median with IQR.
- Bar with points, box with points, grouped strip and grouped bar.
- A test is attached to a chart and stored with it. A bracket on the chart is bound to that stored result: the server places it and labels it with the exact p (three styles, with a "< 0.0001" floor) or with stars, with their thresholds in the legend, and "ns". It changes when the data change and is refused when its result is gone.
- Selecting a bracket, or a row of the results table, shows its test, the assumption checks, n per group and the units behind it. Rows can be selected with the keyboard.
- Fixed: a paired chart with two equal time labels no longer answers in raw English.

**XY, fits and AUC.**
- A research XY chart: raw points, or mean with SD, SEM or 95% CI per x for several groups, joined in x order. For an association it can carry the Pearson r and its interval from the stored result, with a regression line.
- All classic fits now live in one fit library. The move was checked line by line and by the parity fixtures: classic fits give the same numbers as in V2.4.0.
- Nonlinear fits for research XY charts: four-parameter logistic (bottom, top, EC50 or IC50, Hill slope), Michaelis-Menten, one-phase decay (rate and half-life) and growth to a plateau. Parameter estimates were checked against R `nls` and `drc`. Classic charts do not get these models.
- A log-x dose-response chart, and a parameter table (estimate and error) that can be placed under the chart.
- EC50 comparison between curves. When every experiment has a full curve, each experiment is fitted and the log EC50 values are compared with Welch's t. Otherwise a pooled test is used and says so (see Known issues).
- Area under the curve per experimental unit (trapezoid, with a baseline choice), compared between groups with the tests above.
- Interface: fits, the EC50 comparison and AUC are chosen in the research workspace. The reference designs R12 to R15 (time course with AUC, dose-response, Michaelis-Menten, decay) were run through it in English and Chinese at 1440 and 390 px.
- Classic charts: the default title follows the x field ("response over dose"); the fit result's assumption paragraphs sit behind an info icon; sample `02` draws one line per run.

**Survival and counts.**
- A survival table (time, event, group) with right-censored observations. Kaplan-Meier curves with log-log intervals, censor marks, numbers at risk and median survival. Log-rank for two groups and for k groups. Checked against R `survival`. Other methods still refuse censored values.
- A counts table gives stacked and percentage bars, with Fisher's exact test and chi-square. Fisher's exact test for a 2 × 2 table works up to a total count of 1,024, and for tables with more rows or columns up to a total count of 7. Above its limit the test is refused and chi-square is suggested. Small expected counts are noted on the result.
- Counts and survival grids are saved as the project's data revision; see Known issues.

**Submission output.**
- Journal width presets, 89 mm and 183 mm, editable. The Okabe-Ito palette. Journal panel labels (bold letter, top left). A figure still holds at most six panels, and a seventh is refused.
- Labels accept safe rich text: italic, subscript, superscript and Greek letters. Anything outside the small whitelist is drawn literally.
- TIFF (LZW, 300 to 1,200 dpi, 600 by default) for charts, composed figures and output packages, rendered at export time.
- Tests scan the reference exports: no Type 3 fonts, embedded TrueType fonts present, SVG text kept as text.
- A preflight check at the final size, above the download of a composed figure and of a single research chart. It reports the smallest font, line width, Type 3 fonts, resolution, colour-blind contrast, the error-bar type in the legend, n below 3 with SD, non-positive values on a log axis, bars drawn without their points at small n, and overlapping text. It never blocks a download.
- Generated text, in Chinese and English, from the stored analyses: a legend and a statistical-methods paragraph that names the test of each panel, and short annotations (ANOVA effects, r with p, n per group), marked as generated. A Source Data workbook (`.xlsx`) with one sheet per panel and one for the analyses.

**Performance.** Measured at 100,000 rows on the development machine, slowest of three runs:
- Four-panel and six-panel exports in PNG, SVG and PDF, and recalculating a strip or violin chart, met their budgets (8, 10 and 3 seconds).
- Reopening a saved project with a composed figure and moving to a source row no longer waits on a whole-store sweep: warm reopen 0.73 to 0.80 s; highlighting a point's source row 73 to 82 ms.
- Compared with V2.3.0 in a page reload of a running session (headless host, three runs each): 333 to 363 ms against 2,442 to 2,517 ms.
- Long exports can be cancelled. A cancelled figure job ends as failed with a "cancelled" refusal, can be retried, and leaves no partial output; a cancelled classic export saves nothing.

**Fixes from the release review.** Four independent reviewers read the whole version and each finding was checked against the code.
- Statistics: constant data and rounding noise no longer return a p-value; tests that treat repeated measurements as independent (EC50 comparison, two-way ANOVA with a unit measured at several levels, a sample unit with several samples per unit) now say so; group tests on an XY chart say that all x values are pooled; Fisher's exact test is reachable from the chart; the methods sentence states the interval level of an exact rank interval; an AUC with missing inner time points is no longer handled silently.
- Figures: at 89 mm the y tick labels and title are no longer cut off; XY groups no longer share a colour and marker, and a group keeps its colour across panels, including in grayscale; setting only x limits on a dose-response panel keeps its log axis; exported XY charts without a fit have an x axis title; group names are not cut at 36 characters; a control character in a label no longer breaks the SVG.
- Data: duplicating a project remaps the chart of a bound bracket; a template with a renamed column keeps filters on reshaped groups; deleting a project with an open file answers success; a failing maintenance step or figure worker no longer ends the loop; a header row of only numbers shows a notice; a very wide paste is refused quickly.
- Interface: clearing "Compared with" keeps the field and removes the test; counts and survival tables can be saved; median survival is shown; label markup is explained in the app.

## Data and the way back

V2.5 raises the data epoch to 4. It adds a second design factor and a numeric x to the local database, and a new observation state for right-censored values. A profile that V2.5.0 has opened is marked with data epoch 4. V2.4.0 refuses that profile without changing it.

Installing over V2.4.0 keeps the V2.4.0 program and a snapshot of your data taken just before the upgrade. To go back, exit LabViz and run this in PowerShell:

```powershell
$root = "$env:LOCALAPPDATA\Programs\LabVizDesktopPreview"
$id = (Get-Content "$root\current-candidate.json" | ConvertFrom-Json).packageId
$v = "$root\versions\$($id.Substring(0, 24))"
& "$v\app\runtime\python\python.exe" -B -X utf8 "$v\runtime\installation.py" rollback --install-root $root --profile-base "$env:LOCALAPPDATA\LabVizDesktopPreview" --payload "$v\app"
```

This makes V2.4.0 the active program again and restores the snapshot. When it worked, it prints one line that contains `"activated": true` and `"explicitRollback": true`. Any other result, an error or exit code 20, means V2.4.0 did not become active; keep the output when you report it. Work saved in V2.5 is not lost: it is kept beside the restored data in a folder whose name starts with `data.retained-`, together with a backup of it.

Projects, plans and figures saved by V2.4.0 open unchanged in V2.5, and stored V2.4 files are read in the automated tests. Four charts and four composed figures (1, 2 and 4 panels, including grayscale, a shared y axis and Chinese labels) made by V2.4.0 and drawn again by a V2.5 build gave identical files in all 24 comparisons (PNG, SVG and PDF). That comparison used a build made before the later export changes.

## Install

Download the setup file and `SHA256SUMS.txt` from the release, check the SHA-256, and run the setup file. The installer is **not code-signed**, so Windows SmartScreen warns before it runs; keep Windows security controls enabled. It installs over V2.4.0 in place, bundles Python, Node.js, the scientific libraries and fonts, and uses the Microsoft Edge WebView2 runtime. Uninstalling keeps your data.

## Known issues

- The installer is unsigned (owner decision for this release).
- No researcher outside the project has tried V2.5 or V2.4. Round 1 of the researcher trials did not run, so the scope was frozen on a set of 20 reference designs taken from published figures, with synthetic data. Round 2 runs after this release; what it finds will be recorded.
- At the 89 mm journal width, a dose-response panel with its fit parameter table is squashed. The preflight check warns "Text overlaps in the fit parameter table". Use 183 mm, or put the parameters in the legend.
- "Save table" for a counts or survival table replaces the project's current data revision, so charts of the earlier measurement table are unavailable until you undo. It asks first, and Undo restores them.
- The EC50 comparison uses a pooled test when an experiment does not have a full curve. If experiments differ in EC50 among themselves, that test rejects too often. In a simulation with three experiments per group and no real difference, p below 0.05 came up in 5, 21.5, 33.5 and 35.5% of trials when the experiment-to-experiment SD of ln EC50 was 0, 0.1, 0.2 and 0.35. The per-experiment comparison gave 3.5, 3.5, 3 and 2.5%. The result carries a notice.
- Fisher's exact test has size limits (above). A count chart cannot yet be saved to a figure board, and the chart request has no Yates correction choice.
- The preflight check has no route for count and survival charts. Error bars taken from an external column report their type as unknown.
- The AUC option can be switched on without a column that identifies units; the refusal text is then generic.
- The Spearman p, the quantile rule and the post-hoc adjustment after Dunn's test differ from R or from Prism in the cases named in the method notes. Of the comparisons with GraphPad's guide planned for each method note, only the two-way ANOVA sums of squares was checked. The quantile, Dunn adjustment and Kaplan-Meier interval comparisons were not.
- Text levels of factor B sort as text ("Day 1, Day 14, Day 7"). Games-Howell takes about 30 to 45 ms per pair, so a chart of many groups passes the 1 second budget.
- Statistics are computed on complete data. Repeated-measures designs with a missing time point are refused; mixed models are planned for a later version. Assumption checks are not shown for repeated measures or association.
- Performance at 100,000 rows: while the first preflight of a board runs, highlighting a source row took up to 280 ms against a 200 ms target. One earlier benchmark run was about 3 times slower and missed all eight export budgets; its cause was not found. Reopening after a full restart was not timed, and the V2.4.0 export times of 16 to 25 seconds were not explained. The backend peaks at about 1.2 GiB at 100,000 rows, and services take about 4 seconds to become ready against 2.6 seconds for V2.3.0.
- A paired chart without a group column lists one legend entry named "Undeclared".
- Chinese labels are drawn in a thin weight of the bundled font. In the figure editor the interactive panel views draw text in the app font; the composed figure shows the chosen font.
- With the footer switched on, a narrow custom figure canvas can overlap category names, the count line and the footer.
- Messages that refuse a chart or a figure are in Chinese and English. Errors of the classic import and chart flow, and the model's own validation message, are in English only. Source-row selection on a chart needs a mouse; the data table rows are the keyboard path.
- Violin densities are rounded to 10 significant digits in charts saved by V2.5, so a violin's plan identifier rarely differs between computers; a difference in the last digit remains possible.
- Not in this release: image panels in composed figures, horizontal charts, mixed-effects models, compact letter display, raincloud and estimation plots, Dunnett T3, formulas in cells.
- picomatch has a published advisory with no fixed release (4.0.7 is the newest). It reaches only an unused part of one production package and development tools that are not shipped; see the [dependency review](docs/DEPENDENCY_SECURITY_REVIEW.md). A `minimatch` advisory in development tools is covered by the same review.
- Not done:
  - the Narrator pass over the new V2.5 flows;
  - a clean machine that has never had LabViz, including the failure-and-Retry branch of the installer;
  - native use of the installed build by the owner, and offline acceptance of the final candidate;
  - a keyboard-only pass of every older screen (carried over from V2.3.0);
  - a physically disconnected workflow and screen-reader use (carried over from V2.3.0).
- Native macOS and Linux installers and hosted collaboration are outside this release.
