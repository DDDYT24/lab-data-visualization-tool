# LabViz V2.7.0

The Windows desktop release of V2.7. It follows V2.5.0. V2.6.0 was never released on its own: everything in the [V2.6 notes](RELEASE_NOTES_V2.6.md) is part of this version, except where these notes say otherwise.

V2.7 is about the first minutes and about trust: from a pasted table to a figure with its test without reading a manual, and from any number on the figure back to the cells behind it.

No researcher outside the project has tried V2.7 (see Known issues).

## What is new since V2.5.0 and V2.6

**One place to start.**
- Paste a table, open a file or pick one of six examples on the home screen. Text files, Excel sheets and Prism `.pzfx` tables all open in the same workspace.
- A new profile starts in the language of Windows.

**The table and the figure side by side.**
- An edited cell redraws the figure. The chart types are shown as small drawings of your own table.
- Table and chart settings share one undo history, which goes on after a save. Data and chart are saved in one step.
- Copy the figure as an image, drawn the same way as the export.
- New charts draw the groups in the order of the table, give each its own colour and, for grouped data, show the mean with SD.

**From a number to its cells.**
- Click a point, mean, bracket or fitted curve and the cells it comes from light up. Select a cell to find its point.

**Excel stays the editor.**
- Link a workbook. When you save it in Excel, LabViz says which rows changed and what that does to n, the estimate and p. You decide whether to take the change over. LabViz never writes to the workbook.

**Charts and figures.**
- Bar, box, strip and violin charts can lie on their side.
- Survival charts can be placed on a figure.
- New figures keep their texts, legends and panels apart, and the check before export names text that overlaps.

**Help.**
- A [guide](../docs/GUIDE.md) with five recipes and an account of [how each statistic is computed](../docs/STATISTICS.md), in English and Chinese.
- A problem report that you can read first and that holds no data, and a check for a newer version that runs only when you ask or turn it on.

**Your work is kept.**
- Unsaved edits are kept while you work. In 20 forced exits of the packaged program at random moments, every project opened again with what had been saved, and less than a second of edits was lost.
- A full disk is reported and leaves what is stored unchanged.
- Charts, figures and templates saved by a later version are counted and named, and the rest of the project stays usable.

## Corrections to know about

- **Dunnett intervals.** V2.5.0 found the critical value by random integration. The p-values are not affected (they differ by at most 0.0006). 95 % and 90 % intervals differ by at most 0.7 % of their width. **99 % intervals could be entirely wrong.** The integration is now exact. Saved charts keep their numbers; those with a Dunnett interval above 95 % say so, and saving them again computes them anew.
- **Numbers pasted from Excel had only the digits shown.** A cell that holds 4.123456 and shows 4.1 became 4.1. The desktop program now takes the number Excel holds. Columns shown in thousands or millions keep the number shown. Tables pasted earlier change only when they are pasted again. Linked and opened workbooks always had the full numbers.
- **Manual ticks** could be labelled with a rounded value. A figure of that kind gets the right labels when it is drawn again.
- **EC50 comparisons** give no p-value unless each experiment has a full curve in each group. The pooled test used before could report a difference that is not there. Each EC50 is shown with its interval and the reason is named.
- **Values struck out in Prism** are now left out of survival and count results too.
- **Excel sheets:** the names may stand in any row, and merged cells and hidden rows are named when a sheet is opened.
- A slow paste from Excel is no longer written into a table that was changed meanwhile.
- Large downloads no longer break off on a slow computer.

## Data and the way back

The data epoch stays 4 and there is no data migration. Installing over V2.5.0 keeps the V2.5.0 program and a snapshot of your data taken just before the upgrade. To go back, exit LabViz and run this in PowerShell:

```powershell
$root = "$env:LOCALAPPDATA\Programs\LabVizDesktopPreview"
$id = (Get-Content "$root\current-candidate.json" | ConvertFrom-Json).packageId
$v = "$root\versions\$($id.Substring(0, 24))"
& "$v\app\runtime\python\python.exe" -B -X utf8 "$v\runtime\installation.py" rollback --install-root $root --profile-base "$env:LOCALAPPDATA\LabVizDesktopPreview" --payload "$v\app"
```

When it worked, it prints one line that contains `"activated": true` and `"explicitRollback": true`. Any other result means V2.5.0 did not become active; keep the output when you report it. Work saved in V2.7 is kept beside the restored data in a folder whose name starts with `data.retained-`.

Use this command rather than installing V2.5.0 over V2.7.0. Nothing is changed or lost that way, and V2.7.0 opens it all again, but in V2.5.0:

- a project that was ever linked to a workbook does not open;
- a project with a chart saved by V2.7.0 lists no charts, and one with a template saved by V2.7.0 shows no outputs;
- a project with a figure whose legend, panel sizes, brackets or fit table were moved lists no figures;
- a draft with more than 100 steps is refused.

## Install

Download `LabViz-2.7.0-Setup.exe` and `SHA256SUMS.txt` from the release, check the SHA-256, and run the setup file. The installer is **not code-signed**, so Windows SmartScreen warns before it runs; keep Windows security controls enabled. It installs over V2.5.0 in place, bundles Python, Node.js, the scientific libraries and fonts, and uses the Microsoft Edge WebView2 runtime. Uninstalling keeps your data. Only the latest release is supported.

## Known issues

- The installer is unsigned.
- No researcher outside the project has tried V2.7, V2.6, V2.5 or V2.4.
- Not checked: a clean Windows installation, two Windows accounts on one computer, a screen reader, OneDrive folders, and a real full disk (it was simulated).
- Pasting takes the full numbers only in the desktop program and while Excel is open. Otherwise the numbers have the digits shown.
- Cells shown as a percentage are refused on paste. Open or link the workbook instead.
- A pasted dose table is read as groups: choose the XY table and then the XY chart.
- A text file whose columns repeat a name is refused, although the same cells can be pasted.
- One linked workbook per project is shown. After a backup is restored on another computer, a workbook on a network share has to be linked again.
- A workbook of 100,000 rows takes about a minute to read.
- A profile that used English in V2.5.0 stays in English after the upgrade; change it in the menu.
- Horizontal charts cannot be placed on a figure or carry a condition table. A `.pzfx` file cannot fill a template, and templates refuse figures with count or survival charts.
- A template saved from a V2.7 chart refuses data without the control group it names.
- Very long value names can run off the page, and three panels across at 89 mm make a page too low for their texts. The check before export warns about overlapping text.
- An EC50 interval can reach below zero.
- Figures composed before V2.7 keep misplaced click targets on heatmaps.
- Prism: no file saved by Prism 9 to 11 was available. `.prism` files, nested tables and other table types are refused with a message.
- A reproduction bundle needs the same version of the source as the one that saved it.
- Fisher's exact test has size limits: a total count of 1,024 for 2 × 2 tables and 7 for larger ones.
- Not in this release: peaks, insets, broken axes, image panels, compact letter display, raincloud and estimation plots, Dunnett T3, formulas in cells.
- picomatch has a published advisory with no fixed release. It reaches only an unused part of one production package and development tools that are not shipped; see the [dependency review](docs/DEPENDENCY_SECURITY_REVIEW.md).
- Native macOS and Linux installers and hosted collaboration are outside this release.
