# LabViz V2.9.0

The Windows desktop release of V2.9. It follows V2.8.0. A table goes in as people really have it, the first chart fits it, and nothing makes you wait.

No researcher outside the project has tried V2.9 (see Known issues).

## What is new since V2.8.0

**Tables.**
- Files, pasted cells and Excel workbooks are read by the same rules. Long tables (one column of groups, one of values), pairs in two columns, tables with row names or numbered samples, and files written by R or pandas are recognised.
- Dates can stand on the X axis. A dose of 0 is fitted and drawn left of a break in the log axis.
- A table that holds only means, errors and n can be drawn, with its own error bars.
- Rows of units or comments below the names: LabViz shows how it reads them, and you confirm or correct it. No figure and no test is made before. Tables without such rows open as before.
- Cells such as `n/a` or `-` are emptied in one step that says how many there were; `12%` and `$1,200` are read as numbers in one step.
- A refusal names the row, the reason and what to do.

**The first chart.** LabViz suggests the type of table and the first chart from the shape of the data. Sample numbers are no longer taken for measurements. It never chooses a test for you.

**Charts.**
- New: histograms on shared bins, heat maps of means or correlations, and curves above each other for spectra, with the peaks of each.
- Curves: straight lines, polynomials, logarithmic and power functions, and weights from the errors of a table of means. Peaks can be fitted in a chosen range of X.
- Line width, point size and the place of the legend can be changed.
- New charts say below the figure which test was made, its overall statistic, and which comparisons have no bracket. Composite figures carry these notes below each panel; they can be switched off.
- In a count chart each bar can be a row or a column of the table. Small heat maps show the value in each cell. Above 5,000 readings, violins, boxes and bars open without the single points.
- A table with measurements in different units is drawn one measurement at a time, not on one axis.
- New charts are made in one place, the research workspace. Projects made with Quick plot open as before.

**Your work.**
- LabViz copies your saved work once a day and keeps the last seven copies. You can go back to one in Settings. A backup can also be saved in a folder you choose and restored from there.
- A pasted table gives its project a name from its columns until you name it.
- A deleted project can be restored for 30 days.
- A project can be saved as one `.labviz` file and opened on another computer. LabViz computes it again and says so if a number differs.
- Files are drawn beside the program, so you can go on editing. Large tables are read faster: a workbook of 100,000 rows takes about 12 seconds instead of about a minute.
- A saved edit needs about a fifth of the space, and space is given back after deletion. Settings shows what LabViz uses.

[How each number is computed](../docs/STATISTICS.md). The [guide](../docs/GUIDE.md) has seven recipes to follow.

## Corrections

- The peak fit sometimes missed a clear peak. It now looks a second time. Saved charts do not change.
- Fitted numbers that the data do not determine are marked on the screen, in the caption and in the exports.
- Values without a group no longer enter the tests between groups.

## Data and the way back

**The data epoch becomes 5.** The first start converts your saved data, after taking a snapshot. V2.8.0 and earlier cannot open converted data. Saved charts keep their numbers and their look. Allow free disk space of about the size of your LabViz data.

Installing over V2.8.0, V2.7.0 or V2.5.0 keeps that program and a snapshot of your data taken just before the upgrade. To go back, exit LabViz and run this in PowerShell:

```powershell
$root = "$env:LOCALAPPDATA\Programs\LabVizDesktopPreview"
$id = (Get-Content "$root\current-candidate.json" | ConvertFrom-Json).packageId
$v = "$root\versions\$($id.Substring(0, 24))"
& "$v\app\runtime\python\python.exe" -B -X utf8 "$v\runtime\installation.py" rollback --install-root $root --profile-base "$env:LOCALAPPDATA\LabVizDesktopPreview" --payload "$v\app"
```

When it worked, it prints one line that contains `"activated": true` and `"explicitRollback": true`. Any other result means that the earlier version did not become active; keep the output when you report it.

Work saved in V2.9 is kept beside the restored data, in a folder whose name starts with `data.retained-`, but the earlier version does not show it. Installing V2.8.0 over V2.9.0 does not work: it refuses the converted data and leaves them unchanged.

## Install

Download `LabViz-2.9.0-Setup.exe` and `SHA256SUMS.txt` from the release, check the SHA-256, and run the setup file. The installer is **not code-signed**, so Windows SmartScreen warns before it runs; keep Windows security controls enabled. It installs over V2.8.0, V2.7.0 or V2.5.0 in place, bundles Python, Node.js, the scientific libraries and fonts, and uses the Microsoft Edge WebView2 runtime. Uninstalling keeps your data. Only the latest release is supported.

## Known issues

Tables:
- Years of two digits, names of months (`4-Mar-26`) and time offsets are not read as dates.
- Groups that are plain numbers (month 5, 6, 7) in a pasted long table are read as values. As a file they work.
- A file with two groupings opens with the first. Choose the second one under **Second grouping (factor B)**.
- Two columns of numbers without a word that tells X, such as `carb` and `optden`, open as two groups. Choose the XY table.
- Copying from Origin follows its documentation; the program itself was not available for a test.
- Rows of units and comments are recognised by words above numbers, or by numbers with nothing or a quantity (Dose, Time) in the first column. Where a row of numbers can be either, LabViz proposes nothing and you choose. Among named rows this can also be a measurement, such as Temperature in the first row. Rows called control, vehicle or baseline above numbers are data and are not asked about. A row of numbers directly below the names that has a number in the first column too looks like data, and LabViz does not ask about it. Where the labels do not tell which columns are repeats, every column gets a name of its own; give repeats the same name. Several files opened at once can only be said to hold data in such rows; open a file with units or comments by itself. When the labels of a linked workbook change, LabViz asks again.
- Pasting takes the full numbers only in the desktop program and while Excel is open. Otherwise the numbers have the digits shown.
- A text file whose columns repeat a name is refused, although the same cells can be pasted.
- One linked workbook per project is shown. After a backup is restored on another computer, a workbook on a network share has to be linked again.
- Prism: no file saved by Prism 9 to 11 was available. `.prism` files, nested tables and other table types are refused with a message.

Speed: a table of 30,000 values takes about 7 seconds to its first chart, and a project file with several figures about 10 seconds to open.

Peaks and curves:
- Up to 20,000 points and 20 peaks in a curve. Only peaks that point up are found.
- The standard errors hold where the baseline is one that a polynomial can follow. Under a strongly curved baseline the true error of an area can be several times larger.
- Small peaks can be missed in data that were smoothed before, or where many narrow peaks stand close together. Add them by hand; in offset curves peaks are only found, not placed.
- A peak placed alone, while its neighbours are left out, can get an area that is far too large on a curved baseline. The note under the figure warns of it.
- A long curve without real peaks, such as 20,000 points that only drift, can take half a minute or more to fit.
- On figures, a chart with peaks keeps a linear vertical axis, and in small panels the table of peaks can run over its panel; the check before export warns of it.
- An EC50 interval can reach below zero.
- Text, lines and brackets of a composed figure cannot be placed at the dose 0.

Figures:
- Horizontal charts cannot carry a condition table.
- Templates refuse figures with count or survival charts, and a `.pzfx` file cannot fill one.
- Very long value names can run off the page, and three panels across at 89 mm make a page too low for their texts. The check before export warns about overlapping text.
- A reproduction bundle needs the same version of the source as the one that saved it.
- Fisher's exact test has size limits: a total count of 1,024 for 2 × 2 tables and 7 for larger ones.
- Not in this release: insets, broken axes other than for a dose of 0, image panels, compact letter display, raincloud and estimation plots, Dunnett T3, formulas in cells.

Program:
- The installer is unsigned.
- No researcher outside the project has tried V2.9 or the versions from V2.4 on.
- Not checked: a clean Windows installation, two Windows accounts on one computer, a screen reader, OneDrive folders, and a real full disk (it was simulated).
- picomatch has a published advisory with no fixed release. It reaches only an unused part of one production package and development tools that are not shipped; see the [dependency review](docs/DEPENDENCY_SECURITY_REVIEW.md).
- Native macOS and Linux installers and hosted collaboration are outside this release.
