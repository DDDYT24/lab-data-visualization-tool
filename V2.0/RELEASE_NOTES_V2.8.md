# LabViz V2.8.0

The Windows desktop release of V2.8. It follows V2.7.0 and adds two things: peaks, and horizontal charts on figures.

No researcher outside the project has tried V2.8 (see Known issues).

## What is new since V2.7.0

**Peaks.** For a spectrum, a chromatogram or any other single curve with peaks:
- LabViz finds the peaks, or you click where they are. Shape (Gaussian, Lorentzian or pseudo-Voigt) and baseline (level, line or curve) can be chosen.
- All peaks and the baseline are fitted together. Each peak gets its centre, full width at half maximum, height and area with standard errors, and its share of the area.
- The peaks are drawn on the figure with their centres, and listed in a table under it. They can go on composed figures and into templates, and are described in the caption and the methods text.
- A place where the data show no peak is refused and named. A fit that leaves a pattern in its residuals says so under the figure.
- When new data are put into a template, each peak is compared with the one at the same place, not with the one of the same number.
- The fits agree with the NIST reference values for Gauss1, Gauss2 and Gauss3 and with fits in R. [How peaks are found and fitted, and how far the errors hold](../docs/STATISTICS.md#peaks).

**Horizontal charts on figures.**
- Bar, strip, box and violin charts that lie on their side can be placed on a figure, beside upright ones. Brackets, notes and dragging work as on upright panels.
- Long notes on horizontal charts are broken into lines and no longer cut off.

## Corrections

- A backup, a check, a restore or an exit was refused about once in 300 times, more often on a busy computer, and worked on a second try. This no longer happens.
- Tables, charts and figures saved by a later version were in a few places reported as an error, or shown without the part that was not understood. They are now named as work of a later version everywhere, and left unchanged.

## Data and the way back

The data epoch stays 4 and there is no data migration. Saved charts keep their numbers and their look. Installing over V2.7.0 or V2.5.0 keeps that program and a snapshot of your data taken just before the upgrade. To go back, exit LabViz and run this in PowerShell:

```powershell
$root = "$env:LOCALAPPDATA\Programs\LabVizDesktopPreview"
$id = (Get-Content "$root\current-candidate.json" | ConvertFrom-Json).packageId
$v = "$root\versions\$($id.Substring(0, 24))"
& "$v\app\runtime\python\python.exe" -B -X utf8 "$v\runtime\installation.py" rollback --install-root $root --profile-base "$env:LOCALAPPDATA\LabVizDesktopPreview" --payload "$v\app"
```

When it worked, it prints one line that contains `"activated": true` and `"explicitRollback": true`. Any other result means that the earlier version did not become active; keep the output when you report it. Work saved in V2.8 is kept beside the restored data in a folder whose name starts with `data.retained-`.

Use this command rather than installing V2.7.0 over V2.8.0. Nothing is changed or lost that way, and V2.8.0 opens it all again, but in V2.7.0:

- charts with peaks, and templates that hold one, are counted as saved by a later version and not shown;
- figures with peaks or horizontal charts can be seen and downloaded, but not drawn again; those with peaks are not checked before export.

For V2.5.0, see the [V2.7 notes](RELEASE_NOTES_V2.7.md#data-and-the-way-back).

## Install

Download `LabViz-2.8.0-Setup.exe` and `SHA256SUMS.txt` from the release, check the SHA-256, and run the setup file. The installer is **not code-signed**, so Windows SmartScreen warns before it runs; keep Windows security controls enabled. It installs over V2.7.0 or V2.5.0 in place, bundles Python, Node.js, the scientific libraries and fonts, and uses the Microsoft Edge WebView2 runtime. Uninstalling keeps your data. Only the latest release is supported.

## Known issues

Peaks:
- One curve in a chart, up to 20,000 points and 20 peaks. Only peaks that point up are found.
- The standard errors hold where the baseline is one that a polynomial can follow. Under a strongly curved baseline the true error of an area can be several times larger.
- Small peaks can be missed in data that were smoothed before, or where many narrow peaks stand close together. Add them by hand.
- A peak placed alone, while its neighbours are left out, can get an area that is far too large on a curved baseline. The note under the figure warns of it.
- A long curve without real peaks, such as 20,000 points that only drift, can take half a minute or more to fit, and as long again when it is saved.
- On figures, a chart with peaks keeps a linear vertical axis, because the residuals are drawn under it. In small panels the centres can touch the curve, and the table of peaks can run over its panel; the check before export warns of the table. Set the **Fit parameter table** to **Leave out** or use fewer panels in a row.
- Peaks have not been tried in a table that is linked to a workbook.

Horizontal charts cannot carry a condition table.

From V2.7.0:
- The installer is unsigned.
- No researcher outside the project has tried V2.8, V2.7, V2.6, V2.5 or V2.4.
- Not checked: a clean Windows installation, two Windows accounts on one computer, a screen reader, OneDrive folders, and a real full disk (it was simulated).
- Pasting takes the full numbers only in the desktop program and while Excel is open. Otherwise the numbers have the digits shown.
- Cells shown as a percentage are refused on paste. Open or link the workbook instead.
- A pasted dose table is read as groups: choose the XY table and then the XY chart.
- A text file whose columns repeat a name is refused, although the same cells can be pasted.
- One linked workbook per project is shown. After a backup is restored on another computer, a workbook on a network share has to be linked again.
- A workbook of 100,000 rows takes about a minute to read.
- A profile that used English in V2.5.0 stays in English after the upgrade; change it in the menu.
- A `.pzfx` file cannot fill a template, and templates refuse figures with count or survival charts.
- A template saved from a chart of V2.7 or later refuses data without the control group it names.
- Very long value names can run off the page, and three panels across at 89 mm make a page too low for their texts. The check before export warns about overlapping text.
- An EC50 interval can reach below zero.
- Figures composed before V2.7 keep misplaced click targets on heatmaps.
- Prism: no file saved by Prism 9 to 11 was available. `.prism` files, nested tables and other table types are refused with a message.
- A reproduction bundle needs the same version of the source as the one that saved it.
- Fisher's exact test has size limits: a total count of 1,024 for 2 × 2 tables and 7 for larger ones.
- Not in this release: several curves with peaks in one chart, offset spectra, insets, broken axes, image panels, compact letter display, raincloud and estimation plots, Dunnett T3, formulas in cells.
- picomatch has a published advisory with no fixed release. It reaches only an unused part of one production package and development tools that are not shipped; see the [dependency review](docs/DEPENDENCY_SECURITY_REVIEW.md).
- Native macOS and Linux installers and hosted collaboration are outside this release.
