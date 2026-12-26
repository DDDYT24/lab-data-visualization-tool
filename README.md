<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="V2.0/assets/labviz-logo-dark.svg">
  <img src="V2.0/assets/labviz-logo.svg" alt="LabViz logo" width="320">
</picture>

# LabViz

**Messy lab table in, figure you can publish out. On your own computer.**

[![CI](https://github.com/DDDYT24/lab-data-visualization-tool/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DDDYT24/lab-data-visualization-tool/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DDDYT24/lab-data-visualization-tool?label=stable&color=0f766e)](https://github.com/DDDYT24/lab-data-visualization-tool/releases/latest)
[![Windows](https://img.shields.io/badge/Windows-desktop-2563eb)](https://github.com/DDDYT24/lab-data-visualization-tool/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Guide](docs/GUIDE.md) · [Changelog](CHANGELOG.md) · [V2.8 notes](V2.0/RELEASE_NOTES_V2.8.md)

</div>

Hi, I'm LabViz. Paste a table from Excel and the figure is there, every value as a point. Pick a test and I put the bracket on the figure and the numbers under it. Then I turn it into something you can put in a paper, and I can show you which rows made each point.

<p align="center">
  <img src="docs/readme/paste-to-test.en.webp" alt="Recording: a table of two groups is pasted, the points appear with mean and SD, Welch's t-test is chosen, and a bracket with p = 0.0004 appears on the figure" width="900">
</p>

## How a figure happens

<table>
  <tr>
    <td width="50%"><img src="docs/readme/replicates.en.png" alt="Three groups with n = 5 and 15 readings under each name, and Dunnett's comparisons with the control as brackets"></td>
    <td width="50%"><img src="docs/readme/workbook.en.png" alt="A linked workbook has changed: one changed cell, one added row, and n, mean difference and p before and after"></td>
  </tr>
  <tr>
    <td><b>1. Tell me what a replicate is.</b> Three readings of one mouse are still one mouse. I average them first, so your n stays honest.</td>
    <td><b>2. Keep typing in Excel.</b> Link the workbook, and when you save it I list what changed and what that does to the result. You decide when to take it over.</td>
  </tr>
</table>

**3. Compose, check, export.** Put the charts on one figure at journal width. The window and the exported PNG, SVG or PDF draw from the same plan, so the preview and the file agree down to the tick marks.

The [guide](docs/GUIDE.md) has six recipes with tables you can copy: two groups, repeat readings, dose response, a linked workbook, a figure done again on new data, and the peaks of a spectrum.

## Things I drew

Every figure below is a real export, made by LabViz from synthetic data.

<p align="center">
  <img src="docs/readme/figure-six-panels.png" alt="A six-panel figure: raw points of three treatments with brackets, violins with every point, two dose-response curves with their EC50, a time course, grouped bars with points, and stacked response counts" width="900">
</p>
<p align="center"><sub>This one is on the start screen, under <b>Examples</b>: open it and change it.</sub></p>

<table>
  <tr>
    <td><img src="docs/readme/chart-fit.png" alt="Scatter plot with a linear fit, its equation and R squared"></td>
    <td><img src="docs/readme/chart-surface.png" alt="3D response surface"></td>
    <td><img src="docs/readme/chart-heatmap.png" alt="Correlation heatmap"></td>
  </tr>
  <tr>
    <td align="center">Fits that show their equation</td>
    <td align="center">3D surfaces</td>
    <td align="center">Correlation matrices</td>
  </tr>
</table>

The three small ones come from **Quick plot**, my simpler path from a file to a chart.

## What I do

- **Read** what you paste or type, CSV, TSV, TXT and XLSX files and the data tables of Prism `.pzfx` files; Quick plot also reads JSON. A linked workbook stays in Excel.
- **Check** the cells: one that should hold a number and doesn't is named by row and column. Quick plot also flags missing values, duplicates, type conflicts and outliers. Every exclusion keeps its reason, and you can undo it.
- **Draw** line, scatter, bar, histogram, box, heatmap and 3D surface charts, plus, for research data, grouped raw points, paired change, violin, bar and box with points, XY with fits, spectra and chromatograms with fitted peaks, Kaplan-Meier and count charts.
- **Test** with the table in a grid: paste or type your data, pick the test, and read the result beside the chart. The statistics are computed per experimental unit and checked against R, and a significance bracket on the figure is tied to its stored result. [How each number is computed](docs/STATISTICS.md), and where it differs from Prism.
- **Compose** figures of up to six panels in a grid or a mosaic, with log axes, manual ranges and ticks, and annotations. Drag legends, notes, brackets and panel edges on the figure itself.
- **Redo** last week's figure on this week's data from a template, and see which n, estimates and p-values changed.
- **Export** PNG, SVG, PDF and TIFF, with text that stays text and the font you choose, a check at the final journal size, and a Source Data workbook. Freeze a figure together with each panel's source data, parameters and revision history, or save a bundle that others can compute again with Python and this source.

Everything runs locally. No account, database server or online service is needed.

## Install (Windows)

Download the setup file and `SHA256SUMS.txt` from [Releases](https://github.com/DDDYT24/lab-data-visualization-tool/releases) and check the hash first:

```powershell
Get-FileHash .\LabViz-2.8.0-Setup.exe -Algorithm SHA256
```

I bring my own Python, Node.js, scientific libraries and fonts, and open in my own window. Start **LabViz** from the Start menu. Closing the window saves a checkpoint, and the next start returns to the same workspace. Uninstalling keeps your data.

Installing over V2.7.0 or V2.5.0 keeps that version and a snapshot of your data from before the upgrade. The [V2.8 notes](V2.0/RELEASE_NOTES_V2.8.md) give the steps back.

See [install, backup and recovery](V2.0/docs/INSTALL_V2.3.md).

## Run from source

You need Git, Python 3.12 or 3.13, and Node.js 22.22.2 or later (packaging uses 24.22.0).

```powershell
git clone https://github.com/DDDYT24/lab-data-visualization-tool.git
Set-Location -LiteralPath .\lab-data-visualization-tool
git checkout v2.8.0
.\start-labviz.cmd
```

Source mode uses ports 3001 and 8001 and keeps data in `V2.0/api/.labviz/v23-development`.

## What I can't promise yet

- Code signing. Windows will warn you; keep its protection on rather than working around it.
- A fully disconnected workflow and a full screen-reader pass of every screen.
- One open advisory in `picomatch` has no fixed release yet. It reaches only an unused part of one production package and development tools that I don't ship; see the [dependency review](V2.0/docs/DEPENDENCY_SECURITY_REVIEW.md).

Whether a figure of mine is ready for a journal depends on you checking its size, fonts, statistical assumptions and caption. I don't judge whether the experiment itself is sound.

## Feedback and license

Report problems in [Issues](https://github.com/DDDYT24/lab-data-visualization-tool/issues), with synthetic data and no personal details in attachments; security problems go the way [SECURITY](SECURITY.md) describes. To change the code, start with [CONTRIBUTING](CONTRIBUTING.md). My source is MIT-licensed; bundled third-party components keep their own licenses, listed in [third-party notices](THIRD_PARTY_NOTICES.md).
