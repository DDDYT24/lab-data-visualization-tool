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

## Three things to try on me

<p align="center">
  <img src="docs/readme/fix-a-typo.en.webp" alt="Recording: pointing at a lone high point marks its cell, 74; it is typed again as 7.4, the figure redraws and p changes from 0.2588 to below 0.0001" width="900">
</p>

**1. Find the typo.** One point sits far above the others. Point at it and I mark its cell: 74, where somebody meant 7.4. Type it again, and p falls from 0.2588 to below 0.0001 while you watch.

<details>
<summary>Copy this table and try it</summary>

Paste it on the start screen, then choose **Welch's t-test**.

```text
Control	Treated
5.1	6.8
4.8	7.1
5.4	6.5
5.0	74
4.6	6.9
5.3	7.6
4.9	6.6
5.2	7.2
```

</details>

<table>
  <tr>
    <td width="50%"><img src="docs/readme/hidden-shape.en.webp" alt="Recording: a shapeless cloud of 111 points turns into the outline of a laboratory flask when the XY chart is chosen"></td>
    <td width="50%"><img src="docs/readme/find-peaks.en.webp" alt="Recording: a curve with five peaks, two pairs of them overlapping; choosing Peaks fits and colours each one and lists centre, width and area"></td>
  </tr>
  <tr>
    <td><b>2. Look before you test.</b> 111 rows, and a correlation of 0.0001. Nothing to see? Draw them as XY.</td>
    <td><b>3. Count the peaks.</b> This curve was made with peaks at 2.1, 3, 4.7, 5.5 and 7.4 minutes. One click, and I tell you where I think they are.</td>
  </tr>
</table>

<details>
<summary>Copy the 111 rows</summary>

Paste them on the start screen, click the line above the table and choose **XY**, then click **XY** in the row of charts. For the correlation, choose **Pearson correlation**.

```text
X	Y
32	8
61	67
62.6	55.3
34.3	49.9
21.7	28.1
23	8
37.2	92
68	34
70.4	41.7
61	58
81.4	22.7
52	34
75.1	33.6
63.5	90
36	34
39	70
66	92
16	16.5
47	8
44	34
56	34
77	8
61	76
72	34
36.5	90
72	39
61	73
56.4	92
34	92
59.6	92
56	8
37.4	55.3
53.2	92
20.1	25.4
39	61
39	58
32	34
84	16.5
24.9	33.6
29	8
44	8
50	26
38	8
20	8
32.7	47.1
68	8
61	82
40.4	92
46.5	54
40	34
61	70
83	20
41	8
39	85
79.9	25.4
50	92
28	34
26	8
61	79
64.1	52.6
78.3	28.1
54	54
46.8	92
80	8
50	8
23.3	30.9
61	85
61	61
28	39
65.7	49.9
17.5	10.5
62.8	92
50	45
59	8
61	64
56	20
62	8
71	8
74	8
29.6	41.7
53	8
39	76
73.6	36.3
60	34
39	88
48	34
35	8
39	67
65	8
39	82
43.6	92
31.1	44.4
82.5	10.5
76.7	30.9
61	88
62	14.5
85	13
44	20
39	73
39	79
18.6	22.7
38	14.5
68.9	44.4
67.3	47.1
39	64
26.4	36.3
50	66
17	20
64	34
35.9	52.6
15	13
```

</details>

For peaks, the guide has [a spectrum you can copy](docs/GUIDE.md#6-peaks-of-a-spectrum).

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
