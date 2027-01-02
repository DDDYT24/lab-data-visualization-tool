# LabViz guide

[English](GUIDE.md) · [简体中文](GUIDE.zh-CN.md)

Seven recipes, each with a small made-up table to copy. Every recipe ends with the numbers LabViz
shows, so you can check that you got the same.

- [Install and first start](#install-and-first-start)
- [1. Two groups and a t-test](#1-two-groups-and-a-t-test)
- [2. Several groups, repeat readings, one control](#2-several-groups-repeat-readings-one-control)
- [3. Dose response and EC50](#3-dose-response-and-ec50)
- [4. Keep typing in Excel](#4-keep-typing-in-excel)
- [5. A figure of two panels, then again on new data](#5-a-figure-of-two-panels-then-again-on-new-data)
- [6. Peaks of a spectrum](#6-peaks-of-a-spectrum)
- [7. Several spectra above each other](#7-several-spectra-above-each-other)
- [Your data and backups](#your-data-and-backups)
- [When LabViz refuses](#when-labviz-refuses)
- [Report a problem](#report-a-problem)

## Install and first start

The [README](../README.md#install-windows) says where to get the setup file and how to check it. Start
**LabViz** from the Start menu. It opens on an empty table. The language can be changed at the top right.

To copy a table from this page, use the copy button in its corner. You can paste it into Excel first or
straight into LabViz.

Numbers pasted from Excel keep all the digits that Excel holds, also those its cells do not show. This
needs the installed program, and Excel still open; in a browser you get the digits shown.

## 1. Two groups and a t-test

One column per group, one animal per cell, names in the first row.

```text
Control	Treated
12.1	15.4
11.4	14.1
13.0	16.8
12.6	15.9
10.9	13.7
12.3	16.2
```

1. On the start screen, press Ctrl+V. The figure is there at once: every value as a point, with mean
   and SD.
2. Under **Statistical test**, choose **Welch's t-test**. The bracket with its p-value appears on the
   figure.
3. For a slide, click **Copy figure** and paste. For a file, click **Save chart**, open **Results and
   downloads** below the figure and choose **Download PNG**, **Download SVG** or **Download PDF**.

![The two groups as points with mean and SD, and a bracket with p = 0.0004](guide/two-groups.en.png)

| You should see | |
| --- | --- |
| Mean | Control 12.05, Treated 15.35 |
| Line under the figure | t(8.489) = −5.597, p = 0.0004, n = 6, 6 |
| Mean difference | −3.3 (95% CI −4.646 to −1.954) |

The difference is the first group minus the second. **Error bars** switches between SD, SEM and 95% CI,
**Marks on the figure** between p-value and stars. The results also hold a sentence for your methods
section.

## 2. Several groups, repeat readings, one control

Five mice per group, each measured three times. A row holds one mouse of each group, and its three
readings stand side by side under the same name.

```text
Vehicle	Vehicle	Vehicle	Drug 1	Drug 1	Drug 1	Drug 10	Drug 10	Drug 10
40.0	41.6	42.1	39.4	38.1	39.8	26.2	24.7	24.4
45.4	44.1	45.8	37.2	35.7	35.4	20.5	21.9	20.3
39.2	37.7	37.4	41.5	42.9	41.3	28.3	29.0	26.8
42.5	43.9	42.3	37.3	38.0	35.8	22.0	23.6	24.1
47.3	48.0	45.8	39.0	40.6	41.1	26.4	25.1	26.8
```

1. Press Ctrl+V on the start screen.
2. Under **Statistical test**, choose **One-way ANOVA, Dunnett**. It compares each group with the one
   marked **Control** under **Groups**, here the first.
3. Look at n: it says 15, but there are only five mice. Click the line above the table (**Column ·
   Separate experimental units**) and set **Replicate columns** to **Technical repeats of one unit**.
   LabViz now averages the readings of each mouse first.

![Three groups with n = 5 (15 readings) under each name, and brackets against the control](guide/repeats.en.png)

| | Every reading counted | Every mouse counted |
| --- | --- | --- |
| n | 15, 15, 15 | 5, 5, 5 |
| ANOVA | F(2, 42) = 175.3, p < 0.0001 | F(2, 12) = 55.06, p < 0.0001 |
| Drug 1 − Vehicle | −4, p = 0.0006 | −4, p = 0.0861 |
| Drug 10 − Vehicle | −18.2, p < 0.0001 | −18.2, p < 0.0001 |

The effect of Drug 1 looked certain only because each mouse was counted three times. To compare every
pair of groups instead, choose **One-way ANOVA, Tukey-Kramer**.

## 3. Dose response and EC50

Doses in the first column. The three columns with the same name are three independent experiments.

```text
Dose	Drug A	Drug A	Drug A
0.1	2.1	3.4	1.2
0.3	4.0	5.1	6.2
1	14	17	12
3	37	41	34
10	70	66	73
30	88	91	86
100	96	99	97
```

1. Press Ctrl+V on the start screen. The doses stand on the X axis, each experiment as a point.
2. On the right, open **Curve** and set **Fit model** to **4-parameter logistic (4PL)**. The dose axis
   becomes logarithmic.

![The dose-response curve with its table of fit parameters](guide/dose-response.en.png)

| Parameter | Estimate ± SE | 95% CI |
| --- | --- | --- |
| Bottom | 0.94752 ± 1.2566 | −1.7037 to 3.5987 |
| Top | 100.1 ± 1.7507 | 96.41 to 103.8 |
| EC50 | 4.9099 ± 0.27382 | 4.3321 to 5.4876 |
| Hill | −1.1368 ± 0.068968 | −1.2823 to −0.99125 |

- Hill is negative for a rising curve. Prism gives it the opposite sign
  ([details](STATISTICS.md#where-results-differ-from-graphpad-prism)).
- If your three columns are wells of one plate, set **Replicate columns** to **Technical repeats of one
  unit**, as in recipe 2.
- A table that opens as groups when it is a curve is turned with the line above it: click it and choose
  **XY**.

## 4. Keep typing in Excel

This needs the installed program.

1. Paste the table of recipe 1 into Excel, save it as `growth.xlsx` and leave it open.
2. In LabViz, click **Empty table**, then **Link workbook**, and choose the file.
3. Choose **Welch's t-test**.
4. In Excel, change 13.0 in row 4 to 11.0, add a row 8 with 11.8 and 15.0, and save.
5. LabViz notices and lists what changed, with the results before and after. Nothing moves until you
   click **Take over**.

![The notice lists one changed cell, one added row, and n, difference and p before and after](guide/linked-workbook.en.png)

| | Before | New data |
| --- | --- | --- |
| n | 6, 6 | 7, 7 |
| Mean difference | −3.3 | −3.571 |
| Welch's t-test | t(8.489) = −5.597, p = 0.0004 | t(9.654) = −7.292, p < 0.0001 |

LabViz only reads the workbook and never writes to it.

## 5. A figure of two panels, then again on new data

**Two charts in one project**

1. Do recipe 3 and click **Save chart**.
2. Click **Clear table** and choose **Column** above it. Click the first cell and paste the table of
   recipe 1.
3. Click **Raw points** under the figure, choose **Welch's t-test** and click **Save chart**.

**The figure**

4. Open **Figures**. Set **Panel count** to 2, **Chart for panel A** to the raw points and **Chart for
   panel B** to the XY chart.
5. Open **Figure appearance and shared axes**. Set **Canvas width preset** to **Journal · 183 mm** and
   **Fit parameter table** to **Leave out**.
6. Click **Save new layout revision**. **No layout problems found** under the figure means that text and lines
   passed the size check. **Download figure PDF** gives a page 183 mm wide.

A notice says that some panels use historical data revisions. That is expected here, because the panels
come from two tables.

![Panel A with the two groups, panel B with the dose-response curve](guide/two-panels.en.png)

**The same figure next week**

7. Open **Outputs** and choose the figure under **Saved figure for template / output**. Give the
   template a name and click **Save figure as template**.
8. Save these two tables as Excel files. New data need the same column names as the old.

```text
Control	Treated
11.8	14.6
12.4	15.1
11.1	13.9
12.9	16.0
12.2	14.2
11.5	15.7
```

```text
Dose	Drug A	Drug A	Drug A
0.1	1.8	2.9	2.2
0.3	3.5	4.4	5.6
1	10	13	11
3	29	33	27
10	61	58	65
30	84	87	82
100	95	98	94
```

9. Click **Choose new data** for A and for B and pick the files, then **Compare with new data**.
10. Read the table of changes, then click **Create figure from new data**. The old figure stays. The new
    one is the first entry under **Figures**, **Saved layouts**.

![Before and new data side by side](guide/template.en.png)

| | Before | New data |
| --- | --- | --- |
| Mean difference | −3.3 | −2.933 |
| P, Welch's t-test | 0.00041 | < 0.0001 |
| EC50 | 4.91 (4.332 to 5.488) | 6.815 (6.024 to 7.605) |

## 6. Peaks of a spectrum

One curve: the wavelength in the first column, the reading in the second.

```text
Wavelength	Absorbance
400	8.0
410	8.4
420	8.4
430	9.5
440	14.7
450	25.2
460	43.3
470	62.1
480	68.4
490	60.8
500	44.3
510	27.5
520	17.9
530	15.8
540	22.2
550	34.9
560	51.0
570	71.8
580	87.0
590	93.9
600	87.2
610	72.4
620	51.7
630	35.3
640	22.9
650	15.7
660	10.5
670	10.9
680	10.9
690	11.0
700	9.8
```

1. Press Ctrl+V on the start screen. The readings are drawn along the wavelength.
2. In the row of chart types, click **Peaks**. LabViz finds the peaks and fits them together with the
   baseline under them.
3. Choose the **Peak shape** and the **Baseline** below. To add a peak that was not found, click **Add a
   peak on the figure** and then its place. **Range of X to fit** leaves out what lies beside it.

![Two filled peaks on their baseline, with the residuals under them](guide/peaks.en.png)

| Peak | Centre ± SE | FWHM ± SE | Area ± SE |
| --- | --- | --- | --- |
| 1 | 480.04 ± 0.16 | 45.06 ± 0.45 | 2901 ± 33 |
| 2 | 590.04 ± 0.14 | 60.62 ± 0.37 | 5432 ± 38 |

State the peak shape with every area. [How peaks are fitted, and when their errors hold](STATISTICS.md#peaks).

## 7. Several spectra above each other

One column for each spectrum, all over the same X. This is one sample at three times.

```text
Raman shift	Untreated	1 h	24 h
1200	6.8	6.4	5.6
1220	6.6	5.5	5.4
1240	6.5	7.0	7.2
1260	8.7	9.4	10.0
1280	14.3	15.3	19.3
1300	23.9	29.8	34.8
1320	36.9	45.9	55.9
1340	46.4	59.6	71.6
1360	46.0	59.5	71.0
1380	36.7	46.5	56.3
1400	23.7	29.9	35.4
1420	13.1	15.7	18.6
1440	8.0	8.8	9.8
1460	6.8	6.7	7.4
1480	6.3	6.0	6.6
1500	6.8	6.9	8.1
1520	10.6	12.8	16.7
1540	25.5	29.9	36.0
1560	53.9	56.8	58.8
1580	81.6	76.1	65.3
1600	81.4	67.2	48.7
1620	54.7	40.1	24.7
1640	25.2	18.6	11.2
1660	10.5	8.4	8.4
1680	6.6	6.1	6.3
1700	5.8	6.5	5.9
1720	5.7	5.6	6.1
```

1. Press Ctrl+V on the start screen.
2. In the row of chart types, click **Offset curves**. Each curve stands above the one before, at a step at
   which none touches the next. The step is written beside the axis; **Step between curves** changes it.
3. Tick **Peaks**. Each curve is fitted by itself, as in recipe 6, and the centres stand over its peaks.
4. Open **Results** for the widths, the areas and the errors.

![Three spectra above each other, named at their ends, with the centre of each peak](guide/spectra.en.png)

| Spectrum | First peak, centre ± SE | Second peak, centre ± SE |
| --- | --- | --- |
| Untreated | 1349.71 ± 0.23 | 1590.13 ± 0.10 |
| 1 h | 1350.18 ± 0.23 | 1584.11 ± 0.16 |
| 24 h | 1349.96 ± 0.21 | 1575.05 ± 0.20 |

The first peak stays where it is; the second moves down by 15 in a day.

## Your data and backups

Everything is kept on this computer, in `%LOCALAPPDATA%\LabVizDesktopPreview`. Uninstalling leaves it
there.

**Every day.** While LabViz is open it copies your saved work once a day and keeps the last seven copies.
To go back to one, open **Settings**, and under **Daily backup** click **Go back…**. What you have now is set
aside, not deleted. **Change…** puts the copies on another drive, where they also survive a broken disk.
Drafts are not in them.

**By hand.** Open **Settings**, **Back up and restore everything**, and click **Back up to a folder…** to keep
the backup on another drive, or **Back up data and drafts** to keep it with the data of LabViz. LabViz
restarts its services for a moment and then says where the backup is. Linked workbooks are not in it, but the
places where they lie are: keep that in mind before you give a backup to somebody else.

To go back to it, choose it in the list or click **Restore from a folder…**, on this computer or another. The
backup becomes a copy beside your current data. Exit LabViz and open it again to work with that copy. What
you had before is kept: **Use original profile on next launch** returns to it.

**One project.** **Save as file** in the menu at the top right writes a project as one `.labviz` file, with its
tables, their history, the charts and the figures. **Open file** on the start screen makes a project of it, on this
computer or another. LabViz computes everything again and says so if a number comes out differently.

**Deleted by mistake.** A deleted project waits for 30 days under **Projects**, **Recently deleted**.

Work saved in an older LabViz opens in a newer one, but not always the other way round. Make a backup
before you go back to an older version. What it cannot open stays as it is and opens again in the newer one.

## When LabViz refuses

The message says where and why, and what to do. For example, with `n/a` in a cell:

> Row 3, Treated: “n/a” stands for no value. It is the only such cell.

**Empty this cell** beside it does that. Never type 0 for a missing value. LabViz then counts one value
less: n = 6, 5.

## Report a problem

Open **Help** and go to **Report a problem**. You can read the whole report before you use it: versions,
settings and the last errors, but no data, names or file paths. Click **Copy** or **Save as a file**, then
**Open the form on GitHub**. The form is public, so describe the problem with made-up numbers.

How each number is computed is described in [How LabViz computes its statistics](STATISTICS.md).
