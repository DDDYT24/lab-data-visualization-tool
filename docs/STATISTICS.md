# How LabViz computes its statistics

[English](STATISTICS.md) · [简体中文](STATISTICS.zh-CN.md)

This page says what is computed behind every number LabViz shows: the method, its options and
defaults, what happens to missing and excluded values, and what the result is checked against. The
code is in [`V2.0/api/labviz_api/engine`](../V2.0/api/labviz_api/engine). LabViz shows the assumptions
of a test beside it; whether they hold, and whether the design is sound, is for you to judge.

- [What enters a calculation](#what-enters-a-calculation)
- [Summaries and error bars](#summaries-and-error-bars)
- [Tests](#tests)
- [Comparisons after a test](#comparisons-after-a-test)
- [Checks of assumptions](#checks-of-assumptions)
- [Counts](#counts)
- [Survival](#survival)
- [Curve fits](#curve-fits)
- [Peaks](#peaks)
- [Comparing two EC50s](#comparing-two-ec50s)
- [Area under the curve and normalisation](#area-under-the-curve-and-normalisation)
- [Charts made from an imported file](#charts-made-from-an-imported-file)
- [Where the answer keys come from](#where-the-answer-keys-come-from)
- [Where results differ from GraphPad Prism](#where-results-differ-from-graphpad-prism)

## What enters a calculation

**The unit.** A test reads one value for each experimental unit unless you choose samples or single
readings. Several readings of a unit are averaged first, and only if they are declared as technical
repeats of one sample at one time; otherwise LabViz refuses rather than guess. A new chart
summarises experimental units if every value names one, else samples if every value names one, else
readings.

**Excluded values.** An excluded value enters no summary, test or fit. It is listed with its reason in
the stored result.

**Missing values.** Nothing is filled in. A chart is refused while a value that was not observed
(missing, failed, below detection and so on) is still included; exclude it and give the reason.
A paired test needs both readings of every sample. With repeated measures, a unit without a reading
at some levels stays in, and the mixed model is fitted. For count tables and survival tables see
those sections.

**Sides.** The t-tests, the Wilcoxon and Mann-Whitney tests, the correlations and Dunnett's
comparisons are two-sided by default and can be one-sided. Everything else is two-sided only.

**Confidence.** 95 % by default; for tests, fits and survival anything from 50 % to 99.9 %.

**Effect sizes.** LabViz reports estimates on the scale of the data with a confidence interval, as
named in each section. It computes no standardised effect size such as Cohen's d or η².

## Summaries and error bars

*n* is the number of units summarised. Error bars need at least two.

| Choice | Centre | Bars |
| --- | --- | --- |
| Mean, median | mean or median | none |
| Mean ± SD | mean | sample standard deviation, divisor *n* − 1 |
| Mean ± SEM | mean | SD / √*n* |
| Mean with 95 % confidence interval | mean | *t*(0.975, *n* − 1) × SEM |
| Median with interquartile range | median | 25th to 75th percentile |

New strip, bar and violin charts show mean ± SD, or the mean alone if a group has fewer than three
values. Box plots show no summary beside the box unless you choose one.

**Tables of means.** Where the table already holds a mean with its SD, SEM or 95 % interval, and perhaps
*n*, LabViz draws what is given and says so under the chart. A 95 % interval is given as its half width.
With *n*, one kind of error is worked out from another by the formulas above; a mean with *n* = 1 then has
no error bar. Without *n*, only the given kind can be shown. Scaled to a control, means and errors are divided
by the control mean, and the error of the control itself is not included. The single values are not known, so there are no
tests, no points beside the mean and no violins, box plots or areas under the curve.

- **Quartiles** interpolate at rank 1 + (*n* − 1)*p* (R's type 7), also in box plots. Whiskers reach the
  furthest reading within 1.5 interquartile ranges of the box.
- **Violins** are a Gaussian kernel density of the readings. The bandwidth is SD × *n*^(−1/5) unless you
  set it, and the outline runs three bandwidths past the lowest and highest reading. A violin needs
  three readings.

## Tests

Differences are the first group minus the second; paired readings are the second minus the first.
Values that do not vary are refused.

| Test | What is computed | Estimate and interval | Fewest values |
| --- | --- | --- | --- |
| One-sample t | *t* against a given value (0 unless set) | mean, *t* interval | 2 |
| Welch's t | *t* with separate variances and Welch's degrees of freedom | difference of means, *t* interval | 2 per group |
| Student's t | *t* with the pooled variance | difference of means, *t* interval | 2 per group |
| Paired t | one-sample *t* on the differences | mean difference, *t* interval | 2 pairs |
| Wilcoxon signed-rank (paired, or against a value) | rank sum *V* of the positive differences | Hodges-Lehmann estimate and interval | 1 |
| Mann-Whitney | *W*, the *U* of the first group | Hodges-Lehmann shift and interval | 1 per group |
| One-way ANOVA | *F* with the pooled variance | see comparisons | 2 per group |
| Welch's ANOVA | *F* with separate variances | see comparisons | 2 per group |
| Kruskal-Wallis | *H*, corrected for ties, on groups − 1 degrees of freedom | see comparisons | 1 per group |
| Two-way ANOVA | *F* for groups, factor B and interaction; Type III sums of squares, error pooled over the cells | see comparisons | 1 per cell, more values than cells |
| Repeated-measures ANOVA | *F* for the repeated factor and, with several groups, for groups and interaction; Type III | see comparisons | 2 units per group |
| Mixed model | the same terms when readings are missing | see comparisons | 2 units per group |
| Pearson | *t* = *r*√(*n* − 2)/√(1 − *r*²) | *r*, Fisher-*z* interval from 4 pairs | 3 pairs |
| Spearman | Pearson's *r* of the ranks | ρ, no interval | 3 pairs |

**Rank tests.** With fewer than 50 values (in each group, for Mann-Whitney) the p-value is exact, also
with ties. From 50 on it is the normal approximation with the correction for ties and for
continuity. In the exact signed-rank test, zero differences are ranked with the others and then left
out of the sum; in the approximation they are removed first. An exact interval cannot reach every
confidence level, so the level it does reach is reported with it.

**Repeated measures.** The repeated factor is factor B if you mapped it, otherwise x. Its *F* and that
of the interaction carry the Greenhouse-Geisser correction on both degrees of freedom. The effect of
the groups is tested on each unit's mean reading.

**Mixed model.** Chosen by LabViz, and named in the result, when a unit has no reading at some level.
Every combination of group and level has its own mean, each unit a random intercept; the variances
are estimated by REML. The tests are Type III with the covariance and degrees of freedom of Kenward
and Roger (1997), in the form given by Halekoh and Højsgaard (2014). It assumes that readings are
missing at random and equally correlated within a unit (sphericity); no Greenhouse-Geisser
correction is applied.

**Spearman.** Up to 9 pairs without ties the p-value counts every permutation. Otherwise it comes
from *t* = ρ/√((1 − ρ²)/(*n* − 2)).

A chart over x refuses a comparison of groups that would pool several x values. Filter to one x, or
compare areas under the curve.

## Comparisons after a test

None is made unless you choose it.

| Comparison | After | What is compared | p-value and interval |
| --- | --- | --- | --- |
| Tukey-Kramer | one-way ANOVA | every pair of groups | studentized range, pooled variance |
| Dunnett | one-way ANOVA | each group minus the control (the first group unless you name one) | multivariate *t*, integrated without random numbers |
| Games-Howell | Welch's ANOVA | every pair of groups | studentized range, separate variances, Welch's degrees of freedom for each pair |
| Dunn | Kruskal-Wallis | every pair of groups | *z* of the mean ranks with the correction for ties; no interval |
| Levels within each group | two-way ANOVA | every pair of factor-B levels | *t* on the error of the ANOVA |
| Groups at each level | repeated measures | every pair of groups | *t* on the error of that level alone, units − groups degrees of freedom |
| Levels within each group (all pairs, or against the first) | repeated measures | two levels of the same units | *t* on the units' own changes, their variance pooled over the groups; with one group, the paired t-test |

After the mixed model, the last two use the fitted model, one error for all levels, and
Kenward-Roger degrees of freedom for each comparison.

**Dunnett in charts saved by LabViz 2.6 and earlier.** Their p-values are right. Their 95 % intervals
are off by less than 1 % of their width, but some 99 % intervals are many times too wide. A saved chart
keeps its numbers; open it and save it again to get exact ones.

**Adjustment.** Tukey, Dunnett and Games-Howell adjust by their own distribution. Dunn's comparisons
and those after a two-way ANOVA or repeated measures are adjusted together by Holm (the default),
Šidák, Bonferroni or Benjamini-Hochberg. Holm and Benjamini-Hochberg adjust only p-values, so their
intervals take Bonferroni's level. The unadjusted p-value is stored too.

## Checks of assumptions

They are shown beside a test and never choose it.

- **Shapiro-Wilk** (Royston's algorithm) on each group, each cell of a two-way ANOVA, or the paired
  differences, with 3 to 5000 values that are not all equal.
- **Brown-Forsythe**, Levene's test about the medians, across independent groups or cells with at
  least two values each.

Repeated measures and correlations have neither.

## Counts

A table holds one group per column and one outcome per row. Every cell needs a whole number, zero
included; an empty cell is refused, and so is a group or outcome with a total of zero.

- **Pearson's chi-square** is the default. On 2 × 2 tables it carries Yates's continuity correction. The
  result is marked when an expected count is below 1 or more than 20 % are below 5.
- **Fisher's exact test** is two-sided: the hypergeometric distribution for 2 × 2 tables up to a total of
  1024, and all permutations for larger tables up to a total of 7. Beyond that LabViz refuses and
  names the chi-square test.

A count struck out in a Prism file has no value, so the table is refused, unless the whole group or
outcome was struck out; that one is then left out. LabViz computes no odds ratio or relative risk.

## Survival

One row per subject: time, event (1) or censored (0), group. A subject with a value that was struck
out is left out from the start.

- **Kaplan-Meier.** The survival after each time, with subjects censored at the time of an event still
  counted as at risk. The confidence band is log-log and asymmetrical; it ends where survival
  reaches 0, where that interval is undefined.
- **Median survival** is the first time at which survival falls to 50 % or below. If the curve is flat at
  50 %, it is the middle of that stretch, and the note under the chart names the stretch. Its interval is read from the band in the same way.
- **Log-rank** compares all groups (2 to 100) at once: chi-square on groups − 1 degrees of freedom, with
  the hypergeometric variance for tied events. LabViz computes no hazard ratio.

## Curve fits

Least squares on the measured scale, every point with the same weight unless you weigh a line by the
errors of a table of means (below).

| Model | Equation | Parameters reported |
| --- | --- | --- |
| Straight line | y = Intercept + Slope·x | Slope, Intercept |
| Quadratic, cubic | y = B0 + B1·x + B2·x² (+ B3·x³) | B0 to B2 or B3 |
| Logarithmic | y = a + b·ln x | a, b |
| Power | y = a·x^b | a, b |
| Dose-response, 4PL | y = Bottom + (Top − Bottom) / (1 + (x/EC50)^Hill), Top above Bottom | Bottom, Top, EC50, Hill |
| Michaelis-Menten | y = Vmax·x / (Km + x) | Vmax, Km |
| One-phase decay | y = Plateau + Span·e^(−kx) | Plateau, Span, k, t½ = ln 2 / k |
| One-phase growth | y = Plateau − Span·e^(−kx) | Plateau, Span, k, t½ |

- Hill is positive for a falling curve and negative for a rising one.
- Declared technical repeats at one x are averaged. Every other reading is a point of its own.
- Standard errors come from the Jacobian at the solution and the residual variance RSS/(*n* − *p*).
  Intervals are estimate ± *t* × SE, so they are symmetrical; t½ gets its error from that of k.
- AIC counts the residual variance as a parameter.
- A fit needs more points than parameters and at least as many different x values as parameters. No
  model takes a negative x except the straight line and the polynomials; the logarithmic and the power
  curve also refuse an x of zero.
- LabViz refuses a fit that does not converge, whose parameters the data cannot tell apart, or that
  ends at the edge of what a parameter may be.
- **Not determined by the data.** A fit can converge and still say little about one of its numbers, for
  example about an EC50 above the highest dose. LabViz names such a parameter in the legend, under the
  chart, in the table of parameters and in the exported caption and methods. The rule looks at the error
  at 95 % (*t* × SE), whatever interval is shown. It is too large when it is more than
  - Bottom, Top and Plateau: the distance between the two levels of the fitted curve;
  - EC50: a factor of ten, judged on the logarithmic scale on which it is fitted;
  - Hill, Span, Vmax, Km, k and t½: the estimate itself, so that the interval reaches zero.

  A rate has a second rule. Where the curve has all but reached its plateau at the second *x*, any faster
  rate may fit as well: k and t½ are not determined when an endless rate passes the F-test at 5 % against
  the fitted one, and neither is Span when no reading was taken at zero.

  The numbers are still reported. A fit without this note can be wrong too: where the readings cover
  only a part of the curve, noise can look like a plateau of its own.

**Straight line, polynomials, logarithmic and power curve.** R² = 1 − RSS / Σ(y − ȳ)², on the measured
scale; there is none where all y are equal. No parameter is called undetermined: a slope that may be zero
is a finding. For these five models LabViz can also show

- a **band** at each x: for the mean, *t* × SE of the curve there, or for one new value, with the residual
  variance added. For the power curve the error of the curve comes from the Jacobian. Neither is a band
  for the whole line at once;
- the **equation** beside the curve, with four digits, or with more where four would not draw the same
  curve to within 1 % of its height.

**Weights.** Where the table gives each mean with its error, these five lines can weigh every mean by
1/error². The error is the SEM if *n* is given and above 1 for every mean, else the error as the table gives it. Only
the ratios of the errors count: the scatter around the line still sets the standard errors, as in R's
`lm(weights = )` and `nls(weights = )`. R² is then 1 − Σ*w*(y − ŷ)² / Σ*w*(y − ȳ)², with the weighted mean ȳ.
A mean without an error, or with an error of zero, is refused, and there is no band for one new value,
because its weight is not known.

The power curve is fitted as it is, not as a straight line through logarithms, which would weigh small
values more. LabViz does not choose the order of a polynomial and does not compare two slopes.

The line drawn with a Pearson correlation is the ordinary least-squares line.

## Peaks

One curve at a time, up to 20,000 points and 20 peaks. All peaks and the baseline under them are fitted
together by least squares, every point with the same weight. A chosen range of X leaves the points outside it
out of the fit; they are still drawn, and the caption states the range. In a chart of offset curves each curve
is fitted by itself, with the same numbers as alone; the offset moves only the drawing.

| Shape | Height *h*, centre *c*, full width at half maximum *w*, u = (x − c)/w | Area |
| --- | --- | --- |
| Gaussian | h·e^(−4 ln 2·u²) | 1.0645·h·w |
| Lorentzian | h / (1 + 4u²) | 1.5708·h·w |
| Pseudo-Voigt | η·Lorentzian + (1 − η)·Gaussian of the same width, 0 ≤ η ≤ 1 | the same mixture of both areas |

- **State the shape with every area.** Two shapes can leave nearly the same residuals and areas that
  differ by a third or more, because the tails of a Lorentzian reach far out.
- **Baseline:** level, a line, or a curve. The curve is a polynomial of degree 1 to 5; a higher degree is
  taken when it lowers the AIC by more than 10. The result states the degree. The baseline is never
  subtracted beforehand: that takes the tails of the peaks with it and makes the areas too small.
- **Finding:** a maximum is a peak when it stands out by more than noise alone would, and by at least 2 %
  of the range of the data, at some width of Gaussian smoothing. The noise is measured where the curve is
  quietest when neighbouring readings are related, and from reading to reading otherwise. The smoothing only
  finds peaks; the fit uses the data as they are.
  - Only peaks that point up and have their maximum inside the data are found. A shoulder without a maximum
    of its own is not: add it by hand.
  - One or two readings that stand alone, as a cosmic ray leaves them, are not taken for a peak, though they
    stay in the fit. A peak only two points wide can be missed for the same reason.
  - Noise that was smoothed before it came here looks like small peaks. Beside real peaks it is mostly told
    apart; a curve that holds nothing else can still be given some. Where peaks stand close together in
    such data, or are narrower than about 12 points, those below a quarter of the range can be missed: add
    them by hand.
- **Looking again:** where the fit of the found peaks leaves a pattern, a peak may have been missed beside a
  larger one, or left out for a baseline that bends in its place. Those left out are tried once more, and up to
  two are added where the residuals ask for them. That is kept only when
  - at most a quarter of the residual sum of squares is left;
  - every peak has a maximum of its own in the fitted curve, so that one with a tail is not split; and beside
    every maximum the data come down as well, by 2 standard errors or more, so that a step or a flat top is not
    followed by peaks;
  - the pattern is gone, unless only peaks came back that had been found at first, in data that were not smoothed.

  Otherwise the first fit stands, with its warning. Of 34,120 maxima in 3,750 simulated chromatograms (4 to 6
  Gaussian peaks, two fits each), 35 were missing, all of them with the warning.
- **A peak has to show in the data.** It does not when its height is less than about 4 standard errors or
  its area less than 2, when the fit moves it by more than its own width and 5 % of the range of x or onto a peak that is there already, or when
  one peak explains it and a neighbour closer than one width as well (the AIC rises by no more than 10). A
  found peak that does not show is left out; for one placed by hand the fit is refused with its place. A
  peak whose centre ends at the edge of the data is refused too: its area would be a guess.
  - A peak placed by hand while others are left out is judged by the residuals around it. Its standard
    errors still count all residuals, those of the peaks left out as well, and its baseline runs through
    them: its area is not right before its neighbours are fitted too.
- Standard errors come from the Jacobian at the solution and RSS/(*n* − *p*); that of the area takes the
  correlation of height, width and mixture into account. A mixture that ends at 0 or 1 is held there.
- **The errors hold for a baseline that the polynomial can follow.** Three overlapping pseudo-Voigt peaks,
  200 simulated spectra for each baseline, areas within 2 standard errors of the truth (95 % would be right):

  | True baseline under the peaks | First, second and third peak |
  | --- | --- |
  | level, line or parabola | 95 to 98 % |
  | falling exponentially to 1/e over 0.4 of the range of x | 90, 40 and 73 % |
  | the same over 0.17 of the range | 32, 38 and 43 % |
  | the same over the whole range, twice as high | 45, 92 and 80 % |
  | a part of a sine wave | 60, 24 and 26 % |

  None of these fits showed a pattern in its residuals. Where wide peaks cover most of the baseline, record
  it without the sample, or compare areas between spectra that were fitted the same way.
- **Residuals with a pattern** (Durbin-Watson ratio more than 5 standard errors below 2) are named under
  the figure and in its caption. The baseline or the shape does not suit the data, a peak is
  missing, or the readings were smoothed, and the errors are larger than stated.

## Comparing two EC50s

One 4PL curve is fitted to each experimental unit. Welch's t-test then compares the log10 EC50s of
the units, two-sided. The estimate is the ratio of the geometric means, first group over second.

This needs two groups, a unit named on every value, two units per group and five different doses per
unit. If any of these is missing, or one unit's curve cannot be fitted, there is no p-value: LabViz
shows the EC50 of each group's own curve with its interval, and says why they were not compared.
Where the data of a unit [do not determine](#curve-fits) its EC50, the comparison is made and the note
says for how many units that holds.
Results saved by V2.6 and earlier may hold an extra sum-of-squares F test on pooled readings. They are
shown as they were saved; no new one is made.

## Area under the curve and normalisation

**Area under the curve.** Trapezoids between the measured times of each unit, above a baseline of zero
(the default), the unit's first reading, or a value you give. Areas below the baseline are negative
and are subtracted. Each unit gives one area, and the areas enter a test of two or more groups. All
units compared must have the same first and last time. A missing time in between is bridged by a straight
line and mentioned in the result.

**Normalisation to a control.** Every value is divided by the mean of the control in its batch if
batches are declared, otherwise by the mean of all control values, as fold change or percent.

## Histograms and heat maps

**Histogram.** All groups share the same bins, at multiples of the width. A value on a limit counts in the
bin above it. The width is yours, or 1, 2 or 5 times a power of ten: the one nearest to the median, over
the groups, of the smaller of the Sturges and Freedman-Diaconis widths. A width chosen so gives at most
about 150 bins and is at least 1 for whole numbers, which stand in the middle of bins 1 wide. A histogram
counts readings, not units, and shows their number or their percentage of the group.

**Heat map of a table.** Each cell is the mean of its readings; where units are summarised, the repeated
readings of a unit are averaged first. The scale runs from the smallest to the largest cell, or evenly to
both sides of 0 where there are values below and above it. Cells without a value are crossed.

**Heat map of correlations.** Pearson's r or Spearman's rho of each pair of columns, over the rows where
both have a value, at least three of them; the note gives the range of these n. A column whose values are
all the same has no correlation, and its cells are crossed. If a cell has several readings, their mean
enters. The scale always runs from −1 to 1. No p-values are given, as many pairs are looked at together.

## Charts made from an imported file

These have fits and error bars, but no tests. Rows with a missing value in a column that is needed
are left out; a fit reports how many.

- **Fits:** linear and polynomial (order 1 to 3) by least squares. Logarithmic uses ln x; exponential and
  power are straight-line fits to ln y, so values that are not positive are left out and counted.
  R² is computed on the measured scale.
- **Weighted fit:** weights 1/error², from a column of errors; rows whose error is not above zero are
  left out.
- **Robust fit (linear only):** Huber's method by iterated reweighting, tuning constant 1.345, scale from
  the median absolute deviation, at most 50 rounds. It has no band.
- **Bands:** 90, 95 (default) or 99 %. For the mean at each x, from Student's *t* or from 400 resamples of
  the residuals with a fixed seed; for linear and polynomial fits also for one future value
  (prediction), or for the whole line at once (Working-Hotelling).
- **Error bars:** SD, SE or a *t* interval of the values at the same x, if there are at least two, or a
  column of your own.
- **Heatmap:** Pearson correlations of each pair of columns, over the rows where both have a value.
- **Histogram:** bins by NumPy's `auto` rule.

The [V2.2 statistics contract](../V2.0/docs/STATISTICS_CONTRACT_V2.2.md) describes the bands and the
robust fit in more detail.

## Where the answer keys come from

The tests compare LabViz with numbers computed by R 4.6.2 from synthetic data. The R scripts are in
[`V2.0/api/scripts/answer_keys`](../V2.0/api/scripts/answer_keys), their output in
[`V2.0/api/tests/fixtures/answer_keys`](../V2.0/api/tests/fixtures/answer_keys).

| Result | R function (package) | Agreement the tests require (relative, unless noted) |
| --- | --- | --- |
| t-tests | `t.test` | 1e-8 |
| Wilcoxon, Mann-Whitney | `wilcox.test` | 1e-8; intervals and estimates of the approximation 1e-4 absolute |
| One-way ANOVA, Tukey | `aov`, `TukeyHSD` | 1e-8; Tukey's intervals 1e-5 absolute |
| Dunnett | `glht` (multcomp 1.4-32) | p 1e-3 absolute, intervals 0.5 % of their width, as R integrates at random; critical values also match the printed tables of Dunnett (1964) |
| Welch's ANOVA, Games-Howell | `oneway.test`, `games_howell_test` (rstatix 1.1.0) | 1e-8; intervals 1e-5 absolute |
| Kruskal-Wallis, Dunn | `kruskal.test`, `dunnTest` (FSA 0.10.1) | 1e-8 |
| Adjustments | `p.adjust`; Šidák from its formula | 1e-12 |
| Two-way ANOVA and comparisons | `Anova` (car 3.1-5), emmeans 2.0.5 | 1e-8 |
| Repeated measures and comparisons | `aov_car` (afex 1.5-1), emmeans 2.0.5 | 1e-8 |
| Mixed model and comparisons | `mixed` (afex 1.5-1), pbkrtest 0.5.5, lme4 2.1-0, emmeans 2.0.5 | 1e-5 or closer |
| Pearson, Spearman | `cor.test`; from 10 pairs or with ties `exact = FALSE` | 1e-8 |
| Shapiro-Wilk, Brown-Forsythe | `shapiro.test`, `leveneTest` (car 3.1-5) | 1e-8 |
| Fisher, chi-square | `fisher.test`, `chisq.test` | 1e-12 |
| Kaplan-Meier, log-rank | `survfit`, `survdiff` (survival 3.8-12) | 1e-9 |
| 4PL, per-unit EC50 ratio | `drm` (drc 4.0-0), `t.test` | 2e-3; p-value of the ratio 5e-3 |
| Michaelis-Menten, one-phase | `nls` | 2e-3 |
| Straight line, polynomials, logarithmic, with bands | `lm`, `predict` | 1e-9 |
| Power curve, with bands | `nls`, delta method | 1e-6 |
| The same lines weighted by 1/error² | `lm(weights = )`; power curve `nls(weights = )` | 1e-9; power curve 1e-6 |
| Peaks | `nls` with exact derivatives | 1e-6; residual sum of squares 1e-9 |
| Area under the curve | trapezoids written out in R | 1e-12 |
| Histogram | `hist`; the widths written out with `IQR` | counts equal; widths 1e-12; percentages 1e-9 |
| Heat map | `tapply`, `cor` with `pairwise.complete.obs` | 1e-9 |

The peaks are also checked against the certified values of NIST for
[Gauss1, Gauss2 and Gauss3](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), to 1e-6.

Two parts have no key from R. The error bars are checked against values worked out by hand. The fits of
charts made from an imported file are checked against
[synthetic cases](../V2.0/api/samples/v22/statistics_answer_keys.json) with known ranges for the
coefficients and R², not digit by digit.

## Where results differ from GraphPad Prism

Only differences that follow from the code and from GraphPad's own pages are listed, as those pages
stood on 23 December 2026. A difference you find that is not here is worth
[reporting](https://github.com/DDDYT24/lab-data-visualization-tool/issues).

| | LabViz | Prism |
| --- | --- | --- |
| Quartiles | rank 1 + (*n* − 1)*p* | rank (*n* + 1)*p* ([percentiles](https://www.graphpad.com/guides/prism/latest/statistics/stat_percentiles_and_the_median.htm)) |
| Violin outline | runs three bandwidths past the data | ends at the lowest and highest value ([violin plots](https://www.graphpad.com/guides/prism/latest/user-guide/graphing-box-and-whisker-and-v.htm)) |
| Mann-Whitney | exact below 50 values in both groups | exact if the smaller group has up to 100 ([Mann-Whitney](https://www.graphpad.com/guides/prism/latest/statistics/how_the_mann-whitney_test_works.htm)) |
| Wilcoxon signed-rank | exact below 50 pairs; zero differences as described above | exact below 200 pairs; you choose how zero differences are handled ([Wilcoxon](https://www.graphpad.com/guides/prism/latest/statistics/how_the_wilcoxon_matched_pairs_test_works.htm)) |
| Dunn | Holm unless you choose otherwise | p-value times the number of comparisons ([Dunn](https://www.graphpad.com/guides/prism/latest/statistics/stat_how_the_dunn_method_for_nonpar.htm)); choose Bonferroni in LabViz for the same |
| Spearman | exact up to 9 pairs without ties; no interval | exact up to 17 pairs, ties included; an approximate interval above 10 pairs ([correlation](https://www.graphpad.com/guides/prism/latest/statistics/stat_interpreting_results_correlati.htm)) |
| Repeated measures with missing readings | Kenward-Roger degrees of freedom | the same method is offered since 11.2.0; earlier versions use another one, which GraphPad calls reliable only for balanced, complete data ([release notes](https://www.graphpad.com/updates/prism-11-2-0-release-notes), [degrees of freedom](https://www.graphpad.com/guides/prism/latest/statistics/stat_denominator-df-mixed-model.htm)) |
| Survival band | log-log | log-log is recommended; the symmetrical band offered for older files differs ([survival choices](https://www.graphpad.com/guides/prism/latest/statistics/stat_analysis_choices_for_survival.htm)) |
| Sign of the Hill slope | positive for a falling curve | negative for a falling curve ([equation](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_dr_inhibit_variable.htm)) |
| Interval of an EC50 | symmetrical | symmetrical, or asymmetrical by profile likelihood, which GraphPad recommends for an EC50 ([EC50 intervals](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_why_prism_fits_the_logec50_rat.htm)) |
| Comparing two EC50s | one curve per experimental unit, then Welch's t-test | GraphPad's example compares two fits to all the data with an extra sum-of-squares F test ([example](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_example_global_nonlin.htm)) |
| Area under the curve | one area per unit; what lies below the baseline is subtracted | peaks below the baseline, and those lower than 10 % of the range of Y, are ignored unless you change it; replicates give one area with an error ([area under the curve](https://www.graphpad.com/guides/prism/latest/statistics/stat_area_under_the_curve.htm)) |

The two-way ANOVA with cells of different sizes does not differ in kind: Prism reports
[Type III sums of squares](https://www.graphpad.com/guides/prism/latest/statistics/how_prism_computes_two-way_anova.htm)
too when it is given the single values.
