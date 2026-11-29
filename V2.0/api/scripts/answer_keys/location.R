# Answer keys for the location tests of M4a: one sample, two groups and paired.
# Run from V2.0/api:  Rscript scripts/answer_keys/location.R
# Writes tests/fixtures/answer_keys/location.json. R is only the answer key: no code is copied.
source(file.path("scripts", "answer_keys", "common.R"))

r01 <- reference("R01_two_groups_unpaired")
r02 <- reference("R02_two_groups_skewed")
r03 <- reference("R03_paired")
r04 <- reference("R04_paired_nonnormal")
r10 <- reference("R10_technical_repeats")
r19 <- reference("R19_normalised")

two <- function(data, group, value) {
  levels <- unique(data[[group]])
  list(x = data[data[[group]] == levels[1], value], y = data[data[[group]] == levels[2], value],
    groups = levels[1:2])
}
# A paired chart shows the change from the first time to the second, so x is the second reading.
paired <- function(data, id, condition, value) {
  levels <- unique(data[[condition]])
  first <- data[data[[condition]] == levels[1], ]
  second <- data[data[[condition]] == levels[2], ]
  second <- second[match(first[[id]], second[[id]]), ]
  list(x = second[[value]], y = first[[value]], groups = levels[1:2])
}

cases <- list()
add <- function(case, data, method, groups, test, ...) {
  cases[[length(cases) + 1]] <<- htest(case, data, method, groups, test, ...)
}

d <- two(r01, "group", "value")
add("R01 Welch", "R01", "welch_t", d$groups, t.test(d$x, d$y))
add("R01 Student", "R01", "student_t", d$groups, t.test(d$x, d$y, var.equal = TRUE))
add("R01 Mann-Whitney", "R01", "mann_whitney", d$groups, wilcox.test(d$x, d$y, conf.int = TRUE))
add("R01 Welch greater", "R01", "welch_t", d$groups, t.test(d$x, d$y, alternative = "greater"),
  alternative = "greater")
add("R01 Welch 90", "R01", "welch_t", d$groups, t.test(d$x, d$y, conf.level = 0.9), confidence = 0.9)

d <- two(r02, "group", "count")
# Rounded counts tie, so R uses the normal approximation with continuity correction.
add("R02 Mann-Whitney", "R02", "mann_whitney", d$groups, suppressWarnings(wilcox.test(d$x, d$y, conf.int = TRUE)))
add("R02 Welch", "R02", "welch_t", d$groups, t.test(d$x, d$y))

d <- paired(r03, "slice", "condition", "value")
add("R03 paired t", "R03", "paired_t", d$groups, t.test(d$x, d$y, paired = TRUE))
add("R03 Wilcoxon", "R03", "wilcoxon_paired", d$groups, wilcox.test(d$x, d$y, paired = TRUE, conf.int = TRUE))

d <- paired(r04, "mouse", "condition", "value")
add("R04 Wilcoxon", "R04", "wilcoxon_paired", d$groups, wilcox.test(d$x, d$y, paired = TRUE, conf.int = TRUE))
add("R04 paired t", "R04", "paired_t", d$groups, t.test(d$x, d$y, paired = TRUE))
add("R04 Wilcoxon greater", "R04", "wilcoxon_paired", d$groups,
  wilcox.test(d$x, d$y, paired = TRUE, conf.int = TRUE, alternative = "greater"), alternative = "greater")

# Technical repeats: the test is on the animal means.
means <- aggregate(value ~ animal + group, data = r10, FUN = mean)
means <- means[order(match(means$animal, unique(r10$animal))), ]
d <- two(means, "group", "value")
add("R10 Welch on unit means", "R10", "welch_t", d$groups, t.test(d$x, d$y))

treated <- r19[r19$condition == "Treated", "ratio"]
add("R19 one-sample t", "R19", "one_sample_t", list("Treated"), t.test(treated, mu = 1), mu = 1)
add("R19 Wilcoxon one sample", "R19", "wilcoxon_one_sample", list("Treated"),
  wilcox.test(treated, mu = 1, conf.int = TRUE), mu = 1)
# R19 normalised (M4d): each treated lane over the control of its blot, as in R19's figure, and
# over the mean of every control when no batch is declared; then against 1.
lane <- function(b, condition) r19$ratio[r19$blot == b & r19$condition == condition]
fold <- unname(sapply(unique(r19$blot), function(b) lane(b, "Treated") / lane(b, "Control")))
add("R19 normalised by blot, one-sample t", "synthetic", "one_sample_t", list("x"),
  t.test(fold, mu = 1), mu = 1, inputs = list(x = fold))
pooled <- treated / mean(r19$ratio[r19$condition == "Control"])
add("R19 normalised to the control mean, one-sample t", "synthetic", "one_sample_t", list("x"),
  t.test(pooled, mu = 1), mu = 1, inputs = list(x = pooled))

# Synthetic cases for the paths the reference data do not reach.
tx <- c(1, 2, 2, 3, 3, 3, 4, 5)
ty <- c(2, 3, 4, 4, 5, 6, 6, 7, 8)
add("ties, exact rank sum", "synthetic", "mann_whitney", list("x", "y"),
  wilcox.test(tx, ty, conf.int = TRUE), inputs = list(x = tx, y = ty))
px <- c(5, 6, 7, 8, 9, 10, 11, 12, 13)
py <- c(4, 6, 5, 7, 7, 8, 9, 9, 10)
# x is the second reading, as in a paired chart.
add("ties and a zero, exact signed rank", "synthetic", "wilcoxon_paired", list("first", "second"),
  wilcox.test(px, py, paired = TRUE, conf.int = TRUE), inputs = list(first = py, second = px))
lx <- round(sin(1:60) * 10 + 20, 1)
ly <- round(cos(1:55) * 10 + 18, 1)
add("normal approximation, rank sum", "synthetic", "mann_whitney", list("x", "y"),
  wilcox.test(lx, ly, conf.int = TRUE), inputs = list(x = lx, y = ly))
add("normal approximation, rank sum greater", "synthetic", "mann_whitney", list("x", "y"),
  wilcox.test(lx, ly, conf.int = TRUE, alternative = "greater"), alternative = "greater",
  inputs = list(x = lx, y = ly))
add("normal approximation, signed rank", "synthetic", "wilcoxon_one_sample", list("x"),
  wilcox.test(lx, mu = 20, conf.int = TRUE), mu = 20, inputs = list(x = lx))

write_keys("location", cases)
