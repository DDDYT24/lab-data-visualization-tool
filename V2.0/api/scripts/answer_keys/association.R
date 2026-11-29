# Answer keys for association and the assumption checks (M4d): Pearson with its Fisher-z interval;
# Spearman exact to n = 9 without ties (cor.test's default, AS 89 enumerating every permutation),
# else the t approximation (exact = FALSE). LabViz does not follow R's default from n = 10: its
# Edgeworth series reaches 0 in the tails (R18: p = 0 at rho 0.93, n = 12; kept as pDefault).
# Then the AS 89 exact tails themselves, Shapiro-Wilk, and Brown-Forsythe (car::leveneTest with
# center = median).
# Run from V2.0/api:  Rscript scripts/answer_keys/association.R
suppressPackageStartupMessages(library(car))
source(file.path("scripts", "answer_keys", "common.R"))

cases <- list()
add <- function(x) cases[[length(cases) + 1]] <<- x
correlation <- function(case, data, method, x, y, alternative = "two.sided", confidence = 0.95,
                        synthetic = FALSE) {
  run <- function(exact) suppressWarnings(cor.test(x, y, method = method, alternative = alternative,
    conf.level = confidence, exact = exact))
  test <- run(if (method == "spearman" && length(x) > 9) FALSE else NULL)
  record <- htest(case, data, method, list(), test, alternative = alternative,
    confidence = confidence, inputs = if (synthetic) list(x = x, y = y) else NULL)
  if (method == "spearman") record$pDefault <- run(NULL)$p.value
  record
}

r18 <- reference("R18_association")
add(correlation("R18 Pearson", "R18", "pearson", r18$predictor, r18$response))
add(correlation("R18 Pearson greater 90%", "R18", "pearson", r18$predictor, r18$response,
  "greater", 0.9))
add(correlation("R18 Spearman", "R18", "spearman", r18$predictor, r18$response))
add(correlation("R18 Spearman less", "R18", "spearman", r18$predictor, r18$response, "less"))
# n = 8 without ties (exact enumeration) and with ties (the t approximation).
x <- c(1.2, 2.4, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1)
y <- c(2.0, 1.1, 3.9, 3.0, 6.2, 5.5, 8.4, 7.1)
add(correlation("synthetic Spearman exact", "synthetic", "spearman", x, y, synthetic = TRUE))
add(correlation("synthetic Spearman ties", "synthetic", "spearman", x, round(y), synthetic = TRUE))
add(correlation("synthetic Pearson n = 4", "synthetic", "pearson", x[1:4], y[1:4], synthetic = TRUE))

# AS 89's exact tails: Pr[S >= q] (upper) and Pr[S < q] (lower, R passes q + 2), as cor.test calls it.
grid <- list()
for (n in 2:9) {
  top <- (n^3 - n) / 3
  qs <- unique(round(seq(0, top, length.out = min(40, top / 2 + 1)) / 2) * 2)
  for (q in qs) for (lower in c(FALSE, TRUE)) {
    grid[[length(grid) + 1]] <- list(n = n, q = q, lower = lower,
      p = .Call(stats:::C_pRho, q + 2 * lower, n, lower))
  }
}
add(list(case = "AS 89", data = "synthetic", method = "prho", grid = grid))

# Shapiro-Wilk per group, and Brown-Forsythe across the groups.
shapiro <- list()
spread <- list()
for (spec in list(c("R01_two_groups_unpaired", "group"), c("R06_all_pairs", "treatment"),
                  c("R07_unequal_variances", "group"), c("R11_distributions", "group"))) {
  d <- reference(spec[1])
  groups <- unique(d[[spec[2]]])
  for (g in groups) {
    s <- shapiro.test(d$value[d[[spec[2]]] == g])
    shapiro[[length(shapiro) + 1]] <- list(data = spec[1], column = spec[2], group = g,
      statistic = unname(s$statistic), p = s$p.value)
  }
  f <- data.frame(value = d$value, group = factor(d[[spec[2]]], levels = groups))
  l <- leveneTest(value ~ group, data = f, center = median)
  spread[[length(spread) + 1]] <- list(data = spec[1], column = spec[2], groups = as.list(groups),
    statistic = l[1, "F value"], df = list(l[1, "Df"], l[2, "Df"]), p = l[1, "Pr(>F)"])
}
for (values in list(c(1.0, 2.5, 2.7), c(3.1, 3.3, 4.9, 5.0))) {
  s <- shapiro.test(values)
  shapiro[[length(shapiro) + 1]] <- list(data = "synthetic", values = as.list(values),
    statistic = unname(s$statistic), p = s$p.value)
}
add(list(case = "Shapiro-Wilk", data = "several", method = "shapiro", tests = shapiro))
add(list(case = "Brown-Forsythe", data = "several", method = "brown_forsythe", tests = spread))

write_keys("association", cases)
