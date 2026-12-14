# Answer keys for two factors (M4c): two-way ANOVA with Type III sums of squares (sum-to-zero
# contrasts, as GraphPad Prism reports them for unequal cells), and the levels of factor B compared
# within each level of factor A on the model's pooled error, adjusted over all comparisons together.
# emmeans gives Bonferroni intervals with Holm and BH, which adjust p-values only.
# Run from V2.0/api:  Rscript scripts/answer_keys/two_factor.R
suppressPackageStartupMessages({
  library(car)
  library(emmeans)
})
source(file.path("scripts", "answer_keys", "common.R"))

two_way <- function(case, data, d, rows = NULL) {
  d$a <- factor(d$a, levels = sort(unique(d$a)))
  d$b <- factor(d$b, levels = sort(unique(d$b)))
  fit <- lm(value ~ a * b, data = d, contrasts = list(a = contr.sum, b = contr.sum))
  table <- Anova(fit, type = 3)
  terms <- c(a = "group", b = "factorB", "a:b" = "interaction")
  residual <- table["Residuals", "Df"]
  effects <- lapply(names(terms), function(term) {
    list(term = unname(terms[term]), statistic = table[term, "F value"],
      df = list(table[term, "Df"], residual), p = table[term, "Pr(>F)"],
      sumOfSquares = table[term, "Sum Sq"])
  })
  pr <- pairs(emmeans(fit, ~ b | a))
  comparisons <- list()
  for (adjust in c("holm", "sidak", "bonferroni", "bh")) {
    s <- as.data.frame(summary(pr, by = NULL, adjust = if (adjust == "bh") "fdr" else adjust,
      infer = c(TRUE, TRUE)))
    raw <- as.data.frame(summary(pr, by = NULL, adjust = "none", infer = c(FALSE, TRUE)))
    comparisons[[adjust]] <- lapply(seq_len(nrow(s)), function(i) {
      list(at = as.character(s$a[i]), groups = contrast_parts(s$contrast[i]), estimate = s$estimate[i],
        se = s$SE[i], df = s$df[i], lower = s$lower.CL[i], upper = s$upper.CL[i],
        statistic = s$t.ratio[i], p = s$p.value[i], pUnadjusted = raw$p.value[i])
    })
  }
  list(case = case, data = data, method = "two_way_anova", groups = as.list(levels(d$a)),
    levels = as.list(levels(d$b)), rows = rows, effects = effects, comparisons = comparisons)
}

cases <- list()
add <- function(x) cases[[length(cases) + 1]] <<- x

# R09: genotype (the chart's groups) x treatment (factor B); cells of 6, 6, 6 and 5.
r09 <- reference("R09_two_factor")
add(two_way("R09 genotype x treatment", "R09",
  data.frame(a = r09$genotype, b = r09$treatment, value = r09$value)))

# A 3 x 3 design with unequal cells (2 to 4), so every contrast has more than one row.
set.seed(20261129)
sizes <- c(3, 4, 2, 4, 3, 3, 2, 4, 3)
means <- c(10, 14, 12, 11, 18, 13, 16, 15, 22)
cells <- expand.grid(b = c("B1", "B2", "B3"), a = c("A1", "A2", "A3"), stringsAsFactors = FALSE)
d <- do.call(rbind, lapply(seq_len(nrow(cells)), function(i) {
  data.frame(a = cells$a[i], b = cells$b[i], value = round(rnorm(sizes[i], means[i], 3), 2))
}))
rows <- lapply(seq_len(nrow(d)), function(i) list(a = d$a[i], b = d$b[i], value = d$value[i]))
add(two_way("synthetic 3 x 3 unequal cells", "synthetic", d, rows))

write_keys("two_factor", cases)
