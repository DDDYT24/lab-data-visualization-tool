# Answer keys for three or more groups (M4b): one-way and Welch ANOVA, Tukey-Kramer, Dunnett,
# Games-Howell, Kruskal-Wallis with Dunn, and the p-value adjustments.
# Run from V2.0/api:  Rscript scripts/answer_keys/groups.R
suppressPackageStartupMessages({
  library(multcomp)
  library(rstatix)
  library(FSA)
})
source(file.path("scripts", "answer_keys", "common.R"))

groups_of <- function(data, group) unique(data[[group]])
factored <- function(data, group, value) {
  data.frame(value = data[[value]], group = factor(data[[group]], levels = groups_of(data, group)))
}
omnibus <- function(case, data, method, levels, statistic, df, p, comparisons) {
  list(case = case, data = data, method = method, groups = as.list(levels),
    statistic = statistic, parameter = as.list(df), p = p, comparisons = comparisons)
}
pair <- function(a, b, estimate, lower, upper, p, statistic = NULL) {
  list(groups = list(a, b), estimate = estimate, lower = lower, upper = upper, p = p,
    statistic = statistic)
}

cases <- list()
add <- function(x) cases[[length(cases) + 1]] <<- x

# R06: one-way ANOVA with Tukey-Kramer. TukeyHSD gives later minus earlier.
d <- factored(reference("R06_all_pairs"), "treatment", "value")
fit <- aov(value ~ group, data = d)
a <- summary(fit)[[1]]
tk <- TukeyHSD(fit, conf.level = 0.95)$group
comparisons <- lapply(rownames(tk), function(name) {
  parts <- strsplit(name, "-", fixed = TRUE)[[1]]
  pair(parts[2], parts[1], -tk[name, "diff"], -tk[name, "upr"], -tk[name, "lwr"], tk[name, "p adj"])
})
add(omnibus("R06 ANOVA Tukey", "R06", "one_way_anova", levels(d$group), a[1, "F value"],
  c(a[1, "Df"], a[2, "Df"]), a[1, "Pr(>F)"], comparisons))

# R05: one-way ANOVA with Dunnett against the first group (the control).
d <- factored(reference("R05_treatments_vs_control"), "treatment", "value")
fit <- aov(value ~ group, data = d)
a <- summary(fit)[[1]]
set.seed(20261129)
g <- glht(fit, linfct = mcp(group = "Dunnett"))
s <- summary(g)
ci <- confint(g, level = 0.95)$confint
comparisons <- lapply(seq_along(s$test$coefficients), function(i) {
  name <- names(s$test$coefficients)[i]
  parts <- strsplit(name, " - ", fixed = TRUE)[[1]]
  pair(parts[1], parts[2], unname(s$test$coefficients[i]), ci[i, "lwr"], ci[i, "upr"],
    unname(s$test$pvalues[i]), unname(s$test$tstat[i]))
})
add(omnibus("R05 ANOVA Dunnett", "R05", "one_way_anova", levels(d$group), a[1, "F value"],
  c(a[1, "Df"], a[2, "Df"]), a[1, "Pr(>F)"], comparisons))

# R07: Welch ANOVA with Games-Howell (rstatix gives group2 minus group1).
d <- factored(reference("R07_unequal_variances"), "group", "value")
w <- oneway.test(value ~ group, data = d, var.equal = FALSE)
gh <- games_howell_test(d, value ~ group, conf.level = 0.95)
comparisons <- lapply(seq_len(nrow(gh)), function(i) {
  pair(gh$group1[i], gh$group2[i], -gh$estimate[i], -gh$conf.high[i], -gh$conf.low[i], gh$p.adj[i])
})
add(omnibus("R07 Welch ANOVA Games-Howell", "R07", "welch_anova", levels(d$group),
  unname(w$statistic), unname(w$parameter), w$p.value, comparisons))

# R08: Kruskal-Wallis with Dunn's test. FSA gives Dunn's z and raw p; its Holm and BH skip the
# monotone step of p.adjust (they are meant with a stopping rule), so the adjusted p-values here are
# p.adjust's, as LabViz reports them (and Sidak's, which p.adjust lacks).
d <- factored(reference("R08_groups_nonnormal"), "group", "value")
k <- kruskal.test(value ~ group, data = d)
dn <- dunnTest(value ~ group, data = d, method = "none")$res
m <- nrow(dn)
for (adjust in c("holm", "bonferroni", "bh", "sidak")) {
  adjusted <- switch(adjust,
    holm = p.adjust(dn$P.unadj, "holm"), bonferroni = p.adjust(dn$P.unadj, "bonferroni"),
    bh = p.adjust(dn$P.unadj, "BH"), sidak = 1 - (1 - dn$P.unadj)^m)
  comparisons <- lapply(seq_len(m), function(i) {
    parts <- strsplit(dn$Comparison[i], " - ", fixed = TRUE)[[1]]
    pair(parts[1], parts[2], NULL, NULL, NULL, adjusted[i], dn$Z[i])
  })
  record <- omnibus(paste("R08 Kruskal-Wallis Dunn", adjust), "R08", "kruskal_wallis", levels(d$group),
    unname(k$statistic), unname(k$parameter), k$p.value, comparisons)
  record$adjustment <- adjust
  record$unadjusted <- as.list(dn$P.unadj)
  add(record)
}

# The adjustments on their own, as p.adjust (and Sidak, which p.adjust lacks) compute them.
p <- c(0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205)
adjusted <- list(
  holm = p.adjust(p, "holm"), bonferroni = p.adjust(p, "bonferroni"), bh = p.adjust(p, "BH"),
  sidak = 1 - (1 - p)^length(p)
)
add(list(case = "adjustments", data = "synthetic", method = "adjust", p = as.list(p),
  adjusted = lapply(adjusted, as.list)))

write_keys("groups", cases)
