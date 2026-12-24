# Answer keys for repeated measures (M4c): one-way, and group x time with one between and one
# within factor, every unit measured at every time. Type III sums of squares, the
# Greenhouse-Geisser correction on the within terms, and the groups compared at each time on that
# time's own error (emmeans' multivariate model: df = units - groups), adjusted over all comparisons
# together; the times compared within each group on the same model, every pair and each against the
# first. emmeans gives Bonferroni intervals with Holm and BH, which adjust p-values only.
# Run from V2.0/api:  Rscript scripts/answer_keys/repeated.R
suppressPackageStartupMessages({
  library(afex)
  library(emmeans)
})
source(file.path("scripts", "answer_keys", "common.R"))

repeated <- function(case, d, groups) {
  d$time <- factor(d$time_min, levels = sort(unique(d$time_min)))
  between <- length(unique(d$group)) > 1
  formula <- if (between) glucose ~ group + Error(animal / time) else glucose ~ Error(animal / time)
  fit <- suppressMessages(aov_car(formula, data = d, type = 3, anova_table = list(es = "none")))
  s <- summary(fit$Anova, multivariate = FALSE)
  tests <- s$univariate.tests
  gg <- s$pval.adjustments
  terms <- c(group = "group", time = "repeated", "group:time" = "interaction")
  effects <- lapply(intersect(names(terms), rownames(tests)), function(term) {
    df <- c(tests[term, "num Df"], tests[term, "den Df"])
    within <- term %in% rownames(gg)
    epsilon <- if (within) gg[term, "GG eps"] else NULL
    list(term = unname(terms[term]), statistic = tests[term, "F value"],
      df = as.list(if (within) df * epsilon else df),
      p = if (within) gg[term, "Pr(>F[GG])"] else tests[term, "Pr(>F)"],
      epsilon = epsilon, dfUncorrected = as.list(df), pUncorrected = tests[term, "Pr(>F)"],
      sumOfSquares = tests[term, "Sum Sq"])
  })
  adjusted <- function(contrasts, by) {
    tables <- list()
    for (adjust in c("holm", "sidak", "bonferroni", "bh")) {
      x <- as.data.frame(summary(contrasts, by = NULL, adjust = if (adjust == "bh") "fdr" else adjust,
        infer = c(TRUE, TRUE)))
      raw <- as.data.frame(summary(contrasts, by = NULL, adjust = "none", infer = c(FALSE, TRUE)))
      # afex names numeric times as R names ("X15"); the key keeps the time itself.
      name <- function(text) sub("^X", "", as.character(text))
      tables[[adjust]] <- lapply(seq_len(nrow(x)), function(i) {
        list(at = if (is.null(by)) groups[[1]] else name(x[[by]][i]),
          groups = lapply(contrast_parts(x$contrast[i]), name),
          estimate = x$estimate[i], se = x$SE[i], df = x$df[i], lower = x$lower.CL[i],
          upper = x$upper.CL[i], statistic = x$t.ratio[i], p = x$p.value[i],
          pUnadjusted = raw$p.value[i])
      })
    }
    tables
  }
  comparisons <- if (between) adjusted(pairs(emmeans(fit, ~ group | time, model = "multivariate")), "time")
  # The levels within each group, paired on each animal: every pair, and each against the first.
  at_levels <- if (between) emmeans(fit, ~ time | group, model = "multivariate") else
    emmeans(fit, ~ time, model = "multivariate")
  by <- if (between) "group"
  levels_all <- adjusted(pairs(at_levels), by)
  levels_first <- adjusted(contrast(at_levels, "trt.vs.ctrl1"), by)
  list(case = case, data = "R12", method = "repeated_anova", groups = as.list(groups),
    times = as.list(as.character(levels(d$time))), units = as.list(sort(unique(d$animal))),
    effects = effects, comparisons = comparisons, levelsAll = levels_all, levelsFirst = levels_first)
}

cases <- list()
add <- function(x) cases[[length(cases) + 1]] <<- x
r12 <- reference("R12_time_course")
levels <- sort(unique(r12$group))

# R12: three groups of 8 animals at six times.
add(repeated("R12 group x time", r12, levels))
# Unequal groups (8, 8, 6), every animal still at every time: Type III weighs the groups equally.
add(repeated("R12 group x time, unequal groups", r12[!r12$animal %in% c("g3-7", "g3-8"), ], levels))
# One-way: the Control animals over time.
add(repeated("R12 one-way, Control", r12[r12$group == "Control", ], "Control"))

write_keys("repeated", cases)
