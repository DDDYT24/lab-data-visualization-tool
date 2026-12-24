# Answer keys for the mixed model (V2.6 M3a): group x time with a random intercept per animal, fitted
# by REML, some animals without a reading at some times. Type III tests with Kenward-Roger degrees of
# freedom, and the groups compared at each time on the fitted model, each comparison with its own
# Kenward-Roger df, as are the times within each group (every pair, and each against the first). The
# readings are written with the key, so the Python tests read what R used. The
# optimizer's tolerances are tightened, or the estimates differ in the sixth digit.
# Run from V2.0/api:  Rscript scripts/answer_keys/mixed.R
suppressPackageStartupMessages({
  library(afex)
  library(emmeans)
  library(pbkrtest)
})
source(file.path("scripts", "answer_keys", "common.R"))
emm_options(lmer.df = "kenward-roger")
tight <- lme4::lmerControl(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.2, rhoend = 1e-11, maxfun = 1e5),
  check.conv.singular = "ignore")

mixed_key <- function(case, d) {
  d$animal <- factor(d$animal, levels = unique(d$animal))
  groups <- unique(d$group)
  d$group <- factor(d$group, levels = groups)
  d$time <- factor(d$time_min, levels = sort(unique(d$time_min)))
  between <- length(groups) > 1
  formula <- if (between) glucose ~ group * time + (1 | animal) else glucose ~ time + (1 | animal)
  fit <- suppressMessages(mixed(formula, data = d, method = "KR", control = tight, progress = FALSE))
  table <- as.data.frame(fit$anova_table)
  terms <- c(group = "group", time = "repeated", "group:time" = "interaction")
  effects <- lapply(intersect(names(terms), rownames(table)), function(term) list(
    term = unname(terms[term]), statistic = table[term, "F"],
    df = list(table[term, "num Df"], table[term, "den Df"]), p = table[term, "Pr(>F)"]))
  adjusted <- function(contrasts, by) {
    tables <- list()
    raw <- as.data.frame(summary(contrasts, by = NULL, adjust = "none", infer = c(TRUE, TRUE)))
    for (adjust in c("holm", "sidak")) {
      x <- as.data.frame(summary(contrasts, by = NULL, adjust = adjust, infer = c(TRUE, TRUE)))
      tables[[adjust]] <- lapply(seq_len(nrow(x)), function(i) list(
        at = if (is.null(by)) groups[[1]] else as.character(x[[by]][i]),
        groups = lapply(contrast_parts(x$contrast[i]), function(part) sub("^time", "", part)),
        estimate = x$estimate[i], se = x$SE[i], df = x$df[i], lower = x$lower.CL[i], upper = x$upper.CL[i],
        statistic = x$t.ratio[i], p = x$p.value[i], pUnadjusted = raw$p.value[i]))
    }
    tables
  }
  comparisons <- if (between) adjusted(pairs(emmeans(fit$full_model, ~ group | time)), "time")
  # The times within each group, every pair and each against the first.
  at_levels <- if (between) emmeans(fit$full_model, ~ time | group) else emmeans(fit$full_model, ~ time)
  by <- if (between) "group"
  levels_all <- adjusted(pairs(at_levels), by)
  levels_first <- adjusted(contrast(at_levels, "trt.vs.ctrl1"), by)
  wide <- tapply(d$glucose, list(d$animal, d$time), mean)
  variances <- as.data.frame(lme4::VarCorr(fit$full_model))$vcov
  list(case = case, groups = as.list(groups), times = as.list(levels(d$time)),
    labels = as.list(as.character(d$group[match(rownames(wide), d$animal)])),
    readings = lapply(seq_len(nrow(wide)), function(i) as.list(unname(wide[i, ]))),
    variances = list(unit = variances[1], residual = variances[2]),
    effects = effects, comparisons = comparisons, levelsAll = levels_all, levelsFirst = levels_first)
}

cases <- list()
add <- function(x) cases[[length(cases) + 1]] <<- x
r12 <- reference("R12_time_course")
without <- function(d, animal, times) d[!(d$animal %in% animal & d$time_min %in% times), ]
times <- sort(unique(r12$time_min))
set.seed(20261219)

add(mixed_key("complete", r12))
add(mixed_key("10% missing at random", r12[-sample(nrow(r12), 14), ]))
first <- unique(r12$group)[1]
one <- which(r12$group == first)
add(mixed_key("missing in one group only", r12[-sample(one, 8), ]))
second <- unique(r12$animal[r12$group == unique(r12$group)[2]])
left <- without(without(without(r12, second[1], times[3:6]), second[2], times[4:6]), second[3], times[5:6])
add(mixed_key("drop-out", without(left, second[4], times[6])))
add(mixed_key("a unit with one reading", without(r12, second[1], times[-2])))
add(mixed_key("one-way", without(without(r12[r12$group == first, ], unique(r12$animal)[1], times[2]),
  unique(r12$animal)[3], times[5:6])))
# The animals of a group share one mean, so the variance between animals is estimated at zero.
flat <- r12
flat$glucose <- flat$glucose - ave(flat$glucose, flat$animal) + ave(flat$glucose, flat$group)
add(mixed_key("a variance at zero", without(without(flat, second[1], times[2]), second[5], times[4])))

write_keys("mixed", cases)
