# Run from V2.0/api: Rscript scripts/answer_keys/survival.R
source(file.path("scripts", "answer_keys", "common.R"))
library(survival)

arm <- function(group, time, event) data.frame(time, event, group)

record <- function(case, data, confidence = 0.95) {
  groups <- split(data, factor(data$group, levels = unique(data$group)))
  curves <- lapply(groups, function(group) {
    fit <- survival::survfit(Surv(time, event) ~ 1, data = group,
                            conf.int = confidence, conf.type = "log-log", timefix = FALSE)
    median <- quantile(fit, probs = 0.5)
    list(group = group$group[1], time = as.list(fit$time), atRisk = as.list(fit$n.risk),
         events = as.list(fit$n.event), censored = as.list(fit$n.censor),
         survival = as.list(fit$surv), lower = as.list(fit$lower), upper = as.list(fit$upper),
         median = list(value = num(median$quantile), lower = num(median$lower),
                       upper = num(median$upper)),
         censorTimes = as.list(sort(group$time[group$event == 0])))
  })
  test <- survival::survdiff(Surv(time, event) ~ group, data = data)
  list(case = case, confidence = confidence,
       rows = lapply(seq_len(nrow(data)), function(i) unname(as.list(data[i, ]))),
       curves = unname(curves), statistic = test$chisq, df = length(test$n) - 1,
       p = pchisq(test$chisq, length(test$n) - 1, lower.tail = FALSE))
}

a <- arm("A", c(0, 2, 2, 2, 4, 6), c(0, 1, 1, 0, 1, 0))
b <- arm("B", c(2, 3, 5, 5, 7, 9), c(1, 0, 0, 0, 0, 0))
c <- arm("C", c(1:9, 12), rep(1, 10))
d <- arm("D", c(1, 2, 3, 4), c(1, 1, 0, 1))
e <- arm("E", c(1, 5), c(1, 0))
write_keys("survival", list(
  record("two groups with tied events and late censoring", rbind(a, b)),
  record("three groups with terminal events", rbind(c, b, a), confidence = 0.9),
  record("median on a half-survival plateau", rbind(d, e))
))
