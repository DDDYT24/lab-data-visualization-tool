# R16: grouped Kaplan–Meier curves and the three-arm log-rank test.
# Run from V2.0/api: Rscript scripts/answer_keys/survival_r16.R
source(file.path("scripts", "answer_keys", "common.R"))
library(survival)

data <- reference("R16_survival")
confidence <- 0.95
arms <- split(data, factor(data$arm, levels = unique(data$arm)))
curves <- lapply(arms, function(arm) {
  fit <- survival::survfit(Surv(time_days, event) ~ 1, data = arm,
                          conf.int = confidence, conf.type = "log-log", timefix = FALSE)
  median <- quantile(fit, probs = 0.5)
  list(group = arm$arm[1], time = as.list(fit$time), atRisk = as.list(fit$n.risk),
       events = as.list(fit$n.event), censored = as.list(fit$n.censor),
       survival = as.list(fit$surv), lower = as.list(fit$lower), upper = as.list(fit$upper),
       median = list(value = num(median$quantile), lower = num(median$lower),
                     upper = num(median$upper)),
       censorTimes = as.list(sort(arm$time_days[arm$event == 0])))
})
test <- survival::survdiff(Surv(time_days, event) ~ arm, data = data)
df <- length(test$n) - 1
write_keys("survival_r16", list(list(
  case = "R16 three-arm survival", data = "R16", confidence = confidence,
  curves = unname(curves), statistic = test$chisq, df = df,
  p = pchisq(test$chisq, df, lower.tail = FALSE)
)))
