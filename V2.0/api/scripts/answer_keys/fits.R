# Run from V2.0/api: Rscript scripts/answer_keys/fits.R
suppressPackageStartupMessages(library(drc))
source(file.path("scripts", "answer_keys", "common.R"))

aic <- function(rss, n, p) n * (log(2 * pi * rss / n) + 1) + 2 * (p + 1)
parameters <- function(estimates, errors, df) {
  half <- qt(0.975, df) * errors
  lapply(seq_along(estimates), function(i) list(name = names(estimates)[i],
    estimate = estimates[i], se = errors[i], lower = estimates[i] - half[i],
    upper = estimates[i] + half[i]))
}
fit_record <- function(case, model, fit, estimates, errors) {
  df <- df.residual(fit)
  rss <- sum(residuals(fit)^2)
  p <- length(coef(fit))
  list(case = case, model = model, df = df, rss = rss, aic = aic(rss, df + p, p),
    parameters = parameters(estimates, errors, df))
}
exponential <- function(case, model, fit) {
  co <- coef(fit)
  errors <- sqrt(diag(vcov(fit)))
  half <- log(2) / co[["k"]]
  # Derivative of log(2) / k under the same delta approximation as the other parameters.
  fit_record(case, model, fit, c(co, "t½" = half), c(errors, half * errors[["k"]] / co[["k"]]))
}

cases <- list()
add <- function(case) cases[[length(cases) + 1]] <<- case
d <- reference("R13_dose_response")
d$compound <- factor(d$compound)
ll4 <- LL.4()
dose_control <- drmc(relTol = 1e-13, useD = TRUE, maxIt = 1000)
for (group in levels(d$compound)) {
  one <- d[d$compound == group, ]
  fit <- drm(viability_pct ~ concentration_uM, data = one, fct = ll4, control = dose_control)
  co <- setNames(coef(fit), c("Hill", "Bottom", "Top", "EC50"))
  # LL.4 supplies a model derivative for each row in coefficient order. The expected
  # Wald covariance uses J'J and RSS/df, as in nls. vcov.drc uses the full RSS Hessian.
  coefficients <- matrix(rep(unname(co), each = nrow(one)), nrow = nrow(one))
  jacobian <- ll4$deriv1(one$concentration_uM, coefficients)
  variance <- sum(residuals(fit)^2) / df.residual(fit)
  errors <- sqrt(diag(solve(crossprod(jacobian))) * variance)
  record <- fit_record(group, "four_parameter_logistic", fit, co, errors)
  record$covariance <- "residual-jacobian"
  add(record)
}
separate <- drm(viability_pct ~ concentration_uM, curveid = compound, data = d, fct = LL.4())
shared <- drm(viability_pct ~ concentration_uM, curveid = compound, data = d, fct = LL.4(),
  pmodels = list(~ compound, ~ compound, ~ compound, ~ 1))
rss <- sum(residuals(separate)^2)
restricted <- sum(residuals(shared)^2)
df <- df.residual(separate)
f_stat <- (restricted - rss) / (rss / df)
add(list(case = "R13 shared vs separate EC50", statistic = f_stat, p = pf(f_stat, 1, df, lower.tail = FALSE),
  df = list(1, df), sharedRSS = restricted, separateRSS = rss, sharedAIC = aic(restricted, nrow(d), 7),
  separateAIC = aic(rss, nrow(d), 8)))
# One curve per replicate, then Welch's t-test on log10 of the EC50s: the ratio of their geometric means.
units <- unique(d[c("replicate", "compound")])
units$ec50 <- vapply(units$replicate, function(unit) unname(coef(drm(viability_pct ~ concentration_uM,
  data = d[d$replicate == unit, ], fct = ll4, control = dose_control))[4]), 0)
welch <- t.test(log10(ec50) ~ compound, data = units)
add(list(case = "R13 per-unit EC50 ratio", statistic = num(welch$statistic), df = num(welch$parameter),
  p = welch$p.value, ratio = unname(10^(welch$estimate[1] - welch$estimate[2])), lower = 10^welch$conf.int[1],
  upper = 10^welch$conf.int[2], units = lapply(seq_len(nrow(units)), function(i) list(
    group = as.character(units$compound[i]), unit = units$replicate[i], ec50 = units$ec50[i]))))

control <- nls.control(tol = 1e-8, maxiter = 500)
d <- reference("R14_enzyme_kinetics")
fit <- nls(rate ~ Vmax * substrate_uM / (Km + substrate_uM), data = d,
  start = list(Vmax = 1500, Km = 2), control = control)
add(fit_record("R14", "michaelis_menten", fit, coef(fit), sqrt(diag(vcov(fit)))))

d <- reference("R15_decay")
fit <- nls(abundance ~ Plateau + Span * exp(-k * time_h), data = d,
  start = list(Plateau = 0.38, Span = 0.62, k = 2.8), control = control)
add(exponential("R15", "one_phase_decay", fit))
fit <- nls(-abundance ~ Plateau - Span * exp(-k * time_h), data = d,
  start = list(Plateau = -0.38, Span = 0.62, k = 2.8), control = control)
add(exponential("R15 reflected", "one_phase_growth", fit))
write_keys("fits", cases)
