# Run from V2.0/api: Rscript scripts/answer_keys/peaks.R
# Peaks on a polynomial baseline, all fitted together by nls with exact derivatives.
source(file.path("scripts", "answer_keys", "common.R"))
set.seed(20261226)
GAUSSIAN <- sqrt(pi / (4 * log(2)))
LORENTZIAN <- pi / 2

shape_of <- function(shape, x, h, c, w, e) {
  u <- (x - c) / w
  share <- switch(shape, gaussian = 0, lorentzian = 1, e)
  h * (share / (1 + 4 * u^2) + (1 - share) * exp(-4 * log(2) * u^2))
}
# `truth` has one row per peak: height, centre, width, mixture.
case <- function(name, shape, baseline, x, truth, under, noise) {
  degree <- length(under) - 1
  middle <- mean(range(x))
  half <- diff(range(x)) / 2
  y <- rowSums(sapply(0:degree, function(k) under[k + 1] * ((x - middle) / half)^k))
  for (i in seq_len(nrow(truth))) y <- y + do.call(shape_of, c(list(shape, x), as.list(truth[i, ])))
  y <- round(y + rnorm(length(x), 0, noise), 4)
  letters4 <- c("h", "c", "w", if (shape == "pseudo_voigt") "e")
  term <- function(i) {
    u <- sprintf("((x-c%d)/w%d)", i, i)
    g <- sprintf("exp(-4*log(2)*%s^2)", u)
    l <- sprintf("1/(1+4*%s^2)", u)
    sprintf("h%d*(%s)", i, switch(shape, gaussian = g, lorentzian = l,
      sprintf("e%d*%s+(1-e%d)*%s", i, l, i, g)))
  }
  names_ <- c(unlist(lapply(seq_len(nrow(truth)), function(i) paste0(letters4, i))), paste0("b", 0:degree))
  start <- setNames(c(t(truth[, seq_along(letters4)]), under), names_)
  form <- as.formula(paste("y ~", paste(sprintf("b%d*((x-%.17g)/%.17g)^%d", 0:degree, middle, half, 0:degree), collapse = "+"),
    "+", paste(vapply(seq_len(nrow(truth)), term, ""), collapse = "+")))
  slope <- deriv(form[[3]], names_, function.arg = c("x", names_))
  call <- as.formula(paste("y ~ slope(x,", paste(names_, collapse = ","), ")"))
  fit <- nls(call, data.frame(x = x, y = y), as.list(start),
    control = nls.control(maxiter = 500, tol = 1e-8, minFactor = 1e-12))
  co <- coef(fit)
  V <- vcov(fit)
  se <- sqrt(diag(V))
  peaks <- lapply(seq_len(nrow(truth)), function(i) {
    at <- function(letter) paste0(letter, i)
    share <- switch(shape, gaussian = 0, lorentzian = 1, co[[at("e")]])
    unit <- share * LORENTZIAN + (1 - share) * GAUSSIAN
    g <- setNames(numeric(length(co)), names(co))
    g[at("h")] <- co[[at("w")]] * unit
    g[at("w")] <- co[[at("h")]] * unit
    if (shape == "pseudo_voigt") g[at("e")] <- co[[at("h")]] * co[[at("w")]] * (LORENTZIAN - GAUSSIAN)
    out <- list(
      height = list(co[[at("h")]], se[[at("h")]]), centre = list(co[[at("c")]], se[[at("c")]]),
      width = list(co[[at("w")]], se[[at("w")]]),
      area = list(co[[at("h")]] * co[[at("w")]] * unit, sqrt(drop(g %*% V %*% g))))
    if (shape == "pseudo_voigt") out$mixture <- list(co[[at("e")]], se[[at("e")]])
    out
  })
  list(case = name, shape = shape, baseline = baseline, degree = degree, x = as.list(x), y = as.list(y),
    positions = as.list(truth[, 2]), df = df.residual(fit), rss = deviance(fit), peaks = peaks)
}
peaks <- function(...) matrix(c(...), ncol = 4, byrow = TRUE)
raman <- seq(1100, 1700, by = 4)
cases <- list(
  case("one gaussian", "gaussian", "constant", seq(0, 20, by = 0.25), peaks(50, 9, 3, 0), 12, 1),
  case("two overlapping gaussians", "gaussian", "line", seq(0, 20, by = 0.1),
    peaks(80, 8, 2.4, 0, 45, 10.2, 2, 0), c(9, 4), 0.8),
  case("three lorentzians", "lorentzian", "line", raman,
    peaks(78, 1250, 40, 0, 55, 1400, 30, 0, 100, 1560, 50, 0), c(20, -6), 1.5),
  # Two readings at each place, unevenly spaced.
  case("two pseudo-Voigt, uneven", "pseudo_voigt", "line", sort(rep(round(10 * (1:90 / 90)^1.3, 3), 2)),
    peaks(60, 3.5, 0.9, 0.4, 40, 6.4, 1.2, 0.6), c(10, 2.5), 0.5),
  case("three pseudo-Voigt, curved baseline", "pseudo_voigt", "curve", seq(1100, 1700, by = 2),
    peaks(78, 1250, 50, 0.6, 55, 1400, 45, 0.4, 100, 1560, 40, 0.6), c(34, -13, 27), 0.6)
)
write_keys("peaks", cases)
