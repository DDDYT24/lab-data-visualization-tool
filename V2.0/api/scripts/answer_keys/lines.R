# Run from V2.0/api: Rscript scripts/answer_keys/lines.R
# Straight lines, polynomials, logarithmic and power curves: lm() and nls(), with predict()'s bands.
source(file.path("scripts", "answer_keys", "common.R"))

formulas <- list(
  linear = y ~ x, quadratic = y ~ x + I(x^2), cubic = y ~ x + I(x^2) + I(x^3), logarithmic = y ~ log(x)
)
# In the order LabViz reports them.
parameters <- list(
  linear = c("Slope", "Intercept"), quadratic = c("B0", "B1", "B2"), cubic = c("B0", "B1", "B2", "B3"),
  logarithmic = c("a", "b"), power = c("a", "b")
)

described <- function(case, model, x, y, confidence, estimate, se, rss, bands) {
  df <- length(x) - length(estimate)
  half <- qt((1 + confidence) / 2, df) * se
  order <- if (model == "linear") 2:1 else seq_along(estimate)
  list(
    case = case, model = model, confidence = confidence, x = as.list(as.numeric(x)), y = as.list(as.numeric(y)),
    df = df, rss = rss, r2 = 1 - rss / sum((y - mean(y))^2),
    parameters = lapply(order, function(i) list(
      name = parameters[[model]][match(i, order)], estimate = num(estimate[i]), se = num(se[i]),
      lower = num(estimate[i] - half[i]), upper = num(estimate[i] + half[i])
    )),
    bands = bands
  )
}

# The bands at the lowest and highest x and the middle between them.
places <- function(x) c(min(x), (min(x) + max(x)) / 2, max(x))

straight <- function(case, model, x, y, confidence = 0.95) {
  # A tolerance that keeps the powers of years apart.
  fit <- lm(formulas[[model]], data.frame(x, y), tol = 1e-14)
  at <- data.frame(x = places(x))
  band <- function(interval) {
    told <- predict(fit, at, interval = interval, level = confidence)
    list(y = num(told[, "fit"]), lower = num(told[, "lwr"]), upper = num(told[, "upr"]))
  }
  told <- coef(summary(fit))
  described(case, model, x, y, confidence, told[, 1], told[, 2], sum(resid(fit)^2),
            list(mean = band("confidence"), prediction = band("prediction")))
}

power <- function(case, x, y, confidence = 0.95) {
  # nls() does not converge on a * x^b where a is tiny, so x is measured from its geometric mean m:
  # h * (x / m)^b, with a = h * m^-b. Errors of a and of the curve by the delta method.
  m <- exp(mean(log(x)))
  start <- coef(lm(log(y) ~ log(x / m)))
  curve <- deriv(~ h * (x / m)^b, c("h", "b"), function(h, b, x, m) NULL)
  fit <- nls(y ~ curve(h, b, x, m), data.frame(x, y), start = list(h = exp(start[[1]]), b = start[[2]]),
             control = nls.control(tol = 1e-8, maxiter = 500, minFactor = 1e-12))
  h <- coef(fit)[["h"]]; b <- coef(fit)[["b"]]; a <- h * m^-b; at <- places(x)
  variance <- function(gradient) rowSums((gradient %*% vcov(fit)) * gradient)
  se <- sqrt(variance(rbind(c(m^-b, -a * log(m)), c(0, 1))))
  half <- qt((1 + confidence) / 2, df.residual(fit))
  drawn <- variance(attr(curve(h, b, at, m), "gradient"))
  band <- function(extra) {
    told <- half * sqrt(drawn + extra)
    list(y = num(a * at^b), lower = num(a * at^b - told), upper = num(a * at^b + told))
  }
  described(case, "power", x, y, confidence, c(a, b), se, sum(resid(fit)^2),
            list(mean = band(0), prediction = band(sigma(fit)^2)))
}

air <- na.omit(airquality[c("Temp", "Ozone")])
warm <- subset(pressure, temperature > 0)
nile <- as.numeric(time(Nile))
cases <- list(
  straight("cars, stopping distance", "linear", cars$speed, cars$dist),
  straight("cars, 99 %", "linear", cars$speed, cars$dist, 0.99),
  straight("mtcars, a falling line", "linear", mtcars$wt, mtcars$mpg),
  straight("longley, years", "linear", longley$Year, longley$Employed),
  straight("cars, curved", "quadratic", cars$speed, cars$dist),
  straight("airquality, ozone over temperature", "quadratic", air$Temp, air$Ozone),
  straight("Nile, years", "quadratic", nile, as.numeric(Nile)),
  straight("women, weight over height", "cubic", women$height, women$weight),
  straight("mtcars, cubic", "cubic", mtcars$hp, mtcars$mpg),
  straight("DNase, density over ln concentration", "logarithmic", DNase$conc, DNase$density),
  straight("mtcars, logarithmic", "logarithmic", mtcars$hp, mtcars$mpg, 0.9),
  power("trees, volume over girth", trees$Girth, trees$Volume),
  power("cars, power", cars$speed, cars$dist),
  power("mtcars, falling power", mtcars$hp, mtcars$mpg),
  power("pressure of mercury", warm$temperature, warm$pressure)
)
write_keys("lines", cases)
