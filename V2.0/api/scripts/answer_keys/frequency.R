# Run from V2.0/api: Rscript scripts/answer_keys/frequency.R
# Counts of R's hist() in bins that hold their lower limit, and the class width before rounding.
source(file.path("scripts", "answer_keys", "common.R"))

case <- function(name, groups, width) {
  x <- unlist(groups, use.names = FALSE)
  # Whole numbers one apart stand in the middle of their bin.
  offset <- if (width == 1 && all(x == round(x))) 0.5 else 0
  first <- floor(round(min(x) / width + offset, 9))
  last <- floor(round(max(x) / width + offset, 9)) + 1
  breaks <- round((first:last - offset) * width, 9)
  list(
    case = name, width = width, edges = as.list(breaks),
    groups = lapply(names(groups), function(label) {
      values <- groups[[label]]
      n <- length(values)
      told <- hist(values, breaks = breaks, right = FALSE, include.lowest = FALSE, plot = FALSE)
      sturges <- diff(range(values)) / (log2(n) + 1)
      quartiles <- 2 * IQR(values) / n^(1 / 3)
      list(
        group = label, values = as.list(as.numeric(values)), counts = as.list(told$counts),
        percent = as.list(100 * told$counts / n),
        classWidth = if (quartiles > 0) min(sturges, quartiles) else sturges
      )
    })
  )
}

petals <- split(iris$Petal.Length, iris$Species)
cases <- list(
  case("faithful, waiting", list(all = faithful$waiting), 5),
  case("faithful, eruptions", list(all = faithful$eruptions), 0.2),
  case("iris, petals of three species", petals, 0.5),
  case("iris, petals at the limits of 0.1", petals, 0.1),
  case("InsectSprays, whole numbers", split(InsectSprays$count, InsectSprays$spray), 1),
  case("precip, two decimals below zero", list(all = precip - 40), 10),
  case("islands, a long tail", list(all = as.numeric(islands)), 1000)
)
write_keys("frequency", cases)
