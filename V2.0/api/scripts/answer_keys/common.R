# Shared by the answer-key scripts: read a reference fixture, turn a test into a record, write JSON.
# Numbers are written with 17 significant digits, so the Python tests compare what R computed.
fixtures <- file.path("..", "contracts", "fixtures", "v25")
out <- file.path("tests", "fixtures", "answer_keys")

reference <- function(id) {
  read.csv(file.path(fixtures, paste0(id, ".csv")), stringsAsFactors = FALSE, check.names = FALSE)
}

num <- function(x) {
  if (is.null(x) || length(x) == 0) return(NULL)
  x <- unname(as.numeric(x))
  if (length(x) == 1) x else as.list(x)
}

htest <- function(case, data, method, groups, test, alternative = "two.sided", mu = 0, confidence = 0.95,
                  inputs = NULL) {
  list(
    case = case, data = data, method = method, groups = as.list(groups),
    # Synthetic cases carry their values, so the tests read exactly what R used.
    inputs = if (is.null(inputs)) NULL else lapply(inputs, function(v) as.list(as.numeric(v))),
    alternative = sub("two.sided", "two-sided", alternative, fixed = TRUE), mu = mu,
    confidence = confidence,
    statistic = num(test$statistic), statisticName = unname(names(test$statistic)),
    parameter = num(test$parameter), p = num(test$p.value),
    interval = num(test$conf.int), estimate = num(test$estimate),
    rMethod = test$method
  )
}

# The two levels of an emmeans contrast "a - b"; emmeans brackets a level that holds a space.
contrast_parts <- function(label) {
  parts <- strsplit(as.character(label), " - ", fixed = TRUE)[[1]]
  as.list(sub("^[(](.*)[)]$", "\\1", parts))
}

json <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (!is.null(names(x))) {
      inner <- vapply(names(x), function(k) paste0("\"", k, "\": ", json(x[[k]])), "")
      return(paste0("{", paste(inner, collapse = ", "), "}"))
    }
    return(paste0("[", paste(vapply(x, json, ""), collapse = ", "), "]"))
  }
  if (is.character(x)) return(paste0("\"", gsub("\"", "\\\\\"", x), "\""))
  if (is.logical(x)) return(if (x) "true" else "false")
  if (!is.finite(x)) return("null")
  formatC(x, digits = 17, format = "g")
}

write_keys <- function(name, cases) {
  session <- sessionInfo()
  packages <- vapply(session$otherPkgs, function(p) paste(p$Package, p$Version), "")
  record <- list(
    generatedBy = paste0("scripts/answer_keys/", name, ".R"),
    r = R.version.string,
    packages = as.list(unname(packages)),
    cases = cases
  )
  dir.create(out, showWarnings = FALSE, recursive = TRUE)
  writeLines(json(record), file.path(out, paste0(name, ".json")), useBytes = TRUE)
  cat("wrote", length(cases), "cases to", file.path(out, paste0(name, ".json")), "\n")
}
