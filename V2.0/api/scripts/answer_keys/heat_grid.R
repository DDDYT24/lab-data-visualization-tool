# Run from V2.0/api: Rscript scripts/answer_keys/heat_grid.R
# Means of the cells of two factors, and correlations of columns over the rows where both have a value.
source(file.path("scripts", "answer_keys", "common.R"))

cells <- function(m) lapply(seq_len(nrow(m)), function(i) lapply(m[i, ], function(v) if (is.na(v)) NULL else v))

means <- function(name, value, column, row) {
  column <- as.character(column); row <- as.character(row)
  columns <- unique(column); rows <- unique(row)
  list(
    case = name, show = "mean", value = as.list(value), column = as.list(column), row = as.list(row),
    columns = as.list(columns), rows = as.list(rows),
    cells = unname(cells(unname(tapply(value, list(row, column), mean)[rows, columns, drop = FALSE])))
  )
}

correlations <- function(name, frame, method) {
  m <- as.matrix(frame)
  keep <- which(!is.na(m), arr.ind = TRUE)
  keep <- keep[order(keep[, 1], keep[, 2]), ]
  list(
    case = paste(name, method), show = method, value = as.list(unname(m[keep])),
    column = as.list(colnames(m)[keep[, 2]]), row = as.list(paste0("r", keep[, 1])),
    columns = as.list(colnames(m)),
    cells = unname(cells(unname(cor(m, use = "pairwise.complete.obs", method = method))))
  )
}

both <- function(name, frame) lapply(c("pearson", "spearman"), function(method) correlations(name, frame, method))
deaths <- as.data.frame(as.table(VADeaths))
gap <- subset(warpbreaks, !(wool == "B" & tension == "M"))
cases <- c(
  list(
    means("warpbreaks", warpbreaks$breaks, warpbreaks$wool, warpbreaks$tension),
    means("warpbreaks, one cell empty", gap$breaks, gap$wool, gap$tension),
    means("VADeaths, one value a cell", deaths$Freq, deaths$Var2, deaths$Var1)
  ),
  both("iris", iris[1:4]),
  both("airquality with gaps", airquality[1:4]),
  both("mtcars", mtcars)
)
write_keys("heat_grid", cases)
