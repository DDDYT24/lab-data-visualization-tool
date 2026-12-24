# Answer keys for Prism import: what the R package pzfx reads from each sample file, and a Welch
# t test of the hand-written column table without its struck values.
# Run from V2.0/api:  Rscript scripts/answer_keys/prism.R
# Writes tests/fixtures/answer_keys/prism.json. R is only the answer key: no code is copied.
source(file.path("scripts", "answer_keys", "common.R"))
library(pzfx)

folder <- file.path("tests", "fixtures", "prism")
names <- c("exponential_decay", "column", "column_hugetable", "column_unequal_lengths",
  "column_empty", "comma_decimal", "x_date", "x_y_rep", "x_y_with_strike", "struck_column",
  "struck_grouped")
values <- function(data) {
  lapply(unname(as.list(data)), function(column) {
    lapply(as.list(column), function(cell) if (is.na(cell)) NULL else as.numeric(sub(",", ".", cell)))
  })
}
read <- function(name, action) {
  data <- read_pzfx(file.path(folder, paste0(name, ".pzfx")), strike_action = action, date_x = "numeric")
  data[base::names(data) != "ROWTITLE"]
}
tables <- lapply(names, function(name) {
  list(file = paste0(name, ".pzfx"), kept = values(read(name, "keep")),
    excluded = values(read(name, "exclude")))
})
struck <- read("struck_column", "exclude")
welch <- t.test(struck$Control, struck$Drug)
writeLines(json(list(
  tables = tables,
  welch = htest("struck_column", "struck_column.pzfx", "welch_t", c("Control", "Drug"), welch)
)), file.path(out, "prism.json"))
