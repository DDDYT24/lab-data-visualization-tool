# R17: Pearson's chi-square test and percentages within each condition.
# Run from V2.0/api: Rscript scripts/answer_keys/contingency_r17.R
source(file.path("scripts", "answer_keys", "common.R"))

matrix_rows <- function(values) {
  lapply(seq_len(nrow(values)), function(i) as.list(unname(values[i, ])))
}

r17 <- xtabs(count ~ condition + outcome, data = reference("R17_proportions"))
test <- chisq.test(r17, correct = TRUE)
key <- htest("R17 nucleus categories", "R17", "chi_square", rownames(r17), test)
key$counts <- matrix_rows(r17)
key$correct <- TRUE
key$yatesApplied <- grepl("Yates", test$method, fixed = TRUE)
key$outcomes <- as.list(colnames(r17))
key$percentages <- matrix_rows(100 * prop.table(r17, margin = 1))
write_keys("contingency_r17", list(key))
