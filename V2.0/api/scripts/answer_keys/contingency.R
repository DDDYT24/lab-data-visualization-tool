# Exact and asymptotic tests of independence for small count tables.
# Run from V2.0/api: Rscript scripts/answer_keys/contingency.R
source(file.path("scripts", "answer_keys", "common.R"))

record <- function(case, method, counts, correct = NULL) {
  test <- if (method == "fisher_exact") {
    fisher.test(counts)
  } else {
    suppressWarnings(chisq.test(counts, correct = correct))
  }
  key <- htest(case, "synthetic", method, list(), test)
  key$counts <- lapply(seq_len(nrow(counts)), function(i) as.list(counts[i, ]))
  key$correct <- correct
  key$yatesApplied <- if (is.null(correct)) NULL else grepl("Yates", test$method, fixed = TRUE)
  key
}

two <- matrix(c(3, 0, 1, 3), nrow = 2, byrow = TRUE)
wide <- matrix(c(2, 0, 1, 0, 2, 1), nrow = 2, byrow = TRUE)
square <- matrix(c(2, 0, 0, 0, 1, 1, 0, 1, 1), nrow = 3, byrow = TRUE)
cases <- list(
  record("Fisher 2 x 2", "fisher_exact", two),
  record("Fisher 2 x 3", "fisher_exact", wide),
  record("Fisher 3 x 3", "fisher_exact", square),
  record("Pearson 2 x 2 with Yates", "chi_square", two, correct = TRUE),
  record("Pearson 2 x 2 without Yates", "chi_square", two, correct = FALSE),
  record("Pearson 2 x 2 with zero correction", "chi_square", matrix(1, 2, 2), correct = TRUE),
  record("Pearson 2 x 3 with correction requested", "chi_square", wide, correct = TRUE)
)

write_keys("contingency", cases)
