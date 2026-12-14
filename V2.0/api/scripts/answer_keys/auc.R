# Run from V2.0/api: Rscript scripts/answer_keys/auc.R
source(file.path("scripts", "answer_keys", "common.R"))

d <- reference("R12_time_course")
area <- function(one, baseline) {
  one <- one[order(one$time_min), ]
  base <- if (baseline == "first") one$glucose[1] else if (baseline == "zero") 0 else 120
  y <- one$glucose - base
  sum(diff(one$time_min) * (head(y, -1) + tail(y, -1)) / 2)
}
cases <- lapply(c("zero", "first", "value"), function(baseline) {
  units <- split(d, d$animal)
  areas <- vapply(units, area, 0, baseline = baseline)
  groups <- vapply(units, function(unit) unit$group[1], "")
  list(case = paste("R12", baseline), baseline = baseline,
       units = lapply(names(units), function(id) list(unit = id, group = groups[[id]], area = areas[[id]])))
})
units <- cases[[2]]$units
group <- vapply(units, function(row) row$group, "")
areas <- vapply(units, function(row) row$area, 0)
fitted <- oneway.test(areas ~ group, var.equal = FALSE)
cases[[length(cases) + 1]] <- htest("R12 first Welch ANOVA", "R12", "welch_anova",
  sort(unique(group)), fitted)
write_keys("auc", cases)
