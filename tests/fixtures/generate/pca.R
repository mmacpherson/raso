# PCA cross-check fixtures from R stats::prcomp, on the inputs written by pca.py.
# R is GPL: it is only run here to produce reference numbers.
#
# Run from the repository root (needs jsonlite 2.0.0):
#     Rscript tests/fixtures/generate/pca.R
source("tests/fixtures/generate/_common.R")

for (name in c("tall", "wide", "rank_deficient", "anisotropic",
               "large_offset", "truncated")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/pca/%s.json", name))
  k <- input$n_components
  model <- prcomp(input$train, center = TRUE, scale. = FALSE)
  variance <- model$sdev^2
  rotation <- model$rotation[, seq_len(k), drop = FALSE]
  center <- function(x) sweep(x, 2, model$center)
  write_fixture(sprintf("tests/fixtures/pca/%s.r.json", name), "pca.R",
    list(R = as.character(getRversion()), stats = as.character(packageVersion("stats"))),
    list(
      mean = unname(model$center),
      components = unname(t(rotation)),
      explained_variance = variance[seq_len(k)],
      explained_variance_ratio = variance[seq_len(k)] / sum(variance),
      train_scores = unname(center(input$train) %*% rotation),
      test_scores = unname(center(input$test) %*% rotation)
    ))
}
