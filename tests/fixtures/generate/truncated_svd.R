# Truncated SVD cross-check fixtures from R base::svd (GPL: only run), on the
# inputs written by truncated_svd.py. Variances use the divisor n, matching the
# definition raso documents.
#     Rscript tests/fixtures/generate/truncated_svd.R
source("tests/fixtures/generate/_common.R")

for (name in c("tall", "wide", "offset", "counts")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/truncated_svd/%s.json", name))
  k <- input$n_components
  model <- svd(input$train)
  v <- model$v[, seq_len(k), drop = FALSE]
  variance <- function(m) colMeans(sweep(m, 2, colMeans(m))^2)
  scores <- input$train %*% v
  write_fixture(sprintf("tests/fixtures/truncated_svd/%s.r.json", name), "truncated_svd.R",
    list(R = as.character(getRversion()), base = as.character(packageVersion("base"))),
    list(
      components = t(v),
      singular_values = model$d[seq_len(k)],
      explained_variance = variance(scores),
      explained_variance_ratio = variance(scores) / sum(variance(input$train)),
      train_scores = scores,
      test_scores = input$test %*% v
    ))
}
