# Classical MDS cross-check fixtures from R stats::cmdscale (GPL: only run), on
# the inputs written by mds.py.
#     Rscript tests/fixtures/generate/mds.R
source("tests/fixtures/generate/_common.R")

for (name in c("euclidean", "rank_two", "cityblock", "large_scale")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/mds/%s.json", name))
  k <- input$n_components
  model <- suppressWarnings(cmdscale(as.dist(input$distances), k = k, eig = TRUE))
  positive <- sum(model$eig[seq_len(k)] > 1e-10 * model$eig[1])
  embedding <- matrix(0, nrow(input$distances), k)
  embedding[, seq_len(positive)] <- model$points[, seq_len(positive)]
  write_fixture(sprintf("tests/fixtures/mds/%s.r.json", name), "mds.R",
    list(R = as.character(getRversion()), stats = as.character(packageVersion("stats"))),
    list(eigenvalues = model$eig, embedding = embedding))
}
