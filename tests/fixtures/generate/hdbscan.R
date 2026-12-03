# HDBSCAN cross-check fixtures from the R dbscan package (GPL: only run to produce
# numbers), on the inputs written by hdbscan_reference.py. R has a single minPts, which
# counts the point itself and also sets the minimum cluster size, and offers only
# EOM selection without allow_single_cluster. So it runs where
# min_samples = min_cluster_size - 1, with minPts = min_cluster_size.
#
# Run from the repository root (needs dbscan 1.3.0 and jsonlite 2.0.0):
#     Rscript tests/fixtures/generate/hdbscan.R
source("tests/fixtures/generate/_common.R")

for (name in c("blobs", "moons", "nested", "uniform", "duplicates")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/hdbscan/%s.json", name),
                              simplifyDataFrame = FALSE)
  x <- as.matrix(input$data)
  runs <- list()
  for (i in seq_along(input$runs)) {
    run <- input$runs[[i]]
    if (run$min_samples != run$min_cluster_size - 1 || run$method != "eom" ||
        run$allow_single_cluster) next
    d <- dist(x, method = run$metric)
    model <- dbscan::hdbscan(d, minPts = run$min_cluster_size,
                             cluster_selection_epsilon = run$epsilon)
    runs[[length(runs) + 1]] <- list(
      index = jsonlite::unbox(i - 1L),
      labels = unname(model$cluster) - 1L,
      probabilities = unname(model$membership_prob),
      scores = I(unname(model$cluster_scores))
    )
  }
  write_fixture(sprintf("tests/fixtures/hdbscan/%s.r.json", name), "hdbscan.R",
    list(R = as.character(getRversion()), dbscan = as.character(packageVersion("dbscan"))),
    list(runs = runs))
}
