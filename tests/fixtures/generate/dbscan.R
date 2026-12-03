# DBSCAN cross-check fixtures from the R dbscan package (GPL: only run to produce
# numbers), on the inputs written by dbscan.py. Cosine runs are omitted.
#
# Run from the repository root (needs dbscan 1.3.0 and jsonlite 2.0.0):
#     Rscript tests/fixtures/generate/dbscan.R
source("tests/fixtures/generate/_common.R")

for (name in c("blobs", "moons", "tied_grid", "shared_border",
               "shared_border_reversed", "duplicates")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/dbscan/%s.json", name),
                              simplifyDataFrame = FALSE)
  x <- as.matrix(input$data)
  runs <- lapply(input$runs, function(run) {
    d <- dist(x, method = run$metric)
    model <- dbscan::dbscan(d, eps = run$eps, minPts = run$min_samples)
    core <- dbscan::is.corepoint(d, eps = run$eps, minPts = run$min_samples)
    list(
      metric = jsonlite::unbox(run$metric),
      eps = jsonlite::unbox(run$eps),
      min_samples = jsonlite::unbox(run$min_samples),
      labels = unname(model$cluster) - 1L,
      core = I(unname(which(core)) - 1L)
    )
  })
  write_fixture(sprintf("tests/fixtures/dbscan/%s.r.json", name), "dbscan.R",
    list(R = as.character(getRversion()), dbscan = as.character(packageVersion("dbscan"))),
    list(runs = runs))
}
