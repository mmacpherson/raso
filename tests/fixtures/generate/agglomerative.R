# Agglomerative cross-check fixtures from R stats::hclust and R fastcluster, on
# the inputs written by agglomerative.py. Both are only run to produce numbers.
#
# Run from the repository root (needs jsonlite 2.0.0 and fastcluster 1.3.0):
#     Rscript tests/fixtures/generate/agglomerative.R
source("tests/fixtures/generate/_common.R")

distances <- function(x, metric) {
  if (metric == "euclidean") return(dist(x))
  if (metric == "manhattan") return(dist(x, method = "manhattan"))
  unit <- x / sqrt(rowSums(x^2))
  as.dist(1 - unit %*% t(unit))
}

# R encodes leaf i as -i and merge j as j; convert to 0-based node ids.
convert <- function(model, cuts) {
  n <- nrow(model$merge) + 1
  node <- ifelse(model$merge < 0, -model$merge - 1, n + model$merge - 1)
  list(
    children = t(apply(node, 1, sort)),
    distances = model$height,
    labels = lapply(cuts, function(k) unname(cutree(model, k = k)) - 1)
  )
}

for (name in c("blobs", "uniform_2d", "high_dim", "tied_grid", "duplicates")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/agglomerative/%s.json", name),
                              simplifyDataFrame = FALSE)
  runs <- lapply(input$runs, function(run) {
    d <- distances(input$data, run$metric)
    method <- if (run$linkage == "ward") "ward.D2" else run$linkage
    list(
      metric = jsonlite::unbox(run$metric),
      linkage = jsonlite::unbox(run$linkage),
      references = list(
        r_hclust = convert(stats::hclust(d, method = method), input$cuts),
        r_fastcluster = convert(fastcluster::hclust(d, method = method), input$cuts)
      )
    )
  })
  write_fixture(sprintf("tests/fixtures/agglomerative/%s.r.json", name), "agglomerative.R",
    list(R = as.character(getRversion()),
         fastcluster = as.character(packageVersion("fastcluster"))),
    list(runs = runs))
}
