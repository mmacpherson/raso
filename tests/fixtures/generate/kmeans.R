# KMeans cross-check fixtures from R stats::kmeans, Hartigan-Wong (GPL: only
# run), on the inputs written by kmeans.py. R requires fewer centres than points,
# so one_per_point is omitted.
#     Rscript tests/fixtures/generate/kmeans.R
source("tests/fixtures/generate/_common.R")

for (name in c("separated", "five_dimensional", "overlapping", "single_cluster", "duplicates")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/kmeans/%s.json", name))
  set.seed(1)
  model <- kmeans(input$data, centers = input$n_clusters, nstart = 200, iter.max = 1000)
  write_fixture(sprintf("tests/fixtures/kmeans/%s.r.json", name), "kmeans.R",
    list(R = as.character(getRversion()), stats = as.character(packageVersion("stats"))),
    list(labels = unname(model$cluster) - 1L, centers = unname(model$centers),
         inertia = jsonlite::unbox(model$tot.withinss)))
}
