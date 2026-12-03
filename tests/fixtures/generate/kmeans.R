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

# Lloyd traces from the fixed starts of kmeans.py.
for (name in c("overlapping", "five_dimensional", "separated")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/kmeans/trace_%s.json", name))
  x <- input$data
  init <- input$init
  runs <- lapply(seq_len(nrow(input$runs)), function(i) {
    run <- input$runs[i, ]
    # R warns when it stops at iter.max, which these runs do on purpose.
    model <- suppressWarnings(
      kmeans(x, centers = init, algorithm = "Lloyd", iter.max = run$max_iter))
    list(max_iter = jsonlite::unbox(run$max_iter), labels = unname(model$cluster) - 1L,
         centers = unname(model$centers), inertia = jsonlite::unbox(model$tot.withinss))
  })
  write_fixture(sprintf("tests/fixtures/kmeans/trace_%s.r.json", name), "kmeans.R",
    list(R = as.character(getRversion()), stats = as.character(packageVersion("stats"))),
    list(runs = runs))
}
