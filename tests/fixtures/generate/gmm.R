# Gaussian mixture cross-check fixtures from mclust (GPL: only run to produce
# numbers), on the inputs written by gmm.py. mclust has no covariance
# regularisation, so the regularised case is omitted. Its BIC has the opposite
# sign; it is negated here.
#     Rscript tests/fixtures/generate/gmm.R
suppressMessages(library(mclust))
source("tests/fixtures/generate/_common.R")

for (name in c("single_component", "separated", "overlapping")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/gmm/%s.json", name),
                              simplifyDataFrame = FALSE)
  x <- as.matrix(input$data)
  k <- input$n_components
  runs <- lapply(c("full", "diag", "spherical", "tied"), function(type) {
    code <- if (k == 1) {
      c(full = "XXX", diag = "XXI", spherical = "XII", tied = "XXX")[[type]]
    } else {
      c(full = "VVV", diag = "VVI", spherical = "VII", tied = "EEE")[[type]]
    }
    model <- Mclust(x, G = k, modelNames = code, verbose = FALSE,
                    control = emControl(tol = c(1e-15, 1e-15), itmax = c(5000, 5000)))
    sigma <- lapply(seq_len(k), function(j) unname(model$parameters$variance$sigma[, , j]))
    if (k == 1) sigma <- list(unname(as.matrix(
      if (type %in% c("full", "tied")) model$parameters$variance$Sigma
      else model$parameters$variance$sigma[, , 1])))
    covariances <- switch(type,
      full = sigma,
      diag = t(vapply(sigma, diag, numeric(ncol(x)))),
      spherical = I(vapply(sigma, function(s) s[1, 1], 0)),
      tied = sigma[[1]])
    weights <- if (k == 1) 1 else model$parameters$pro
    list(covariance_type = jsonlite::unbox(type), model = jsonlite::unbox(code),
         weights = I(unname(weights)),
         means = unname(t(as.matrix(model$parameters$mean))),
         covariances = covariances,
         responsibilities = unname(model$z),
         log_likelihood = jsonlite::unbox(model$loglik),
         bic = jsonlite::unbox(-model$bic))
  })
  write_fixture(sprintf("tests/fixtures/gmm/%s.r.json", name), "gmm.R",
    list(R = as.character(getRversion()), mclust = as.character(packageVersion("mclust"))),
    list(runs = runs))
}

# EM traces from the fixed starts of gmm.py: mclust's me() begins with an M step
# from responsibilities, so k of its iterations follow the initial parameters'
# responsibilities as k of raso's do.
for (name in c("overlapping", "separated")) {
  input <- jsonlite::fromJSON(sprintf("tests/fixtures/gmm/trace_%s.json", name),
                              simplifyDataFrame = FALSE)
  x <- input$data
  runs <- lapply(input$runs, function(run) {
    type <- run$covariance_type
    code <- c(full = "VVV", diag = "VVI", spherical = "VII", tied = "EEE")[[type]]
    z <- run$initial_responsibilities
    states <- lapply(c(1, 5), function(iterations) {
      # mclust warns when it stops at itmax, which these runs do on purpose.
      model <- suppressWarnings(
        me(data = x, modelName = code, z = z,
           control = emControl(tol = c(0, 0), itmax = c(iterations, iterations))))
      k <- ncol(z)
      sigma <- lapply(seq_len(k), function(j) unname(model$parameters$variance$sigma[, , j]))
      covariances <- switch(type,
        full = sigma,
        diag = t(vapply(sigma, diag, numeric(ncol(x)))),
        spherical = I(vapply(sigma, function(s) s[1, 1], 0)),
        tied = sigma[[1]])
      list(max_iter = jsonlite::unbox(iterations), weights = unname(model$parameters$pro),
           means = unname(t(model$parameters$mean)), covariances = covariances)
    })
    list(covariance_type = jsonlite::unbox(type), states = states)
  })
  write_fixture(sprintf("tests/fixtures/gmm/trace_%s.r.json", name), "gmm.R",
    list(R = as.character(getRversion()), mclust = as.character(packageVersion("mclust"))),
    list(runs = runs))
}
