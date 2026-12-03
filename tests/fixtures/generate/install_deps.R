# Install the R packages the committed fixtures were produced with into
# R_LIBS_USER (`make fixtures-deps`). Other dependencies are not pinned.
lib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(lib))
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))
options(repos = "https://cloud.r-project.org")
installed <- function(name) {
  tryCatch(as.character(packageVersion(name, lib.loc = lib)), error = function(e) "")
}
if (!nzchar(installed("remotes"))) install.packages("remotes", lib = lib)
library(remotes, lib.loc = lib)
# jsonlite writes the fixtures; Rcpp is needed by dbscan.
pins <- c(jsonlite = "2.0.0", Rcpp = "1.1.2", dbscan = "1.3.0",
          fastcluster = "1.3.0", mclust = "6.1.4")
for (name in names(pins)) {
  if (installed(name) != pins[[name]]) {
    install_version(name, pins[[name]], lib = lib, upgrade = "never")
  }
  stopifnot(installed(name) == pins[[name]])
}
