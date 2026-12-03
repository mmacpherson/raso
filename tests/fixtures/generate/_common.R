# Shared JSON writer for the R fixture generators.
#
# The committed R fixtures were produced with R 4.6.2 and dbscan 1.3.0,
# fastcluster 1.3.0 and mclust 6.1.4 (stats and base ship with R). Each
# fixture's "packages" field records R and the package it cross-checks. Not
# recorded there: jsonlite 2.0.0 (writes the fixtures) and Rcpp 1.1.2 (needed by
# dbscan). To install these into a private library, from the repository root:
#     export R_LIBS_USER="$HOME/raso-fixture-rlib"; mkdir -p "$R_LIBS_USER"
#     Rscript -e 'options(repos = "https://cloud.r-project.org")
#       lib <- Sys.getenv("R_LIBS_USER")
#       install.packages("remotes", lib = lib)
#       library(remotes, lib.loc = lib)
#       for (p in list(c("jsonlite", "2.0.0"), c("Rcpp", "1.1.2"),
#                      c("dbscan", "1.3.0"), c("fastcluster", "1.3.0"),
#                      c("mclust", "6.1.4")))
#         install_version(p[1], p[2], lib = lib, upgrade = "never")'
# then run each generator with Rscript. Other dependencies are not pinned.
write_fixture <- function(path, generator, packages, payload) {
  record <- c(list(
    generator = jsonlite::unbox(paste0("tests/fixtures/generate/", generator)),
    packages = lapply(packages, jsonlite::unbox),
    generated = jsonlite::unbox(format(Sys.Date()))
  ), payload)
  encode <- function(x) jsonlite::toJSON(x, digits = I(17))
  fields <- vapply(record, function(x) as.character(encode(x)), "")
  # Keep the old date when nothing else changed.
  if (file.exists(path)) {
    old <- readLines(path)
    new <- sprintf(' "%s": %s', names(fields), fields)
    strip <- function(l) sub(",$", "", l[!grepl('^ "generated"|^[{}]$', l)])
    if (identical(strip(old), strip(new))) {
      fields[["generated"]] <- sub(',$', "", sub('^ "generated": ', "",
        grep('^ "generated"', old, value = TRUE)))
    }
  }
  body <- paste(sprintf(' "%s": %s', names(fields), fields), collapse = ",\n")
  writeLines(paste0("{\n", body, "\n}"), path)
  cat(path, file.size(path), "\n")
}
