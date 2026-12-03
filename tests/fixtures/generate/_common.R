# Shared JSON writer for the R fixture generators.
#
# The committed R fixtures were produced with R 4.6.2 and dbscan 1.3.0,
# fastcluster 1.3.0 and mclust 6.1.4 (stats and base ship with R). Each
# fixture's "packages" field records R and the package it cross-checks.
# `make fixtures-deps` installs them (see install_deps.R); `make fixtures` runs
# every generator.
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
