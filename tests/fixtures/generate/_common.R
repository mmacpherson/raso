# Shared JSON writer for the R fixture generators.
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
