# Data playground

The playground has two equally capable views: **Single method** provides one
large canvas; **Compare two methods** provides independent A/B projection
settings, shared cluster colors and linked hover. All ten projection methods
and all five clusterers are available in both views; choose **None** for one
color. Clustering uses the selected original features, after optional
standardization, and is computed once per run. It never clusters a projection.

## Local tables

Open or drop a CSV/Parquet file in the shared dataset bar. Files are parsed and
processed locally; no table data is uploaded or sent to an API. The browser
fetches only application assets. The app does not persist uploaded data.

- CSV uses a header row and comma separators. Quoted commas, newlines, escaped
  quotes, UTF-8 BOMs and CRLF are supported. Duplicate/blank headers, malformed
  quotes and ragged rows produce errors rather than silent reshaping.
- Parquet uses `hyparquet` and `hyparquet-compressors` (including Snappy). Only
  flat scalar tables are supported; nested/repeated fields are rejected.
- Numeric feature columns are selected automatically when all nonmissing
  entries are numeric. Text/mixed columns remain available for explicit
  selection. Choose a separate label/ID column for the hover tooltip, or use
  source row numbers. Labels are escaped as text and truncated to 256 characters.
- Missing, nonnumeric and non-finite values in **selected features** cause that
  row to be dropped. Missing labels do not drop rows. The result reports the
  dropped count. Unsafe Parquet bigint values are not converted to lossy doubles.
- Optional subsampling is without replacement, seeded, and occurs **after**
  incomplete rows are removed. If the requested count exceeds the complete-row
  count, all complete rows are used. Source row IDs remain aligned with points.
- Optional z-scores use the mean and population standard deviation of the
  included sample. Constant columns become zero. Values are scaled before
  moment calculations to avoid overflow on large finite inputs.

## Limits and large runs

Limits apply to the whole opened file, before selecting columns or sampling:
**64 MiB file size, 100,000 rows, 256 columns, and 5 million cells**. Parquet
metadata also limits declared decompressed column data to **256 MiB**. These are
input ceilings, not promises that every method or browser can fit every table.
In-memory strings/objects, copies and algorithms require additional memory.

There is no 2,000-row computation cap. PCA, PPCA, SVD, k-Means and Gaussian
mixtures can use larger tables; feature count and covariance type still matter.
When a selected dense method has more than 2,000 rows, the UI estimates one
full distance matrix (`8 * n²` bytes), advises sampling and asks for an explicit
run acknowledgment. MDS, Kernel PCA, spectral embedding and Isomap can require
cubic work; exact neighbor/density methods can require quadratic work. The
estimate is not a peak-memory bound. Many features also trigger an advisory for
PCA/SVD and full/tied GMM covariance.

Parsing, preparation and fitting run in a dedicated Web Worker. **Cancel**
terminates that worker and any synchronous numerical work, and a fresh worker
handles the next run. Controls are disabled during work; completed plots retain
their own settings and are marked stale after edits. An error never silently
substitutes another method or truncates rows. Browser memory exhaustion may
still require using a smaller file/sample.

## Development and verification

From the repository root:

```sh
wasm-pack build bindings/wasm --target web --out-dir ../../web/src/wasm --no-pack
cd web
bun install --frozen-lockfile
bun run check
bun test tests
bun run build
bun run dev --host 127.0.0.1 --port 5199
```

In another terminal inside `web/`, run the persistent Chromium verification:

```sh
# Use an installed Chromium, or omit CHROMIUM_PATH after installing Playwright's browser.
CHROMIUM_PATH=/usr/bin/chromium bun run test:browser
```

`PLAYGROUND_URL` defaults to `http://127.0.0.1:5199/raso/` and can target a
production preview. `SCREENSHOT_DIR` defaults to `/tmp/raso-playground-browser`.
The browser harness verifies both modes, real CSV and Snappy Parquet uploads,
drag-and-drop, feature selection, standardization, label/linked hover, all five
clusterers, a 20,000-row PCA run, dense-run cancellation, seeded subsampling,
invalid-file recovery, 390px layouts, and no page errors or external requests.
