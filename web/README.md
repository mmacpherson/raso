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
PCA, SVD, PPCA (when there are also many rows) and full/tied GMM covariance.

Parsing, preparation and fitting run in a dedicated Web Worker. **Cancel**
terminates that worker and any synchronous numerical work, and a fresh worker
handles the next run. A change to the dataset, a method or a setting runs by
itself once typing has paused when the fit is fast (below), and starts again if
another change comes while it runs; completed plots stay on the page, dimmed,
until the new result replaces them. Recoloring (the dataset's own groups, none,
or a clustering already fitted) never refits. A value that cannot run, such as
an empty field, is named under the controls and waits. An error never silently
substitutes another method or truncates rows. Browser memory exhaustion may
still require using a smaller file/sample.

## Which changes run by themselves

A change whose fit is expected to take about two seconds or less runs at once
(after a 450 ms pause); a slower one keeps the previous result and shows a
**Run** button that says how long it will take. Which is which is decided by a
row count per method (`FAST_ROWS` in `src/lib/autorun.ts`), measured in this
module's WebAssembly build on one desktop machine with the demo's defaults. At or
under the count a change runs by itself; **past it the page always asks**, in
single and in compare mode (either method past its count asks, and so does a
clustering past its count), whatever any timing says:

| Method | Rows fitted in about 2 s |
| --- | --- |
| PCA, SVD, PPCA | any (a few milliseconds up to 5,000 rows) |
| UMAP | 1,800 |
| PaCMAP | 1,500 |
| Classical MDS | 700 |
| t-SNE, Kernel PCA, spectral embedding, Isomap | 450 |
| k-Means | 50,000 |
| Gaussian mixture | 20,000 |
| HDBSCAN | 7,000 |
| DBSCAN, agglomerative | 5,000 |

The timing probe (below) supplies the time shown on the button; it never decides
that a run starts by itself: on CI the probe's estimate for t-SNE on 1,000 rows
was once far too low (at most 2 s, for a fit that took 11.7 s: an underestimate of
at least six times), the fit started unasked, and the cause was not established.
What
this costs: a machine much faster than the measured one no longer gets automatic
runs past the counts, whatever the estimate. When the two timings of an iterative
method (t-SNE, UMAP, PaCMAP) do not show more iterations taking longer, even after
measuring again, there is no estimate and the button has no time.

The size advisory always asks first.

## Estimated time

The estimate comes from timing probes, not from the running fit. For slow
methods on more than a few hundred rows, the demo times each on a sample of the
selected rows (`src/lib/estimate.ts`) and scales the timing to all of them:
before a run in a separate worker, and again in the run's own worker before the
fit. While fitting it shows elapsed time, and the estimated total and remainder;
the bar is elapsed time against the estimate.

If the probe before a run has said nothing after 15 seconds (`PROBE_DEADLINE_MS`), the page stops waiting: it shows the Run button without a time, and a probe answer that comes later fills the time in.

Beside it, the page shows the progress the running fit reports: the current
phase and its own bar, and during a main loop an estimate of the time left in
that phase or run (`src/lib/fitprogress.ts`). It is an estimate, never a bound.

| Method | Cost model, for n rows and T iterations |
|---|---|
| t-SNE | n² · setup + T · n² |
| UMAP | n · setup + T · n |
| PaCMAP | n² · setup + T · n |
| Classical MDS | n^2.4 |
| Kernel PCA | n^3.4 |
| Spectral embedding | n^3.3 |
| Isomap | n^3.2 |
| HDBSCAN, DBSCAN, agglomerative | n² |
| PCA, SVD, PPCA | not estimated: quick at this size |
| k-Means, Gaussian mixture | not estimated: depends on convergence |

The column count enters through the timing itself. Under V8, estimates were
mostly within about 25% on 700 to 8,000 rows; the cubic methods vary the most.
Each worker runs every probe once before timing it, so that V8 has optimized the
code: this also makes the following fit faster. The probes report progress, to
nobody, as a real fit does; the fit is then faster in Chromium than without the
probe, because the browser optimizes the progress-reporting path first (measured:
Isomap on 1,000 points 101.9 s to 47.5 s, with identical results; a browser
effect, not a change to the library).

The estimate is a heuristic. It assumes the probe sample is representative of the
rows and that the machine's speed stays the same between the probe and the fit: a
sample whose neighbour graph is disconnected, a slower or throttled machine after
the probe, or a change in load can make it wrong. When a fit passes its estimate
the page says so. The probes cost a few seconds for the dense methods (about 4 s
for Isomap on 1,000 points), shown as "Timing a sample…". Run starts a new worker,
which times the sample again before the fit (the warm-up is why it does), so a
run that follows an estimate pays for the probe twice.

## Development and verification

From the repository root:

```sh
make test-web      # wasm-pack build, bun install, check, test, build
make test-browser  # the same, then the built app driven in Chromium
cd web && bun run dev --host 127.0.0.1 --port 5199
```

CI and the Pages deploy pin the wasm-pack version named in the `Makefile`.

The browser test needs node and Chromium: Playwright's own
(`cd web && bunx playwright install chromium`) or `CHROMIUM_PATH=/usr/bin/chromium`.
It serves `web/dist` itself on port 5199; set `PLAYGROUND_URL` to test a server
that is already running. `make test-browser` writes screenshots to
`web/test-results`; set `SCREENSHOT_DIR` to change that.
The browser harness verifies both modes, real CSV and Snappy Parquet uploads,
drag-and-drop, feature selection, standardization, label/linked hover, all five
clusterers, a 20,000-row PCA run, dense-run cancellation, seeded subsampling,
invalid-file recovery, 390px layouts, the settings offered for every method,
refusal messages, and no page errors or external requests.
