# Playground redesign and local table upload verification

Branch: `feat/web-playground-upload`, based on `9387354`, in isolated worktree
`raso-web-upload`. Core Rust and bindings are unchanged. No push was performed.

## Delivered behavior

- Equal-footing **Single method** and **Compare two methods** views, with all
  ten projections, all five clusterers, and optional unclustered coloring.
  Each projection has its own contextual controls. Single mode has a larger
  canvas; compare mode shares original-feature labels and linked hover.
- One shared dataset bar for built-ins and local CSV/Parquet files, picker and
  drag/drop, automatic numeric-column selection, individual feature toggles,
  optional label/ID, z-scores, and deterministic sampling without replacement.
- Incomplete/non-finite selected-feature rows are counted and dropped before
  sampling; IDs retain their source-row association. No silent row truncation.
- Explicit file/row/column/cell ceilings, declared Parquet decoded-size limit,
  method-aware dense-run advisories and acknowledgment, and no 2,000-row cap.
- Parsing, preparation, and numerical fitting run in a disposable Web Worker.
  Cancel terminates synchronous work; subsequent runs get a fresh worker.
  Previous results retain their own metadata and are visibly stale after edits.
- Plain UI copy and neutral built-in descriptions; removed the old dedicated
  UMAP/HDBSCAN view and dataset-specific preference settings.

Detailed data semantics, limits and reproduction commands are in
[web/README.md](../web/README.md).

## Gates

- Built bindings with `wasm-pack build bindings/wasm --target web --out-dir
  ../../web/src/wasm --no-pack` for real-backend tests and browser execution.
- `bun run check`: **0 errors, 0 warnings**.
- `bun test tests`: **63 passed, 0 failed**. Includes CSV quoting/header/shape
  handling, real Parquet (including Snappy, null and NaN), feature selection,
  missing-row counts, standardization (constant and extreme finite values),
  seeded sampling/row alignment, input ceilings, each projection in each mode,
  all clusterers in each mode, and existing numerical-binding tests.
- `bun run build`: production build passed, including worker/assets.
- `git diff --check`: clean.

## Browser verification

The browser connector reported no available browser. Used local headless
Chromium with the committed Playwright harness
`web/tests/browser/verify-playground.mjs`, against both Vite development and
production preview served under `/raso/`.

Confirmed:

- Both modes expose all ten projections and six coloring choices (five plus
  None), and single mode uses the larger canvas.
- Actual CSV file-picker upload, feature exclusion, z-score toggle, six complete
  rows plotted and two incomplete rows reported, labels in hover tooltips.
- Actual Snappy Parquet file via drag/drop; matching labels appear in both
  panels during linked hover.
- All five clustering selections run successfully in comparison mode.
- **20,000 rows** fit through PCA without truncation or a dense-method advisory.
- MDS shows a size advisory and requires acknowledgment. Cancellation after
  projection computation starts on a 6,000-row sample remains responsive;
  a subsequent PCA run on a 300-row seeded sample succeeds.
- Invalid CSV reports its error without replacing the current table; a valid
  subsequent run works.
- Desktop (1440px) and mobile (390px) screenshots inspected; both modes and
  uploads render without horizontal overflow. **No page errors and no external
  requests**, including during uploads.

Screenshots are local verification artifacts under `/tmp/raso-playground-production`
(desktop compare, desktop CSV single, mobile CSV single, mobile Parquet compare,
and mobile Parquet single). Run the harness to regenerate them.

## Practical limits

Input ceilings do not bound peak browser memory. Object/string storage and
algorithm matrices add memory; dense algorithms can still exceed browser
resources after an acknowledged run. Full/tied GMM covariance and high feature
counts also add cost. Nested/repeated Parquet is rejected. CSV expects a comma
separator and header; empty physical lines are ignored. Numeric mixed-text
columns need explicit selection. Data remains in memory for this page session;
there is no upload endpoint or persistence. Tests cover Chromium, not every
browser engine or every Parquet writer/codec combination. Remote CI was not run.
