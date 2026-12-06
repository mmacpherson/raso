# @mmacpherson/raso

Dimensionality reduction and clustering in pure Rust, compiled to WebAssembly,
with a typed JavaScript and TypeScript API. It is the JavaScript binding of
[raso](https://github.com/mmacpherson/raso), which also has a Rust crate and a
Python package, and it runs the
[browser playground](https://mmacpherson.github.io/raso/).

Fifteen estimators:

- **Projections:** `Pca`, `Ppca`, `TruncatedSvd`, `KernelPca`, `Mds`,
  `SpectralEmbedding`, `Isomap`, `Pacmap`, `Tsne`, `Umap`
- **Clustering:** `KMeans`, `GaussianMixture`, `Dbscan`, `Hdbscan`,
  `Agglomerative`

## Install

```sh
npm install @mmacpherson/raso
```

The package is an ES module with its own type declarations and no runtime
dependencies.

## Load the module

Call and await `init()` once, before any estimator.

In a browser, with a bundler, `init()` fetches `raso_bg.wasm` from next to the
package's JavaScript. If your bundler does not put it there, pass its URL
instead, for example from a bundler's `?url` import of
`@mmacpherson/raso/raso_bg.wasm`. `init` also accepts a `Response`, the bytes,
or a compiled `WebAssembly.Module`. Vite's dependency pre-bundling moves the
package's JavaScript away from the `.wasm` file, so with Vite either exclude
the package, `optimizeDeps: { exclude: ["@mmacpherson/raso"] }`, or pass the
URL.

In Node or Bun, pass the bytes:

```js
import { readFile } from "node:fs/promises";
import { init } from "@mmacpherson/raso";

await init(await readFile(new URL(import.meta.resolve("@mmacpherson/raso/raso_bg.wasm"))));
```

## Data

A matrix is row-major `{ data, rows, cols }` with a `Float64Array`; a
`Float32Array` or nested arrays of numbers are converted. Options are
camelCase objects, and an omitted option keeps the Rust default. A misspelt
option is an error, not ignored.

## Examples

Each estimator has `fit(x, options)`, which returns a model, plus a one-shot
`fitTransform` (projections) or `fitPredict` (clustering).

A linear projection:

```js
import { Pca } from "@mmacpherson/raso";

const x = [
  [1, 2, 3],
  [2, 4, 1],
  [3, 1, 2],
  [4, 3, 5],
];
const pca = Pca.fit(x, { nComponents: 2 });
const scores = pca.transform(x); // { data: Float64Array, rows: 4, cols: 2 }
const ratio = pca.explainedVarianceRatio;
pca.free();
```

A neighbour embedding, with new rows placed in it:

```js
import { Umap } from "@mmacpherson/raso";

const umap = Umap.fit(points, { nNeighbors: 15, randomState: 42 });
const embedding = umap.embedding;
const placed = umap.transform(newPoints);
umap.free();
```

Clustering:

```js
import { Hdbscan, KMeans } from "@mmacpherson/raso";

const labels = Hdbscan.fitPredict(points, { minClusterSize: 5 }); // -1 is noise

const kmeans = KMeans.fit(points, { nClusters: 3, randomState: 0 });
const centers = kmeans.clusterCenters;
const assigned = kmeans.predict(newPoints);
kmeans.free();
```

A seed reproduces a result on the same platform, not between the browser and
native code.

## Freeing models

A fitted model holds WebAssembly memory. Call `free()` when you are done with
it; it is idempotent, and a freed model throws `RasoError` code `Disposed`.
Where the runtime supports explicit resource management, `using model =
Umap.fit(x)` frees it at the end of the block (typing `using` needs
TypeScript 5.2 or later with the `esnext.disposable` lib, as does checking
this package's declarations with `skipLibCheck: false`). A model that is
never freed is released when it is garbage collected, but collection may come
late or not at all. `Model` is the type of any fitted model, for example
`const models: Model[]`.

## Progress and early stop

Every `fit`, `fitTransform` and `fitPredict` takes a third argument,
`{ onProgress }`, called synchronously at each checkpoint with a frozen
`Progress`: `segment`, `phase`, `step`, `total`, `totalKind`, `restart` and
`objective`, with `null` for absence.

```js
import { Tsne } from "@mmacpherson/raso";

const deadline = performance.now() + 5000; // a time budget of 5 s
const tsne = Tsne.fit(points, { perplexity: 30 }, {
  onProgress: (p) => {
    if (p.phase === "optimization") console.log(`${p.step} of ${p.total}`);
    return performance.now() > deadline ? "stop" : undefined;
  },
});
tsne.free();
```

- Return `"stop"` to stop, or nothing to continue. Anything else, a promise
  included, fails the fit with `RasoError` code `InvalidOption`.
- A stop before the fit has a usable model throws code `Interrupted`. A stop
  after one finalizes the model at its last completed step and returns it
  with `stoppedEarly` true (t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures,
  PPCA); `nIter`, or UMAP's `nEpochsRun`, counts what ran. Finalizing can
  still fail with the estimator's ordinary numerical error.
- Whatever `onProgress` throws is rethrown unchanged, and the fit leaves
  nothing behind, unless the WebAssembly module traps during the fit or its
  cleanup: then `Poisoned` is thrown instead.
- Inside `onProgress`, a raso call that enters the WebAssembly module throws
  `Reentrant`; `isReady()`, `isPoisoned()`, a model's `disposed`, and
  `free()` stay usable.
- A fit is synchronous and blocks the thread it runs on, so it takes no
  `AbortSignal`. Run long fits in a Web Worker and post the events to the
  page; to cancel from the page, terminate the worker.

## Errors

Errors the binding raises are `RasoError`s with a stable `code`, such as
`InvalidShape`, `InvalidOption`, `NotInitialized`, `Disposed`, `Interrupted`,
`Reentrant` or `Poisoned`. An error also carries `estimator`, the estimator
that raised it (such as `"Umap"`) when there is one; `details`, structured
data for some codes (such as `{ expected, got }` for `FeatureMismatch`); and
`cause`, the underlying error where there is one, such as the trap behind
`Poisoned`.

After a Rust panic (a WebAssembly trap) the module cannot be used again. Every
call that enters it, a fit, `init`, `version` or a model's getters and
methods, throws `Poisoned`; a freed model throws `Disposed` first.
`isReady()`, `isPoisoned()`, a model's `disposed` and `free()` stay usable.
The remedy is a fresh worker or a page reload.

## Tested environments

CI runs the full API suite against the packed package on Node 20.6 (the oldest
version `engines` allows) and on Node 22, 24 and 26, and builds the demo with
Vite 6 from the packed package and drives it in Chromium. Not tested: Deno,
Bun as a consumer, webpack and other bundlers, server-side rendering, Vite's
dev server, and browsers other than Chromium.

## More

The [repository README](https://github.com/mmacpherson/raso#readme) describes
each method and its implementation, reproducibility across platforms, and the
Rust and Python APIs. License: MIT.
