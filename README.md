# raso

<p align="center">
  <img src="assets/raso-banner.jpg" alt="raso — high dimensions, low profile." width="100%">
</p>

[![CI](https://github.com/mmacpherson/raso/actions/workflows/ci.yml/badge.svg)](https://github.com/mmacpherson/raso/actions/workflows/ci.yml)
[![Pages](https://github.com/mmacpherson/raso/actions/workflows/pages.yml/badge.svg)](https://mmacpherson.github.io/raso/)

[![PyPI](https://img.shields.io/pypi/v/raso.svg)](https://pypi.org/project/raso/)
[![crates.io](https://img.shields.io/crates/v/raso.svg)](https://crates.io/crates/raso)
[![Python versions](https://img.shields.io/pypi/pyversions/raso.svg)](https://pypi.org/project/raso/)
[![Downloads](https://img.shields.io/pypi/dm/raso.svg)](https://pypi.org/project/raso/)

[![License](https://img.shields.io/github/license/mmacpherson/raso.svg)](https://github.com/mmacpherson/raso/blob/main/LICENSE)
[![Operating System](https://img.shields.io/badge/OS-Linux_%7C_macOS_%7C_Windows-blue)](https://pypi.org/project/raso/)
[![Built with uv](https://img.shields.io/badge/Built%20with-uv-purple.svg)](https://github.com/astral-sh/uv)

**High dimensions, low profile.**

Pure-Rust dimensionality reduction and clustering, available as a Rust crate, a Python package, and a WebAssembly module, with an [interactive demo](https://mmacpherson.github.io/raso/) for comparing methods side by side.

- **Projection:** PCA, truncated SVD, probabilistic PCA, kernel PCA, classical MDS, Isomap, spectral embedding, t-SNE, UMAP, PaCMAP
- **Clustering:** k-means, Gaussian mixtures, agglomerative, DBSCAN, HDBSCAN

No Numba, LLVM, or native BLAS/LAPACK dependencies.

*Raso* (Spanish: flat, level, open, unobstructed) is about flattening high-dimensional embeddings into a 2D/3D plane where structure and clusters become legible.

## Quick start

> Coming from 0.3, see [Migrating to 0.4](docs/migration-0.4.md). From 0.4.0, see
> [Migrating to 0.4.1](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md) for the results that change.

### Python

```bash
pip install raso
```

One `abi3` wheel per platform covers Python 3.11 and later.

```python
import numpy as np
from raso import HDBSCAN, KernelPCA, PaCMAP, UMAP

X = np.random.default_rng(42).normal(size=(200, 32))

coords = UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=42).fit_transform(X)
labels = HDBSCAN(min_cluster_size=5).fit_predict(coords)

kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.1).fit_transform(X)
pacmap = PaCMAP(n_neighbors=10, random_state=42).fit_transform(X)
```

All fifteen estimators take dense array-like input of real numbers ([what is accepted](bindings/python/README.md)) and
follow scikit-learn's estimator protocol without requiring scikit-learn at runtime
([details](docs/methods.md#the-python-estimator-protocol)).

### Rust

```toml
[dependencies]
raso = "0.4"
ndarray = "0.16"
```

```rust
use ndarray::array;
use raso::cluster::hdbscan::DistanceMetric as HdbscanMetric;
use raso::cluster::{Hdbscan, KMeans};
use raso::projection::umap::DistanceMetric as UmapMetric;
use raso::projection::{Pca, Umap};

let data = array![
    [0.0, 0.0, 0.1], [0.2, 0.1, 0.0], [0.1, 0.3, 0.2],
    [10.0, 10.0, 9.9], [10.2, 10.1, 10.0], [10.1, 10.3, 9.8],
];

let linear = Pca::new().n_components(2).fit_transform(data.view())?;
let coords = Umap::new()
    .n_neighbors(2)
    .n_components(2)
    .min_dist(0.1)
    .metric(UmapMetric::Euclidean)
    .random_state(42)
    .fit_transform(data.view())?;
let clusters = Hdbscan::new()
    .min_cluster_size(2)
    .metric(HdbscanMetric::Euclidean)
    .fit(coords.view())?;
let hdbscan_labels = clusters.labels();
let km = KMeans::new().n_clusters(2).random_state(42).fit_predict(data.view())?;
```

Each estimator is a settings value: `fit(&self)` returns a fitted model that holds the results and any
out-of-sample methods. See [Parameters and fitted models](#parameters-and-fitted-models).

`rayon` parallelism is on by default through the `parallel` feature, the crate's only feature from 0.4. Disable it for
single-threaded or `wasm32-unknown-unknown` builds:

```toml
[dependencies]
raso = { version = "0.4", default-features = false }
```

In 0.3.0, `default-features = false` disables every algorithm; see [the migration guide](docs/migration-0.4.md#cargo-features).

### JavaScript and TypeScript (WebAssembly)

```bash
npm install @mmacpherson/raso
```

The package, `@mmacpherson/raso` in [bindings/wasm/js](bindings/wasm/js), is published on npm. It mirrors the Rust API: each estimator has `fit(x, options)`, which returns a model to free, plus a one-shot
`fitTransform` or `fitPredict`. Data is a row-major `{ data, rows, cols }` matrix (a `Float32Array` or nested arrays are
converted), options are camelCase objects whose omitted fields keep the Rust defaults, and every error the binding
raises is a `RasoError` with a stable `code`. The package's own README,
[bindings/wasm/js/README.md](bindings/wasm/js/README.md), is the package page on [npm](https://www.npmjs.com/package/@mmacpherson/raso).

```ts
import { init, Umap, Hdbscan } from "@mmacpherson/raso";

await init(); // in Node or Bun, pass the .wasm bytes: init(bytes)
const x = { data: new Float64Array(rows * cols), rows, cols };
const umap = Umap.fit(x, { nNeighbors: 15, randomState: 42 });
const labels = Hdbscan.fitPredict(umap.embedding, { minClusterSize: 5 });
const projected = umap.transform(newRows);
umap.free(); // models hold WebAssembly memory; free() is idempotent
```

Where the runtime supports explicit resource management, `using umap = Umap.fit(x)` frees the model at the end of the
block; typing `using` needs TypeScript 5.2 or later with the `esnext.disposable` lib. A model that is never freed is
released when it is garbage collected, but collection may come late or not at all, so free models you are done with.
`Model` is the type of any fitted model.

Fits are synchronous and single-threaded, so run large ones in a Web Worker, as the demo does. After a Rust panic (a
WebAssembly trap), the module is unusable and every call that enters WebAssembly throws `RasoError` code `Poisoned`; `isReady()`, `isPoisoned()`, a model's `disposed` and `free()` stay usable, and a freed model throws `Disposed` first. Start a fresh worker. A seed reproduces a layout on the same platform, not between the browser and native code; see
[Reproducibility](#reproducibility).

## Methods

`n` samples, `d` features, `k` neighbours, clusters or components as the method uses them. The figures describe the
dense implementations here. "Bounded" eigensolvers are cyclic Jacobi with a fixed sweep limit, so their cubic
terms are per sweep. Every method takes dense input. Details and caveats are in [docs/methods.md](docs/methods.md).

| Method (Rust / Python) | New samples | Time | Memory |
| --- | --- | --- | --- |
| PCA (`Pca` / `PCA`) | `transform`, `inverse_transform` | `O(n d² + d³)` | `O(n d + d²)` |
| Truncated SVD (`TruncatedSvd` / `TruncatedSVD`) | `transform`, `inverse_transform` | `O(n d² + d³)` | `O(n d + d²)` |
| Probabilistic PCA (`Ppca` / `PPCA`), `m = min(n, d)` | `transform`, `inverse_transform` | closed form `O(n d m + m³)`; EM `O(n d k + (n + d) k² + k³)` per iteration | closed form `O(n d + m²)`; EM forms no `d × d` or `n × n` matrix |
| Kernel PCA (`KernelPca` / `KernelPCA`) | `transform` | `O(n² d + n³)` | `O(n² + n d)` |
| Classical MDS (`Mds` / `MDS`) | no | `O(n² d + n³)` | `O(n²)` |
| Spectral embedding (`SpectralEmbedding`) | no | `O(n² d + n³)` | `O(n²)` |
| Isomap (`Isomap`) | `transform` | `O(n² d + n³)` | `O(n²)` |
| t-SNE (`Tsne` / `TSNE`) | none: no `transform`; fit again with all the rows | `O(n² d)` affinities, then `O(n²)` per output dimension per iteration | `O(n²)` |
| UMAP (`Umap` / `UMAP`) | `transform` | exact neighbours `O(n² (d + log n))` (each row's distances are sorted in full), then spectral start and SGD epochs over the neighbour graph; `transform` of `m` new rows `O(m n (d + log n))` plus its SGD | `O(n d + n k)`; the spectral start is dense up to 100 points |
| PaCMAP (`Pacmap` / `PaCMAP`) | none: no `transform`; fit again with all the rows | pairs `O(n² (d + log n + k))` (full sort of each row), then `O(n k)` per output dimension per iteration; above 100 features, a reduction first | `O(n²)` |
| k-means (`KMeans`) | `predict`, `transform` | `O(n k d)` per Lloyd iteration, per restart | `O(n d + n k)` |
| Gaussian mixtures (`GaussianMixture`) | `predict`, probabilities | per EM iteration: full `O(n k d² + k d³)`, tied `O(n k d² + d³)`, diagonal and spherical `O(n k d)` | `O(n d + n k + k d²)` |
| Agglomerative (`Agglomerative` / `AgglomerativeClustering`) | no | `O(n² d)` | `O(n²)`; single linkage `O(n)` beside the data |
| DBSCAN (`Dbscan` / `DBSCAN`) | no | `O(n² d)` | `O(n²)` in the worst case |
| HDBSCAN (`Hdbscan` / `HDBSCAN`) | no | `O(n² (d + log n))` | `O(n²)` |

## Parameters and fitted models

From 0.4 every estimator is split in two. The parameters type (`Pca`, `Umap`, `KMeans`, ...) holds only settings, with builder setters, and is `Clone`, `Debug` and `Default`. `fit(&self, x)` returns `Result<Model, Error>`: the model type (`PcaModel`, `UmapModel`, `KMeansModel`, ...) holds the fitted results behind plain getters and has the out-of-sample methods (`transform`, `inverse_transform`, `predict`, ...), and nothing else. A model has no setters, so its results and its `transform` cannot change after fitting, and one parameters value can fit many datasets. The conveniences `fit_transform` (projections), `fit_predict` (all five clusterers), `fit_transform_distances` (MDS) and `fit_transform_affinity` (spectral embedding) remain and return owned arrays. Every clusterer's labels are an `Array1<i32>`.

Models with an embedding or labels also have a consuming `into_embedding()` or `into_labels()`, so the result can be taken without a copy.

The [migration guide](docs/migration-0.4.md#rust-parameters-and-fitted-models) maps each 0.3 call to its 0.4 form.

### Progress and early stop

Every fit can report progress and be stopped early. In Rust, every fit route has a `_with` twin, such as
`fit_with(x, observer)`; some estimators then return the model reached so far, if finalizing it succeeds, and the others
return their `Interrupted` error. `fit` is unchanged. In Python, `fit`, `fit_transform` and `fit_predict` take
`callback=`; a stop before a usable model raises `raso.Interrupted`. In JavaScript and TypeScript, the fit methods take
`{ onProgress }` as a third argument; a stop before a usable model throws a `RasoError` with code `Interrupted`. See
[Progress and early stop](docs/methods.md#progress-and-early-stop).

## Browser playground

The [Pages demo](https://mmacpherson.github.io/raso/) offers **Single method** and
**Compare two methods** with all ten projection methods and five clusterers,
plus unclustered coloring. Both modes use the same built-in or locally uploaded
CSV/Parquet table. Compare panels share source-space colors and linked hover,
with independent projection settings and timing. Axis proportions are preserved;
PPCA on a two-feature input has one output dimension.

Uploads support feature selection, a label/ID column, optional z-score
standardization, and seeded subsampling. Missing/non-finite feature rows are
counted and removed. File limits are 64 MiB, 100,000 rows, 256 columns, and five
million cells (Parquet also has a 256 MiB decoded-size limit). Dense methods get
size advisories rather than a 2,000-row cap. Parsing and fitting run in a
cancellable worker; data is never sent to a server. See [web/README.md](web/README.md)
for exact preparation semantics and reproducible browser checks.

The demo uses the WebAssembly package in [bindings/wasm/js](bindings/wasm/js), `@mmacpherson/raso`. Build and
test it, then the demo:

```bash
make test-web   # builds bindings/wasm/js (wasm-pack + TypeScript), tests it, then tests and builds web/
```

## Reproducibility

The same data, parameters, seed, platform and build give the same result, and the parallel and serial native builds
agree. Results are not guaranteed to be bit-identical across platforms: maths libraries differ in the last bit of
`exp` and `pow`, and for UMAP, t-SNE and spectral embedding that grows into visibly different layouts of equal
quality (measured between native Linux and WebAssembly). umap-learn has the same property.

## Documentation

- [Methods and implementation notes](docs/methods.md): what each method computes, its options and limits
- [Migrating to 0.4](docs/migration-0.4.md): Rust, Python and JavaScript
- [Migrating to 0.4.1](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md): which results change from 0.4.0
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md): building, the test tiers, fixtures and releases
- [Security policy](SECURITY.md)
- API documentation for the crate on [docs.rs](https://docs.rs/raso)

## Development

```bash
make test   # the Rust tests, with and without Rayon
make lint   # formatting, clippy, rustdoc, Python lint and types
```

[CONTRIBUTING.md](CONTRIBUTING.md) lists the prerequisites and the fuller test tiers. The published crate contains the
library only: the reference test suite and its fixtures live in the repository, so `cargo test` works in a clone, not in
the unpacked crate.

## License

MIT — see [LICENSE](LICENSE).
