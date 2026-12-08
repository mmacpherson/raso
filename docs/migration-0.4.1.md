# Migrating from raso 0.4.0 to 0.4.1

0.4.1 changes results, not the API: nothing is removed or renamed, so code written for 0.4.0 builds and runs. One error
variant is new, `UmapError::NumericalOverflow` (the error enums are `#[non_exhaustive]`), and two UMAP fits that used to
succeed with unusable results now return it. This page lists which results change, so that a pipeline pinned to
0.4.0's output knows what to expect. The full list of changes is in the [changelog](../CHANGELOG.md).

**What changes results, for the same parameters and seed:**

- **UMAP's neighbour graph** ([below](#umap-the-fuzzy-graphs-bandwidth-rules)): data with exact duplicate rows,
  `n_neighbors = 2`, very small distances, and rows whose bandwidth reaches the new floor.
- **k-means and Gaussian mixtures** ([below](#k-means-and-gaussian-mixtures-greedy-k-means-seeding)): k-means++
  seeding is greedy, so seeded fits can differ.
- **New UMAP errors** ([below](#umap-errors-instead-of-non-finite-results)): neighbour distances that overflow, and
  embeddings with non-finite coordinates, are now `NumericalOverflow`.

**What does not:** every other estimator, and the WebAssembly progress speed-up for MDS, Isomap, spectral embedding and
kernel PCA, which leaves every result and progress event bitwise the same. The UMAP `n_neighbors` convention and
`transform` changes in 0.4.1 are documentation only.

**Measured scope.** Release builds of 0.4.0 (the `v0.4.0` tag) and 0.4.1 were compared on 122 outputs: every
estimator on blobs, an S-curve, nested clusters and iris (k-means at `n_init` 1 and 10, Gaussian mixtures at 1 and 3,
UMAP `transform`), and UMAP at `n_neighbors` 2, 5, 10, 15 and 30 on its fixture inputs (blobs, S-curve, nested
clusters, iris, `nn_data`, three spectral-layout cases, a 240-point swiss roll and two six-point duplicates cases) and
on blobs scaled by 1e-12. 94 were bitwise identical, every output of the other twelve estimators among them. The 28
that changed are UMAP's (20: k = 2 on 10 of the 12 inputs, iris at every k, the scaled blobs at every k, the
duplicates case at 5, and `transform` on iris) and k-means' and Gaussian mixtures' (8 of 16, on blobs, iris and the
S-curve). Fits with a progress callback and their progress events agreed the same way (71 of 72; UMAP on iris
changed, its events did not), and the WebAssembly build showed the same changes. This is what these inputs show, not
a guarantee for other data.

## UMAP: the fuzzy graph's bandwidth rules

raso's UMAP graph now follows umap-learn's `smooth_knn_dist` in two rules (Rust, Python and JavaScript alike):

| | 0.4.0 | 0.4.1 |
|---|---|---|
| rho, the distance subtracted before each membership | the nearest neighbour's distance, 0 for a point with an exact duplicate | the nearest *positive* neighbour distance (0 only if every neighbour is a duplicate), as in McInnes et al. and umap-learn |
| smallest bandwidth | an absolute 1e-10 | 1e-3 times the row's mean neighbour distance, counting the point's own zero distance as umap-learn does (k distances over k + 1; the mean over all rows when rho is 0), umap-learn's `MIN_K_DIST_SCALE` |

**What changes for the same parameters and seed.** Any row where either rule differs: a row with an exact duplicate,
or a row where the new floor binds (its bandwidth search ends below the floor) or the old one did. In particular:

- **Exact duplicate rows.** iris, which has one duplicate pair, changed at every `n_neighbors` measured (2, 5, 10, 15
  and 30).
- **`n_neighbors = 2`.** raso's target, log2(2) = 1, is met by the nearest neighbour alone, so the search usually ends
  at the floor and the floor sets the second neighbour's membership. The k = 2 fit changed on 10 of the 12 inputs
  measured; on the two six-point duplicates cases it did not. A row whose two neighbours are at the same distance keeps
  both memberships at 1 and does not change.
- **Very small distances.** On blobs scaled by 1e-12, which 0.4.0 turned into a graph of memberships near 1, every
  `n_neighbors` measured changed. The graph is now approximately the one at ordinary scale: on the 240-point swiss
  roll scaled down to 1e-14, the same edges with weights within 2e-5. This was measured on that input; the bandwidth
  search does not reach scales near 1e±100.
- **Rows where the floor binds** at ordinary scale, such as tightly spaced neighbours with one far one: the
  six points 0, 1, 1.000001, 1.000002, 1.000003, 1.001 change at `n_neighbors = 5`.

**`transform`.** Its algorithm is unchanged, including its own rho and absolute 1e-10 floor
([docs/methods.md](methods.md#neighbour-counts-and-the-reference-libraries)). It places new rows against the fitted
embedding, so wherever the fit changes, transformed coordinates change too: in the comparison, `transform` on iris
changed because the iris fit did.

## UMAP: errors instead of non-finite results

- **Overflowing distances.** Finite rows whose neighbour distance overflows `f64` (Euclidean or cosine coordinates
  beyond about 1e154) are now an error, `NumericalOverflow` (Python `ValueError`, JavaScript code
  `NumericalOverflow`), instead of a fit on a graph built from infinite or NaN distances.
- **Non-finite embeddings.** A fit that used to return non-finite coordinates now returns an error,
  `NumericalOverflow` (Python `ValueError`, JavaScript code `NumericalOverflow`), including a fit stopped early by an
  observer. This happens when the optimiser's steps overflow, for example with a `learning_rate` near `f64::MAX`.

Neither changes a fit whose distances and coordinates are finite.

## k-means and Gaussian mixtures: greedy k-means++ seeding

k-means++ seeding now follows scikit-learn's greedy rule (Rust, Python and JavaScript alike): each centre after the
first is the best of `2 + floor(ln k)` candidates drawn with probability proportional to the squared distance to the
nearest centre so far, the best being the one that leaves the lowest potential (the first on a tie). 0.4.0 drew one
candidate per centre.

**What changes for the same parameters and seed:**

- `KMeans` with k-means++ seeding and `n_clusters` of 2 or more: the seeding draws more numbers from the seed's
  stream, which can change later centres and subsequent restarts, so the result can differ, for any `n_init`;
- `GaussianMixture` with its default start: each restart starts from a one-start k-means, so its result can differ
  too.

**What does not change:** `KMeans` with `n_clusters = 1` (no draws after the first centre) or with fixed starting
centres (`init_centers`, Python `init=array`, JavaScript `initCenters`); `GaussianMixture` with `n_components = 1`, or
given all three initial parameters (`weights_init`, `means_init` and `precisions_init`; with fewer, the rest are still
estimated from a k-means start, which changes); every other estimator. No other method seeds through
k-means.

**Quality:** one start is far less likely to split a group. On the playground's five 10-D blobs, one start missed the
groups for 6 of 400 seeds, against 76 in 0.4.0 (scikit-learn: 2; its random stream differs, so results agree
statistically, not seed by seed). With the default `n_init` of 10, neither version missed in 400 seeds.
