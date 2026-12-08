# Migrating from raso 0.4.0 to 0.4.1

0.4.1 fixes results without changing any API: no code needs to change. This page lists which results change, so that
a pipeline pinned to 0.4.0's output knows what to expect. The full list of changes is in the
[changelog](../CHANGELOG.md).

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
- **Overflowing distances.** Finite rows whose neighbour distance overflows `f64` (Euclidean or cosine coordinates
  beyond about 1e154) are now an error, `NumericalOverflow` (Python `ValueError`), instead of a fit on a graph built
  from infinite or NaN distances.
- **Non-finite embeddings.** A fit that used to return non-finite coordinates now returns an error,
  `NumericalOverflow` (Python `ValueError`, JavaScript code `NumericalOverflow`), including a fit stopped early by an
  observer. This happens when the optimiser's steps overflow, for example with a `learning_rate` near `f64::MAX`.
  A fit whose coordinates are finite returns bitwise the same result as before.

**Measured scope.** Release builds of 0.4.0 and 0.4.1 were compared on 122 outputs: every estimator on blobs, an
S-curve, nested clusters and iris, and UMAP at `n_neighbors` 2, 5, 10, 15 and 30 on its fixture inputs (blobs,
S-curve, nested clusters, iris, `nn_data`, the three spectral-layout cases, the swiss roll and the two duplicates
cases) and on blobs scaled by 1e-12. 102 were bitwise identical: every other estimator, and UMAP at 5 to 30 on every
input without duplicates at ordinary scale. The 20 that changed are those listed above, and `UMAP.transform` on iris.
This is what these inputs show, not a guarantee for other data at 5 to 30.

**`transform`.** Its algorithm is unchanged, including its own rho and absolute 1e-10 floor
([docs/methods.md](methods.md#neighbour-counts-and-the-reference-libraries)). It places new rows against the fitted
embedding, so wherever the fit changes, transformed coordinates change too: in the comparison, `transform` on iris
changed because the iris fit did.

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
