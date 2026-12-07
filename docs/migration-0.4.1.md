# Migrating from raso 0.4.0 to 0.4.1

0.4.1 fixes results without changing any API: no code needs to change. This page lists which results change, so that
a pipeline pinned to 0.4.0's output knows what to expect. The full list of changes is in the
[changelog](../CHANGELOG.md).

## k-means and Gaussian mixtures: greedy k-means++ seeding

k-means++ seeding now follows scikit-learn's greedy rule (Rust, Python and JavaScript alike): each centre after the
first is the best of `2 + floor(ln k)` candidates drawn with probability proportional to the squared distance to the
nearest centre so far, the best being the one that leaves the lowest potential (the first on a tie). 0.4.0 drew one
candidate per centre.

**What changes for the same parameters and seed:**

- `KMeans` with k-means++ seeding and `n_clusters` of 2 or more: the seeding draws more numbers from the seed's
  stream, so every restart after the first centre starts elsewhere, and the result can differ, for any `n_init`;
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
