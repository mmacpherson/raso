# Migrating from raso 0.4.0 to 0.4.1

0.4.1 fixes results without changing any API: no code needs to change. This page lists which results change, so that
a pipeline pinned to 0.4.0's output knows what to expect. The full list of changes is in the
[changelog](../CHANGELOG.md).

## UMAP: the fuzzy graph's bandwidth rules

raso's UMAP graph now follows umap-learn's `smooth_knn_dist` in two rules (Rust, Python and JavaScript alike):

| | 0.4.0 | 0.4.1 |
|---|---|---|
| rho, the distance subtracted before each membership | the nearest neighbour's distance, 0 for a point with an exact duplicate | the nearest *positive* neighbour distance (0 only if every neighbour is a duplicate), as in McInnes et al. and umap-learn |
| smallest bandwidth | an absolute 1e-10 | 1e-3 times the row's mean neighbour distance (the mean over all rows when rho is 0), umap-learn's `MIN_K_DIST_SCALE` |

**What changes for the same parameters and seed:**

- data with exact duplicate rows (iris, for example, has one duplicate pair): the duplicates' memberships, and so the
  layout;
- `n_neighbors = 2` on any data: raso's target, log2(2) = 1, is met by the nearest neighbour alone, so the bandwidth
  search ends at the floor and the floor sets the second neighbour's membership;
- data whose neighbour distances are below about 1e-10, which 0.4.0 turned into a graph of memberships near 1: the
  graph is now the same as for the data at ordinary scale;
- any row whose bandwidth search ends below 1e-3 of its mean neighbour distance.

On every UMAP fixture input without duplicates (blobs, S-curve, nested clusters, `nn_data`, the spectral-layout
cases and the swiss roll), fits at `n_neighbors` 5 to 30 give bitwise the same graph as 0.4.0.

`UmapModel::transform` (Python `UMAP.transform`, JavaScript `transform`) is unchanged: its weighting differs from
umap-learn's in other ways too, which [docs/methods.md](methods.md#neighbour-counts-and-the-reference-libraries)
describes.
