# DBSCAN and agglomerative test provenance

The red-phase tests were written before the implementations. Fixtures are independently constructed and numerical outputs were checked with scikit-learn 1.9.1, rather than copying its test code.

Primary references inspected:

- https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/cluster/tests/test_dbscan.py — neighborhood/self inclusion, no-core output, duplicate samples, and input preservation.
- https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/cluster/tests/test_hierarchical.py — full tree node structure, monotone heights, Ward metric restrictions, and linkage distances.
- https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html
- https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html

The four-point 1D hierarchy `[0, 1, 4, 10]` has Single heights `[1,3,6]`, Complete `[1,4,10]`, Average `[1,3.5,25/3]`, Ward `[1,sqrt(49/3),sqrt(625/6)]`. Ward heights use `sqrt(2 * increase in within-cluster SSE)`. Child ordering within a merge and numeric cluster labels are intentionally ignored. A separate two-dimensional fixture tests all three distance metrics and linkage averages.

The DBSCAN shared-border fixture uses `[-1.9,-1.8,-1.7,-1,0,1,1.7,1.8,1.9]`, eps=1, min_samples=4. Index 4 is noncore and touches both clusters; input-order traversal assigns it to the first cluster. `[0,1,2,10]`, eps=1, min_samples=3 checks that an initially noise-labelled point is recovered as border, the radius is closed, and self counts toward density.

Project-specific contracts tested beyond sklearn: singleton hierarchy support; zero-vector cosine distance zero for two zero vectors and one for only one zero vector; deterministic ties; full merge history regardless of requested cut. sklearn itself rejects zero vectors for cosine hierarchy, so that convention is not claimed as differential parity.

Property tests verify DBSCAN reflection/translation/scale invariance and hierarchy exact cut cardinality, valid child references, single use of active nodes, finite nonnegative monotone heights. Extreme representable scales exercise stable Ward calculations without squaring raw coordinates. Validation tests cover empty/no-feature/nonfinite inputs and invalid hyperparameters.

## Implementation and verification

DBSCAN precomputes exact neighborhoods, then expands core points in input order. Agglomerative clustering follows SciPy 1.18.1's algorithms step for step so that ties resolve identically: Prim's minimum spanning tree for single linkage (O(n) working memory) and the nearest-neighbour chain over a condensed distance matrix with Lance–Williams updates for complete, average and Ward (n(n-1)/2 distances); both take O(n²) time. Merges are stably sorted by height and renumbered with a union-find, as SciPy's `label` does. Updates use SciPy's arithmetic where it stays in range; otherwise average linkage uses bounded interpolation and Ward scales distances before squaring. Failed fits retain the previous successful model, consistent with the other estimators.

All 11 density/hierarchy tests pass with default features and `--no-default-features`; `cargo clippy -p raso-cluster --all-targets -- -D warnings` passed. Rotation and tie-free row permutation fixtures exercise partition invariance without assuming stable numeric label IDs.

## Agglomerative reference suite (`tests/agglomerative_reference.rs`)

Unlike the tests above, these include cases ported from SciPy 1.18.1 and scikit-learn 1.9.1 (BSD-3-Clause) and translated from fastcluster 1.3.0 (BSD-2-Clause); see `THIRD_PARTY_NOTICES`.

Fixtures in `tests/fixtures/agglomerative/` cover blobs, uniform 2-D, high-dimensional, tied-grid and duplicate-point inputs over single, complete, average and Ward linkage with Euclidean, Manhattan and cosine distances (Ward: Euclidean; no cosine on the tied inputs, where ties would differ only by rounding). `<name>.json` holds scikit-learn 1.9.1, SciPy 1.18.1 and fastcluster 1.3.0; `<name>.r.json` holds R 4.6.2 `hclust` (`ward.D2`) and R fastcluster 1.3.0 (R code is only run). scikit-learn calls SciPy for some linkages, so these are not five independent implementations. Merge heights are compared at 1e-9 relative (absolute floor 1e-12 near zero), merge sequence exactly on tie-free inputs, and the tree and 2-, 3- and 5-cluster cuts everywhere.

Known divergences, kept as ignored tests:

- Tied grid: raso breaks ties by ascending node IDs and disagrees with all the references, which agree among themselves on trees and cuts. Single linkage (Euclidean and Manhattan) has matching heights but a different tree among equal-height merges. Manhattan complete and average linkage reach different heights. raso's merges still pass the fastcluster greedy-minimum replay on tied data.
- Zero vectors under cosine distance: raso defines a distance; scikit-learn raises.

R `hclust` lists some equal-height merges on the tied grid in a different order from the others, with the same tree.

Not ported: connectivity constraints, distance thresholds, precomputed distances, weighted/centroid/median linkage, leaf ordering and dendrogram utilities.

## DBSCAN reference suite (`tests/dbscan_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause) and Clustering.jl 0.15.8 (MIT); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/dbscan/` come from scikit-learn (`.json`), R dbscan 1.3.0 (`.r.json`, GPL, only run) and Clustering.jl (`.jl.json`). All comparisons are exact: labels and core indices against scikit-learn and R, core indices and core partition against Clustering.jl.

Reference disagreement: Clustering.jl marks the neighbours of every explored point, core or not, as cluster members, so it assigns some points that scikit-learn, R and raso call noise, and resolves a shared border differently. Ignored divergences: that behaviour, and an empty input (raso errors, Clustering.jl returns no clusters).

Not ported: sparse, precomputed and callable metrics, sample weights, tree algorithms, pickling.

## HDBSCAN reference suite (`tests/hdbscan_reference.rs`)

Cases ported from hdbscan 0.8.44 and scikit-learn 1.9.1 (both BSD-3-Clause); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/hdbscan/` come from hdbscan (`algorithm="generic"`, exact spanning tree), scikit-learn with the same and with one larger `min_samples`, and R dbscan 1.3.0 (GPL, only run). They cover EOM and leaf selection, `cluster_selection_epsilon`, `allow_single_cluster`, Manhattan distance and duplicate points. Noise sets and partitions are exact; probabilities and persistence use 1e-9 absolute.

Reference conventions and disagreements:

- `min_samples`: hdbscan excludes the point itself and raso follows it. scikit-learn includes it; scikit-learn at `min_samples + 1` agrees with hdbscan on every labelled and probability comparison it completed.
- scikit-learn 1.9.1 raises `TypeError` from `epsilon_search` on three nested-cluster runs; they are recorded in the fixture and skipped.
- R's single `minPts` includes the point and is also the minimum cluster size, so R only runs where `min_samples = min_cluster_size - 1`, EOM, without `allow_single_cluster`. Its membership probabilities are defined differently and are not compared; its partitions differ from hdbscan on some runs.

Ignored divergences:

- `allow_single_cluster` with the root selected labels every point. hdbscan leaves points below the root's threshold as noise. This holds on identical spanning trees: it is a labelling bug, not tie order.
- Tied mutual-reachability distances are ordered differently, changing some partitions. On these runs hdbscan's own condensing and extraction, applied to raso's spanning tree, reproduces raso's labels.
- With `cluster_selection_epsilon`, persistence of a promoted ancestor differs (labels and probabilities agree).
- `min_samples` above n is clamped (hdbscan also clamps; scikit-learn raises); non-finite rows are rejected where hdbscan marks them noise.

The identical-tree claims were checked once with a throwaway instrumented copy of the crate, replaying hdbscan's `label`, `condense_tree` and `get_clusters` over 1500 random inputs: all label differences were root-selected `allow_single_cluster` cases, probabilities never differed otherwise, and persistence differed only for EOM with epsilon.
