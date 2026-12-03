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

DBSCAN precomputes exact neighborhoods, then expands core points in input order. Agglomerative clustering maintains a deterministic minimum-pair heap with obsolete-node pruning, a triangular distance cache, and Lance–Williams updates; this takes O(n²) storage and O(n² log n) heap work. Average linkage uses bounded interpolation; Ward scales distances before squaring. Failed fits retain the previous successful model, consistent with the other estimators.

All 11 density/hierarchy tests pass with default features and `--no-default-features`; `cargo clippy -p raso-cluster --all-targets -- -D warnings` passed. Rotation and tie-free row permutation fixtures exercise partition invariance without assuming stable numeric label IDs.
