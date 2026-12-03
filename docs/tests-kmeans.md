# KMeans test provenance

The test-first suite uses the unweighted four-point toy problem from scikit-learn's
[`test_kmeans_relocated_clusters`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/cluster/tests/test_k_means.py),
with hand-derived centers `(0.25,0)` and `(0.75,1)` and inertia `0.25`.
Unlike sklearn's low-level relocation test, this public API has k-means++ seeding,
so the test compares the converged partition without imposing center numbering or
an implementation-specific iteration count. Inputs with fewer distinct values than
requested centers cover zero sampling mass and empty-center handling.

[Arthur and Vassilvitskii, SODA 2007](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
defines D-squared initialization and the squared-distance objective. Our independent
analytic fixture verifies that objective, while transform returns Euclidean distances.
No cross-library RNG equality is assumed. Repeated fits with the same seed must agree;
increasing n_init must retain the first run and cannot worsen its objective.

Additional independent contracts cover finite and tiny/huge scales, deterministic
prediction ties, iteration-budget final reassignment, invalid input, transactional
failed refits, out-of-sample distances, and proptest single-center mean/scatter,
translation/reflection/scaling, and output/objective consistency. Tests are written
before implementation and are intentionally uncompilable until the public API exists.
