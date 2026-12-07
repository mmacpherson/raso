# KMeans test provenance

The test-first suite uses the unweighted four-point toy problem from scikit-learn's
[`test_kmeans_relocated_clusters`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/cluster/tests/test_k_means.py),
with hand-derived centers `(0.25,0)` and `(0.75,1)` and inertia `0.25`.
Unlike sklearn's low-level relocation test, this public API has k-means++ seeding,
so the test compares the converged partition without imposing center numbering or
an implementation-specific iteration count. Inputs with fewer distinct values than
requested centers cover zero sampling mass and empty-center handling.

[Arthur and Vassilvitskii, SODA 2007](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
defines D-squared initialization and the squared-distance objective. Since 0.4.1 seeding is the greedy form
their conclusion mentions and scikit-learn uses (`_kmeans_plusplus`, `n_local_trials = 2 + int(log(k))`):
unit tests check the squared-distance draw's frequencies, the exact probabilities of the greedy choice on 0, 1
and 3, and the candidate count. `one_greedy_start_recovers_the_playground_blobs` (`tests/kmeans.rs`) fits one
start on the playground's five 10-D blobs for seeds 0 to 399: greedy seeding misses the five groups 6 times
(bound 12); plain k-means++, raso 0.4.0's, missed 76 (scikit-learn: 2). The gap to scikit-learn's 2 is the random
stream (ChaCha8 against NumPy's MT19937), not the rule: over seeds 0 to 1999 (Python wheel, scikit-learn 1.9.1) raso
misses 15 and scikit-learn 9, by blocks of 400 seeds 6, 2, 2, 3, 2 against 2, 1, 1, 2, 3 (Fisher's exact test,
p = 0.31). Two boundary conventions differ from `_kmeans_plusplus`, both documented in `src/cluster/kmeans.rs`: the
draw takes the first cumulative weight strictly above the target (NumPy's `searchsorted` takes at or above), and when
every sample coincides with a centre the next is sample `c % n` with no draw. Our independent
analytic fixture verifies that objective, while transform returns Euclidean distances.
No cross-library RNG equality is assumed. Repeated fits with the same seed must agree;
increasing n_init must retain the first run and cannot worsen its objective.

Additional independent contracts cover finite and tiny/huge scales, deterministic
prediction ties, iteration-budget final reassignment, invalid input, transactional
failed refits, out-of-sample distances, and proptest single-center mean/scatter,
translation/reflection/scaling, and output/objective consistency. Tests are written
before implementation and are intentionally uncompilable until the public API exists.

## KMeans reference suite (`tests/kmeans_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause) and Clustering.jl 0.15.8 (MIT); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/kmeans/` come from scikit-learn (100 restarts), R `kmeans` (Hartigan–Wong, 200 starts, only run) and Clustering.jl (best of 200). Partitions are exact; centres and inertia use 1e-9, across three raso seeds with 50 restarts. No divergence or disagreement.

`trace_*.json` run Lloyd's algorithm from given centres for 1, 2, 3 iterations and to convergence against scikit-learn, Clustering.jl and R (`algorithm="Lloyd"`), at 1e-9. R reports the assignment its centres were computed from, so its labels and inertia are compared only at convergence. Ported from scikit-learn: the hand-computed, relocation, single-iteration and duplicate cases that start from centres, sample weights written as repeated rows. Not ported: Elkan, fractional sample weights, mini-batch, sparse input.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Partition, centres, inertia; ported cases | matches reference |  |
| Lloyd traces from fixed centres, empty-cluster relocation | matches reference |  |
