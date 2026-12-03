# Classical MDS test provenance and contract

The suite was written before implementation. It uses original analytic fixtures
and invariants; no upstream test code was copied.

Sources consulted:

- [R stats `cmdscale` implementation](https://raw.githubusercontent.com/wch/r-source/trunk/src/library/stats/R/cmdscale.R): classical scaling constructs `-J D² J / 2`, diagonalizes a symmetric matrix, and uses positive eigenvalues for coordinates. The R source also informed square-input checks and exposing the entire eigenvalue spectrum. R restricts k to n-1 and drops nonpositive dimensions; raso deliberately permits k=n, including the n=1 zero case, and zero-fills absent positive modes to preserve the requested output shape. Additive corrections (`add=TRUE`) are outside this API.
- [scikit-learn `test_mds.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/tests/test_mds.py): input-shape/symmetry failures, scale-sensitive checks, and recovered pairwise distances inspired the test categories. Its SMACOF optimization, stress convergence, nonmetric disparities, and initialized iteration fixtures are not valid numerical oracles for classical MDS. We intentionally do not test against those embeddings.

## Analytic numerical oracles

A centered rectangle with rows `(±2, ±1)` has Gram eigenvalues `(16,4,0,0)`.
The four-point unit-distance regular simplex has Gram `J/2`, hence eigenvalues
`(1/2,1/2,1/2,0)`. For the non-Euclidean triangle with distances `(1,1,3)`,
the centered Gram spectrum is `(9/2,0,-5/6)`. Tests compare distances or Gram
matrices, never arbitrary eigenvector signs or bases within repeated eigenspaces.
The rectangle's one-axis truncation has Gram `x xᵀ` for its first coordinate.

## Edge and property contract

Distances must be square, finite, nonnegative, symmetric, and zero-diagonal.
Roundoff up to `1e-12 * max(1, largest distance)` is accepted: accepted symmetric
pairs are averaged, near-zero diagonal entries cleared, and tiny negative values
clamped to zero. Overflow in squaring or distance computation is an error.
Raw inputs must have at least one point and one feature. Components must lie in
`1..=n_samples`. Constant/repeated points and rank deficiency are supported.

Proptest uses bounded integer-coordinate clouds, preserving duplicate-point and
rank-deficient cases. Full-dimensional reconstructions test pairwise geometry;
translation, orthogonal/reflection maps and row permutations must preserve it.
Positive scaling multiplies distances by s and Gram eigenvalues by s². Tests
avoid demanding a unique truncated subspace when an eigenvalue is repeated.

Distance scales from `1e-10` through `1e10` are also checked against the rectangle:
convergence/eigenvalue cutoffs must be relative to the Gram scale, not an absolute
threshold that silently discards tiny geometries.

## Classical MDS reference suite (`tests/mds_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause) and MultivariateStats.jl 0.10.5 (MIT); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/mds/` come from scikit-learn `ClassicalMDS` (`.json`), R `cmdscale` (`.r.json`, only run) and MultivariateStats.jl (`.jl.json`): Euclidean, rank-deficient, city-block (negative eigenvalues) and 1e5-scale distances. Eigenvalues are compared at 1e-9 relative to the largest, embedding columns up to sign at 1e-9 of its square root; R supplies the full spectrum. Directions without a positive eigenvalue must be zero. No disagreement between references.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Spectrum and embeddings | matches reference |  |
| `n_components > n_samples` | intended difference | Rejected; request n and append zeros to match MultivariateStats |
| Materially non-zero diagonal | intended difference | Rejected (round-off tolerated); no conversion for similarity-like input |

Not ported: out-of-sample projection, metric and isotonic MDS.
