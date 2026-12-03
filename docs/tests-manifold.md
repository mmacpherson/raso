# Spectral Embedding and Isomap test provenance

The initial tests were written before implementation. Numerical comparisons use pairwise distances, weighted eigensystem identities and spectra, avoiding arbitrary eigenvector signs and repeated-eigenspace bases.

Primary sources consulted:

- scikit-learn [`test_isomap.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/tests/test_isomap.py): complete-neighborhood grid distance preservation (`test_isomap_simple_grid`), graph routing and connectivity cases. Our independent 3x3 grid exercises the same mathematical contract without copying its implementation.
- scikit-learn [`test_spectral_embedding.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/tests/test_spectral_embedding.py): connectivity, sign-insensitive eigenspace comparisons and affinity routing.
- Belkin & Niyogi, [Laplacian Eigenmaps and Spectral Techniques for Embedding and Clustering](https://papers.nips.cc/paper_files/paper/2001/hash/f106b7f99d2cb30c3db1c3cc0fde9ccb-Abstract.html): generalized eigenproblem `(D-W)y=lambda D y`, equivalent to normalized symmetric Laplacian followed by degree unscaling.
- Tenenbaum, de Silva & Langford, [A Global Geometric Framework for Nonlinear Dimensionality Reduction](https://www.science.org/doi/10.1126/science.290.5500.2319): neighborhood graph, shortest path geodesics, then classical MDS.

Independent analytical fixtures: a three-vertex path has normalized Laplacian eigenvalues 0,1,2; the nontrivial embedding obeys weighted orthonormality and weighted zero mean. A bent path of successive lengths 1,2,3 must produce geodesics 1,3,6 from its first point. Zero-length edges connecting duplicate samples remain real graph edges.

Explicit API choices: k excludes self; directed adjacency is symmetrized by averaging for spectral embedding and unioned for shortest paths. Ties break by input index. Disconnected graphs return `DisconnectedGraph`, rather than silently linking components; this is intentionally stricter than sklearn's warning/repair behavior. Spectral embedding drops the unique trivial eigenvector and returns `D^-1/2 u`, matching Laplacian Eigenmaps and sklearn. Requested components must be below sample count. Property tests cover Euclidean isometries, input permutations (complete graph), scale/translation/reflection preservation of kNN topology, and spectral bounds. Deterministic tie-breaking means arbitrary tied sparse kNN graphs are not claimed permutation invariant.

Out-of-sample Isomap tests use the scikit-learn transform contract and an analytic line fixture: extend each query through its nearest training neighbors, center cross-distances with training means, and project into the fitted MDS axes. This tests training-point consistency and held-out positions without requiring Python during Rust tests.

After the initial red checkpoint, an additional nontrivial differential fixture was generated using scikit-learn 1.9.1 on `[[0,0],[1,.1],[2,.5],[2.1,1.5],[1.8,2.8],[.3,3]]`: selected spectral/Isomap Gram entries and held-out Isomap cross-Gram entries avoid sign ambiguities. scikit-learn's spectral `n_neighbors=3` includes self; this crate's `n_neighbors=2` excludes self and yields the same off-diagonal affinity. Isomap uses k=2 in both implementations. Extreme-scale regressions preserve spectral graph topology at 1e±155; Isomap explicitly errors when physical MDS eigenvalues overflow rather than reporting nonfinite diagnostics.

Cross-review then exposed two fitted-state issues. New regressions failed before fixes: changing builder dimensions/neighbors after fit could mis-size or invalidate transform; physical subnormal eigenvalues at input scale 1e-162 rounded enough to distort transform(training). Isomap now stores fitted neighbor count and retains normalized MDS eigenvalues/embedding for projection, scaling only output and public diagnostics. Builder changes apply to the next fit, and tiny public eigenvalue diagnostics may underflow without corrupting coordinates.

## Isomap reference suite (`tests/isomap_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause). Fixtures in `tests/fixtures/isomap/` come from scikit-learn (`dense`, Floyd–Warshall) and ManifoldLearning.jl 0.9.0: swiss roll, S-curve, Gaussian and complete-graph inputs. Geodesic matrices and eigenvalues are compared at 1e-9 relative, training and held-out scores up to sign at 1e-9 (ManifoldLearning: eigenvalues and training scores only). No divergence or disagreement on connected graphs.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Geodesics, eigenvalues, embeddings, held-out transform | matches reference | `n_neighbors` means the same as scikit-learn's `Isomap` (self excluded in both): no offset |
| Disconnected neighbour graph | intended difference | raso errors; scikit-learn warns and joins components. Use more neighbours |

Not ported: radius neighbours, precomputed and sparse input, other metrics, `reconstruction_error`.

## Spectral embedding reference suite (`tests/spectral_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause). Fixtures in `tests/fixtures/spectral/` embed one shared affinity matrix with scikit-learn `spectral_embedding`, SciPy `eigh` (eigenvalues) and ManifoldLearning.jl's symmetric normalised Laplacian, its eigenvectors divided by the square root of the degrees. Eigenvalues use 1e-9 absolute (they lie in [0, 2]), embeddings up to sign 1e-9.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Eigenvalues and embeddings on a shared affinity | matches reference |  |
| `n_neighbors` in `SpectralEmbedding` | intended difference | Self excluded; scikit-learn's value is raso's plus one |
| Disconnected affinity graph | intended difference | raso errors |
| Affinity asymmetric only at round-off | open (being fixed) | The golden weighted fixture is symmetrised |
