# Spectral Embedding and Isomap test provenance

The initial tests were written before implementation. Numerical comparisons use pairwise distances, weighted eigensystem identities and spectra, avoiding arbitrary eigenvector signs and repeated-eigenspace bases.

Primary sources consulted:

- scikit-learn [`test_isomap.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/tests/test_isomap.py): complete-neighborhood grid distance preservation (`test_isomap_simple_grid`), graph routing and connectivity cases. Our independent 3x3 grid exercises the same mathematical contract without copying its implementation.
- scikit-learn [`test_spectral_embedding.py`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/tests/test_spectral_embedding.py): connectivity, sign-insensitive eigenspace comparisons and affinity routing.
- Belkin & Niyogi, [Laplacian Eigenmaps and Spectral Techniques for Embedding and Clustering](https://proceedings.neurips.cc/paper/2001/hash/f106b7f99d2cb30c3db1c3cc0fde9ccb-Abstract.html): generalized eigenproblem `(D-W)y=lambda D y`, equivalent to normalized symmetric Laplacian followed by degree unscaling.
- Tenenbaum, de Silva & Langford, [A Global Geometric Framework for Nonlinear Dimensionality Reduction](https://www.science.org/doi/10.1126/science.290.5500.2319): neighborhood graph, shortest path geodesics, then classical MDS.

Independent analytical fixtures: a three-vertex path has normalized Laplacian eigenvalues 0,1,2; the nontrivial embedding obeys weighted orthonormality and weighted zero mean. A bent path of successive lengths 1,2,3 must produce geodesics 1,3,6 from its first point. Zero-length edges connecting duplicate samples remain real graph edges.

Explicit API choices: k excludes self; directed adjacency is symmetrized by averaging for spectral embedding and unioned for shortest paths. Ties break by input index. Disconnected graphs return `DisconnectedGraph`, rather than silently linking components; this is intentionally stricter than sklearn's warning/repair behavior. Spectral embedding drops the unique trivial eigenvector and returns `D^-1/2 u`, matching Laplacian Eigenmaps and sklearn. Requested components must be below sample count. Property tests cover Euclidean isometries, input permutations (complete graph), scale/translation/reflection preservation of kNN topology, and spectral bounds. Deterministic tie-breaking means arbitrary tied sparse kNN graphs are not claimed permutation invariant.
