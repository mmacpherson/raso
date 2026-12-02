# raso

Pure-Rust dimensionality reduction and clustering for Python, shipped as a
single `cp311-abi3` wheel (Python 3.11+):

- **PCA** — exact centered principal component analysis
- **PPCA** — probabilistic PCA via Tipping–Bishop EM
- **MDS** — classical multidimensional scaling
- **t-SNE** — exact t-distributed stochastic neighbor embedding
- **UMAP** — uniform manifold approximation and projection
- **HDBSCAN** — hierarchical density-based spatial clustering

All algorithms follow a scikit-learn-compatible API (`fit`, `fit_transform`,
`transform`, `fit_predict`) and run in parallel with Rayon without Numba,
LLVM, or native BLAS/LAPACK dependencies.

```python
import numpy as np
from raso import HDBSCAN, UMAP

X = np.random.default_rng(42).normal(size=(200, 32))
coords = UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=42).fit_transform(X)
labels = HDBSCAN(min_cluster_size=5).fit_predict(coords)
```

See the [repository](https://github.com/mmacpherson/raso) for documentation,
benchmarks, and the interactive WebAssembly demo.
