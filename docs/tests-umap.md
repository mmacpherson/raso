# UMAP test provenance

## Reference suite (`tests/umap_reference.rs`)

Cases ported from umap-learn 0.6.0 (BSD-3-Clause); see `THIRD_PARTY_NOTICES`. raso tracks umap-learn's legacy pipeline, the 0.6.0 default. Fixtures in `tests/fixtures/umap/` come from `tests/fixtures/generate/umap_reference.py`, run with 0.6.0 (`compatibility_layout=True`) and again with 0.5.12; the two are bitwise identical on all three datasets, which a test asserts.

Embedding quality: trustworthiness and 10-nearest-neighbour preservation on blobs, S-curve and nested clusters against the default (spectral start) and a random start, with the margin rule used for t-SNE and PaCMAP: the mean of 10 raso seeds within one observed range (max minus min over 20 reference seeds) of the reference mean. All twelve comparisons passed while raso still started randomly, so these measures do not distinguish the two starts at these sizes.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Embedding quality; iris trustworthiness and transform; transform stability; uniform and blob cases | matches reference | |
| `min_dist` above `spread`; negative learning rate | open (being fixed) | raso is to reject both, as umap-learn does |
| `n_neighbors >= n_samples` | intended difference | raso errors; umap-learn truncates to n - 1 with a warning. Pass n - 1 |
| Spectral initialisation | open (being fixed) | No test here distinguishes it; needs an in-crate test |

Not ported: sparse, precomputed and callable metrics, supervised and semi-supervised modes, densMAP, parametric and aligned UMAP, `unique`, initial-embedding input, warnings, the new 0.6 pipeline, internal smooth-kNN and graph cases.
