# UMAP test provenance

## Reference suite (`tests/umap_reference.rs`)

Cases ported from umap-learn 0.6.0 (BSD-3-Clause); see `THIRD_PARTY_NOTICES`. raso tracks umap-learn's legacy pipeline, the 0.6.0 default. Fixtures in `tests/fixtures/umap/` come from `tests/fixtures/generate/umap_reference.py`, run with 0.6.0 (`compatibility_layout=True`) and again with 0.5.12; the two are bitwise identical on all three datasets, which a test asserts.

Embedding quality: trustworthiness and 10-nearest-neighbour preservation on blobs, S-curve and nested clusters against the default (spectral start) and, with `init(UmapInit::Random)`, a random start, with the margin rule used for t-SNE and PaCMAP: the mean of 10 raso seeds within one observed range (max minus min over 20 reference seeds) of the reference mean. All twelve comparisons passed while raso still started randomly, so these measures do not distinguish the two starts at these sizes.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Embedding quality; iris trustworthiness and transform; transform stability; uniform and blob cases | matches reference | |
| `min_dist` above `spread`; negative learning rate | matches reference | Both rejected |
| `n_neighbors >= n_samples` | intended difference | raso errors; umap-learn truncates to n - 1 with a warning. Pass n - 1 |
| Spectral start on a large circle, long mirrored chains, and nearly as many dimensions as points | open (defect) | Misses eigenvectors (from 101 points; chains from 120) or starts from noise (102 points, 51 dimensions). Expected answers follow from symmetry; umap-learn 0.6.0 misses them too (`symmetric_starts.json`), so it is not the oracle here |
| Spectral initialisation | matches reference | Checked by the crate's own unit tests against `tests/umap_helpers/spectral_layout.json` (not part of this suite; regenerated and verified by `make fixtures` and `make fixtures-check`); the quality measures here do not distinguish the two starts |

Not ported: sparse, precomputed and callable metrics, supervised and semi-supervised modes, densMAP, parametric and aligned UMAP, `unique`, initial-embedding input, warnings, the new 0.6 pipeline, internal smooth-kNN and graph cases.
