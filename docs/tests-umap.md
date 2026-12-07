# UMAP test provenance

## Reference suite (`tests/umap_reference.rs`)

Cases ported from umap-learn 0.6.0 (BSD-3-Clause); see `THIRD_PARTY_NOTICES`. raso tracks umap-learn's legacy pipeline, the 0.6.0 default. Fixtures in `tests/fixtures/umap/` come from `tests/fixtures/generate/umap_reference.py`, run with 0.6.0 (`compatibility_layout=True`) and again with 0.5.12; the two are bitwise identical on all three datasets, which a test asserts.

Spectral solver: above 100 vertices raso uses a restarted block Krylov method (a block of `n_components + 2` vectors, the all-ones vector among seeded random ones), accepted on explicit residuals. It replaces a single-vector Lanczos iteration that missed eigenvectors on symmetric graphs. On exactly symmetric inputs raso therefore departs from umap-learn, whose own start is wrong there.

Embedding quality: trustworthiness and 10-nearest-neighbour preservation on blobs, S-curve and nested clusters against the default (spectral start) and, with `init(UmapInit::Random)`, a random start, with the margin rule used for t-SNE and PaCMAP: the mean of 10 raso seeds within one observed range (max minus min over 20 reference seeds) of the reference mean. All twelve comparisons passed while raso still started randomly, so these measures do not distinguish the two starts at these sizes.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Embedding quality; iris trustworthiness and transform; transform stability; uniform and blob cases | matches reference | |
| `min_dist` above `spread`; negative learning rate | matches reference | Both rejected |
| `n_neighbors` | intended difference | Self excluded; umap-learn's value is raso's plus one for the same number of other points (its 15 is raso's 14). This converts the count, not the graph. On the four fixture datasets (no ties or duplicates) the edges are the same; the weights differ because the bandwidth targets are log2(k) and log2(k + 1). The largest difference is 0.022 at raso's 14 and 0.28 at raso's 4, both on the 240-point swiss roll with umap-learn 0.6.0. With umap-learn's target the weights agree within 1e-5 (largest 6.124e-6). Known exceptions, pinned by tests: near-duplicate clusters lose edges that raso drops at or below 1e-10, and exact duplicates differ in rho and the sigma floor (0.382 with umap-learn's target). Unit tests in `src/projection/umap/graph.rs`, fixture `tests/fixtures/umap/fuzzy_graph.json` (generator `umap_graph.py`), which also assert that equal values give different edges. Layouts: on the roll at 250 and 500 epochs, the global-order scores over 200 seeds showed no significant difference between raso's 14 and umap-learn's 15 (0.5.12, and 0.6.0 with `compatibility_layout=True`); raso's 15 kept the order in fewer runs (26% against 48% at 250 epochs). No layout comparison at small counts |
| `n_neighbors >= n_samples` | intended difference | raso errors; umap-learn truncates to n - 1 with a warning. Pass n - 1 |
| Spectral start on a large circle, long mirrored chains, and nearly as many dimensions as points | intended difference from umap-learn (reference fault) | raso finds the wanted modes; umap-learn 0.6.0's own start misses them (`symmetric_starts.json`). Expected answers follow from symmetry and a dense eigendecomposition |
| `init_used()` after a connected graph falls back to random coordinates | raso addition | Reports `Random` |
| `init_used()` when a component too small for a spectral layout is placed at random | raso contract | Reports `Spectral`: umap-learn's designed placement, not a solver failure |
| Spectral start on nearly decomposed graphs (twenty weakly joined segments) | matches the definition | Symmetric rings: the lowest modes follow the segments by symmetry. Uneven ring: each start column lies in the span of a dense decomposition of the same graph. The solver before its restart-budget rule fell back to random on the uneven ring |
| Spectral initialisation | matches reference | Checked by the crate's own unit tests against `tests/umap_helpers/spectral_layout.json` (not part of this suite; regenerated and verified by `make fixtures` and `make fixtures-check`); the quality measures here do not distinguish the two starts |

Not ported: sparse, precomputed and callable metrics, supervised and semi-supervised modes, densMAP, parametric and aligned UMAP, `unique`, initial-embedding input, warnings, the new 0.6 pipeline, internal smooth-kNN and graph cases (the graph is checked against umap-learn's `fuzzy_simplicial_set` instead; see the `n_neighbors` row).
