# PaCMAP test provenance and numerical contracts

Primary sources:
- Wang, Huang, Rudin and Shaposhnik (2021), [PaCMAP paper](https://www.jmlr.org/papers/v22/20-1061.html), definitions of neighbor, mid-near and further pairs and the three-phase loss.
- Authors' [reference implementation](https://github.com/YingfanWang/PaCMAP/blob/master/source/pacmap/pacmap.py), functions `sample_neighbors_pair`, `sample_MN_pair`, `sample_FP_pair`, `scale_dist`, `find_weight`, `pacmap_grad`, `update_embedding_adam`.

The tests were written against these contracts before implementing the crate. Numerical constants are independently derived: at squared embedding separation 4 the shifted distance is 5, so the unweighted losses are 5/15, 5/10005 and 1/6. Gradient multipliers are 20/225, 20000/10005² and -2/36. Central finite differences verify each class with nonunit weights. The schedule checks first-phase interpolation 1000→3, second-phase weights (3,3,1), and final weights (1,0,1).

Pair invariants require exact self exclusion, uniqueness within each point/class, further-pair exclusion of neighbors, counts with rounding and availability clamping, reproducible seed behavior, and invariance to translation/reflection/uniform input scaling. Generated small clouds and explicit tiny/duplicate fixtures guard against rejection-sampling hangs. Finite extremes must not silently turn nonconstant data into ties. Validation includes nonfinite data, optimizer parameters and output divergence. A three-blob quality fixture complements algebraic tests.

Implementation contract: exact Euclidean nearest neighbors with local density scaling, second-closest of six randomly sampled candidates for mid-near pairs (use the available count below six), and uniform nonneighbor further sampling without replacement. Neighbor count clamps to n-1, pair ratios round to nearest integer and clamp to available choices. Unlike a rejection loop, bounded candidate sampling supports tiny inputs. Random initialization is a supported PaCMAP initialization; the seed uses ChaCha8 and is not expected to reproduce NumPy's exact coordinate path. Pair diagnostics and scalar loss helpers permit direct downstream numerical audits. Public iteration counts specify the three phases, default [100,100,250].

This suite does not claim bitwise equivalence to the Python implementation: Python uses float32, approximate neighbors and a different RNG. It establishes the same objective, schedule and pair-selection rules with exact-neighbor and finite-small-input conventions stated explicitly.

Post-scaffold numerical audit added a scalar Adam recurrence fixture (positions 1.3000014757264633, 0.9422839615438492, 0.6100780986545803 from initial position 2, gradients 1.5/-0.3/0.2, learning rate .7, betas .9/.999 and epsilon 1e-7). It preceded extracting the tested optimizer state, which persists across phase boundaries. A failing huge-constant-column regression preceded origin-relative input scaling, preventing a constant 1e308 feature from erasing meaningful 1e-100 distances elsewhere. A locally scaled neighbor fixture independently evaluates fourth–sixth distance sigmas and distinguishes scaled selection from ordinary nearest neighbors.

Independent cross-review added failing fixtures before fixes for local-distance squaring underflow and large weighted attraction-loss overflow. Ranking now uses the equivalent square-root scaled distance, and attraction loss forms its bounded ratio before multiplying by weight. Further failing regressions caught choosing a distant first sample as a shared origin: distances are now computed pairwise with hypot before global normalization. Unrepresentable normalized distance dynamic ranges return a numerical error rather than false duplicate ties. The huge constant-column regression remains satisfied.

## PaCMAP reference suite (`tests/pacmap_reference.rs`)

Cases ported from pacmap 0.9.1 (Apache-2.0), rewritten in Rust; see `THIRD_PARTY_NOTICES`. Fixtures come from the reference package through `tests/fixtures/generate/pacmap_reference.py`:

- the phase-weight schedule at every iteration for five `num_iters` settings (1e-12 relative);
- loss and gradient multiplier per pair kind, weight and distance (1e-6 relative: the reference computes in float32);
- neighbour pairs, in order, from the reference's own scaling and selection functions on exact neighbours and from a default faiss fit; both agree with raso;
- embedding quality: trustworthiness and 10-nearest-neighbour preservation on three datasets: raso's default against the package default (PCA start), and `init(PacmapInit::Random)` against its random start.

Quality margin rule, fixed before raso values were computed: the mean of 10 raso seeds must lie within one observed range (max minus min over 20 reference seeds) of the reference mean.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Weight schedule, pair loss and gradient, neighbour pairs, quality | matches reference |  |
| Pair counts, including with few samples | matches reference | raso rebalances them as pacmap 0.9.1 does |
| Default seed | intended difference | raso is deterministic; vary `random_state` for the reference's behaviour |
| Fewer than four samples; PCA start impossible | intended difference | Where the reference raises, raso keeps clamped pair counts or falls back to a random start (not asserted by a reference test) |

PaCMAP has a single reference, the authors' package; no second independent implementation cross-checks it.

Not covered: non-Euclidean distances, transform, persistence.

## High-dimensional inputs (`tests/pacmap_highdim_reference.rs`)

Fixtures in `tests/fixtures/pacmap_highdim/` come from pacmap 0.9.1 on 150 rows with 99, 100, 101 and 300 features, rebuilt in both languages from an integer recipe. What the reference does, with source lines at tag v0.9.1, is recorded at the top of `tests/fixtures/generate/pacmap_highdim.py`: above 100 features (strictly) and with `apply_pca` (the default) it centres the columns and replaces the data by scikit-learn's randomized `TruncatedSVD(100)` scores, starting the layout from 0.01 times the first two; otherwise it min-max scales, centres, and starts from PCA. Each fixture stores neighbour lists from the reference's rules on an exact decomposition (the target), from the unseeded default fit and without the reduction, the exact PCA start, and quality over 20 seeds for default/no-PCA crossed with PCA/random start.

raso reduces with an exact decomposition. Held for each size: the default neighbour sets equal the exact reduction's and agree with it at least as well as the worst reference seed does; the default start equals the exact one to 1e-9, given the float32-rounded input the reference works on; with `apply_pca(false)` the neighbour lists equal the unreduced reference's; quality is within the margin for all four combinations of reduction and start.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Neighbour sets, with and without reduction; quality | matches reference |  |
| Reduction to 100 dimensions above 100 features | matches reference | Exact where the reference's SVD is randomized |
| PCA start | matches reference | Exact decomposition; the reference's is in float32 |
| `apply_pca(false)` with `PacmapInit::Random` | raso option | Reproduces raso 0.3.0 output (not asserted by a reference test) |
