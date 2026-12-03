# PPCA test provenance and numerical contract

Tests were written before implementation. They are original Rust tests and synthetic fixtures, not copies of external test code.

Primary sources:

- [Tipping and Bishop, Probabilistic principal component analysis (1999)](https://www.cs.columbia.edu/~blei/seminar/2020-representation/readings/TippingBishop1999.pdf), equations 4–9 and Appendix B: marginal likelihood, posterior latent mean, ML loadings/noise, EM updates and rotational ambiguity.
- [scikit-learn PCA tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_pca.py), `test_pca_score`, `test_pca_score3`, and noise-variance edge tests: independent motivation for likelihood/model-dimension checks and finite behavior at degeneracy. Scikit-learn's PCA variance normalization is not used as the PPCA EM oracle.

Our eight-row fixture places a positive and negative point on each of four coordinate axes. Axis amplitudes are `2*sqrt([9,4,1,0.5])`; its centered maximum-likelihood covariance, divided by **n**, is exactly `diag(9,4,1,0.5)`. With two latent dimensions, the analytic optimum has noise variance `0.75` and marginal covariance `diag(9,4,0.75,0.75)`. This fixture checks likelihood and covariance numerically without an external runtime or sampled-data uncertainty. Loading directions are intentionally not compared: latent rotations and signs are unidentifiable.

The API's `components()` stores loading vectors as rows, so marginal covariance is `components.T * components + noise_variance * I`. It does not promise orthonormal rows. `transform` is posterior latent mean; `inverse_transform` is the optimal reconstruction from it (Tipping & Bishop section 3.4), the projection onto the principal subspace; `observation_mean` is the generative conditional mean `z * components + mean`, which on posterior means shrinks toward the mean. A one-factor algebraic oracle checks these independently of iterative convergence.

`log_likelihood_history` contains total observed-data log likelihood, including initialization and subsequent accepted EM updates. Tests require ascent up to floating-point tolerance, exact seeded repeatability, and convergence to the analytic optimum on a well-separated fixture. Rank-deficient and constant inputs must use a documented positive noise floor so posterior transforms and likelihoods remain finite.

Coverage includes translation/sample permutation, rotation/reflection equivariance of marginal covariance, noncontiguous ndarray views, empty transforms, invalid/nonfinite inputs and parameters, pre-fit/dimension errors, and property-based finite/reconstruction/likelihood invariants. Reconstruction is bounded by the mean-only predictor; arbitrary loading orthogonality is deliberately not asserted. Covariance is only materialized by these tiny test oracles, not required in the implementation.

## PPCA reference suite (`tests/ppca_reference.rs`)

One case ported from MultivariateStats.jl 0.10.5 (MIT); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/ppca/` hold the Tipping & Bishop closed-form maximum-likelihood solution (NumPy), including the optimal reconstruction and generative mean of the first rows' posterior means, scikit-learn `PCA` noise variance and covariance, and MultivariateStats.jl `ppcaml`. Only rotation-invariant quantities are compared.

At `Ppca::new()` defaults (closed form) noise variance, `W W' + noise I`, log likelihood, mean and the two latent mappings are held to 1e-9. EM (`solver(PpcaSolver::Em)`) at `tol=1e-15` is held to 1e-9 as well (worst measured 2.4e-12). At EM's default `tol=1e-6` and 500 iterations, `tall` and `wider` stop at the iteration cap (covariance 4.0e-2 and 3.3e-3 relative from maximum likelihood, measured with a throwaway probe) and say so through `stop_reason()`; `one_factor` converges (1.9e-6).

| Behaviour | Status | Conversion or note |
|---|---|---|
| Closed form and tightly run EM vs maximum likelihood | matches reference |  |
| `inverse_transform` and `observation_mean` | matches reference | Optimal reconstruction and generative mean of Tipping & Bishop |
| Reconstruction vs PCA (ported) | matches reference |  |
| Divisor | intended difference | raso uses n; multiply scikit-learn and MultivariateStats by (n - 1)/n |
| EM at default settings | intended difference | May stop at the cap; `stop_reason()` reports it. The closed form is the default |
| Component variance equal to the noise variance, axis-aligned input | matches the definition | Zero loading; reconstruction uses the remaining span |
| The same after rotating the input | matches the definition | An excess within `max(n, d) * EPSILON` of the largest component variance counts as none; 2000 rotations of `diag(9,4,4,4)`, k=2, orthogonal to 8 EPSILON, within 1e-9. Before the fix 32 of them failed |
| EM on such a component | intended difference | Slow: stops at its iteration cap and says so |
