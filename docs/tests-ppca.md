# PPCA test provenance and numerical contract

Tests were written before implementation. They are original Rust tests and synthetic fixtures, not copies of external test code.

Primary sources:

- [Tipping and Bishop, Probabilistic principal component analysis (1999)](https://www.cs.columbia.edu/~blei/seminar/2020-representation/readings/TippingBishop1999.pdf), equations 4–9 and Appendix B: marginal likelihood, posterior latent mean, ML loadings/noise, EM updates and rotational ambiguity.
- [scikit-learn PCA tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_pca.py), `test_pca_score`, `test_pca_score3`, and noise-variance edge tests: independent motivation for likelihood/model-dimension checks and finite behavior at degeneracy. Scikit-learn's PCA variance normalization is not used as the PPCA EM oracle.

Our eight-row fixture places a positive and negative point on each of four coordinate axes. Axis amplitudes are `2*sqrt([9,4,1,0.5])`; its centered maximum-likelihood covariance, divided by **n**, is exactly `diag(9,4,1,0.5)`. With two latent dimensions, the analytic optimum has noise variance `0.75` and marginal covariance `diag(9,4,0.75,0.75)`. This fixture checks likelihood and covariance numerically without an external runtime or sampled-data uncertainty. Loading directions are intentionally not compared: latent rotations and signs are unidentifiable.

The API's `components()` stores loading vectors as rows, so marginal covariance is `components.T * components + noise_variance * I`. It does not promise orthonormal rows. `transform` is posterior latent mean; `inverse_transform` is the generative conditional mean `z * components + mean`, which shrinks toward the mean rather than promising exact PCA reconstruction. A one-factor algebraic oracle checks both operations independently of iterative convergence.

`log_likelihood_history` contains total observed-data log likelihood, including initialization and subsequent accepted EM updates. Tests require ascent up to floating-point tolerance, exact seeded repeatability, and convergence to the analytic optimum on a well-separated fixture. Rank-deficient and constant inputs must use a documented positive noise floor so posterior transforms and likelihoods remain finite.

Coverage includes translation/sample permutation, rotation/reflection equivariance of marginal covariance, noncontiguous ndarray views, empty transforms, invalid/nonfinite inputs and parameters, pre-fit/dimension errors, and property-based finite/reconstruction/likelihood invariants. Reconstruction is bounded by the mean-only predictor; arbitrary loading orthogonality is deliberately not asserted. Covariance is only materialized by these tiny test oracles, not required in the implementation.

## PPCA reference suite (`tests/ppca_reference.rs`)

One case ported from MultivariateStats.jl 0.10.5 (MIT); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/ppca/` hold the Tipping & Bishop closed-form maximum-likelihood solution (NumPy), scikit-learn `PCA` noise variance and covariance, and MultivariateStats.jl `ppcaml`. Only rotation-invariant quantities are compared: noise variance and `W W' + noise I`. raso runs with `tol=1e-15`; EM then bounds parameters to about 1e-6, the tolerance used. The log likelihood is held to 1e-9.

raso matches the maximum-likelihood solution (divisor n). scikit-learn and MultivariateStats use n - 1 and match after multiplying by (n - 1)/n.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Mean, noise variance, log likelihood vs closed-form maximum likelihood | matches reference |  |
| Divisor | intended difference | raso uses n; multiply scikit-learn and MultivariateStats by (n - 1)/n |
| Covariance on the `tall` input; accuracy at default `tol` | open (being fixed) | EM stalls 1.1e-6 to 1.9e-6 away; defaults were 0.4% to 4.4% away when measured before the fix |
| `inverse_transform` keeps posterior shrinkage | open (being fixed) | To become the optimal reconstruction, as MultivariateStats computes; the generative mapping moves to its own method |
