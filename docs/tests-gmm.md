# Gaussian mixture test provenance

The red-phase tests were authored before the implementation. They draw testing
categories from the scikit-learn primary-source GaussianMixture suite:
https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/mixture/tests/test_gaussian_mixture.py
(`test_gaussian_mixture_predict_predict_proba`, `test_multiple_init`,
`test_gaussian_mixture_aic_bic`, `test_score_samples`, `test_regularisation`,
and the full/tied/diag/spherical sufficient-statistics tests).
They are independently written; no source test bodies were copied.

Reference likelihood and parameter definitions:
https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html
https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/mixture/_gaussian_mixture.py

The exact one-component fixture consists of (+/-2,0),(0,+/-1).
Its population mean is zero and population covariance diag(2, 0.5).
Regularization 0.1 yields diag(2.1,0.6); spherical covariance is 1.35.
Gaussian log densities use the closed-form determinant and quadratic form.
A second fixture has population covariance [[2.5,1.5],[1.5,2.5]], so losing
correlations is observable. Duplicating the first fixture at centers (-10,0)
and (10,0) checks mixture responsibilities and all covariance parameter counts.

AIC = -2 total log likelihood + 2 parameter_count;
BIC = -2 total log likelihood + log(n) parameter_count.
For k components and d features, add k*d + k-1 mean/weight parameters to
k*d*(d+1)/2 (full), d*(d+1)/2 (tied), k*d (diag), or k (spherical).

The tests additionally exercise positive regularization for duplicate points,
zero-regularization singular errors, invalid input/parameters, failed-refit
state retention, deterministic seeds, restart selection, finite distant-query
posteriors (log-sum-exp), finite iteration-limited fits, and proptest-generated
translation/scale/row-permutation equivariance in the unique one-component case.
Multi-component permutation invariance is deliberately not required: seeded
initialization samples indices and local optima can legitimately differ.

An additional overlapping-components differential fixture was generated with
scikit-learn 1.9.1, GaussianMixture(2, covariance_type=type, reg_covar=0.1,
n_init=20, max_iter=2000, tol=1e-10, random_state=42), on the ten rows embedded
in `overlapping_components_match_sklearn_1_9_1_likelihood`. Its four final
mean likelihoods exercise iterative soft responsibility updates, beyond the
closed-form red-phase fixtures. This was added during implementation verification.

Independent numerical cross-review added distant duplicate components at
separations 1e12, 1e150 and 1e154. Exact component centers and regularization
must survive both centered-moment calculations and vanishing competing
component densities. All covariance types must retain the closed-form finite
mixture log likelihood. Zero responsibility rows must not corrupt moments.

## Gaussian mixture reference suite (`tests/gmm_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause); see `THIRD_PARTY_NOTICES`. Fixtures in `tests/fixtures/gmm/` come from scikit-learn (`tol=1e-14`, 10 restarts) and mclust 6.1.4 (GPL, only run) for single-component, separated, overlapping and (scikit-learn only) regularised data over all four covariance types. Means, weights, covariances and responsibilities use 1e-6 (EM stopping bound); log likelihood, AIC and BIC use 1e-9. mclust's BIC is negated and it reports no AIC. No divergence or disagreement.

`trace_*.json` start EM from given weights, means and precisions without regularisation: parameters after 1 and 5 iterations against scikit-learn and mclust `me`, and scikit-learn's states at several `tol` against raso's after as many iterations, at 1e-10 relative (the references agree to about 1e-13). scikit-learn's predict case runs on its own `RandomData` from the true parameters. Not ported: warm start, sampling, `fit_predict`, sufficient-statistic internals.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Parameters, likelihood, information criteria; ported cases | matches reference |  |
| EM traces from fixed initial parameters | matches reference |  |
| Iteration ordering and convergence test | matches reference on well-conditioned fits | From matching initial parameters, `n_iter`, flag and parameters agree numerically at several `tol` and under the iteration cap |
| `lower_bound` | intended difference from scikit-learn | That of the returned parameters; scikit-learn reports the bound from the E step before the final M step. The two need not be within `tol` |
| Empty component | intended difference | raso re-anchors it on an observation |
| Component collapsing onto one point with `reg_covar=0` | intended difference | raso errors; scikit-learn can complete. Use a positive `reg_covar` |
| Choice among restarts | intended difference | raso ranks by the likelihood of the returned parameters (not asserted by a reference test) |
