# PCA test provenance and contract

These are newly authored Rust tests and numerical examples, not copied upstream test code. The test-first commit deliberately contains no implementation.

Primary sources consulted:

- [scikit-learn PCA tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_pca.py): inspired fit/transform agreement, projected covariance, inverse projection, variance accounting and rectangular-input coverage.
- [R prcomp documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/prcomp.html) and [implementation](https://github.com/wch/r-source/blob/trunk/src/library/stats/R/prcomp.R): centered, unscaled PCA; sample variances use n-1; loading signs are arbitrary. No R source code is incorporated.

The six-by-three fixture is original data. Expected means, variances, ratios and loading axes were independently evaluated using scikit-learn 1.9.1 `PCA(n_components=3, svd_solver="full")`; this is the reproducible input:

```python
x = np.array([[2.,0.,1.], [0.,1.,2.], [3.,2.,0.],
              [4.,-1.,2.], [-1.,3.,1.], [1.,2.,4.]])
p = PCA(n_components=3, svd_solver="full").fit(x)
```

R's corresponding check is `prcomp(x, center=TRUE, scale.=FALSE)`: compare `sdev^2` with explained variance and `t(rotation)` with component rows, allowing sign changes. R was not installed/executed for fixture generation; the analytical n-1 example cross-checks that documented convention.

Additional exact fixtures cover rank-one, constant and repeated-eigenvalue data. Comparisons use projectors or score Gram matrices when axes are ambiguous. Property tests cover finite ordered variance, orthonormality, full reconstruction, total variance, and spectrum invariance under translation, orthogonal rotation/reflection and row permutation. Truncated reconstruction is checked against discarded variance, not merely shape.

Contract choices: k is 1..=min(n,d), training needs n>=2, finite input and at least one feature. Constant matrices produce zero variance ratios instead of NaNs. Empty held-out batches preserve dimensions. There is no whitening or feature scaling in this initial API.

## Reference suite (`tests/pca_reference.rs`)

Unlike the tests above, these include ported upstream cases (scikit-learn 1.9.1, BSD-3-Clause; see `THIRD_PARTY_NOTICES`) and golden fixtures.

Fixtures in `tests/fixtures/pca/` cover tall, wide, rank-deficient, anisotropic, large-offset and truncated inputs. `<name>.json` comes from scikit-learn 1.9.1 `PCA(svd_solver="full")`; `<name>.r.json` from R 4.6.2 `prcomp` on the same input (R is only run, never copied). Regeneration commands are at the top of `tests/fixtures/generate/pca.py` and `pca.R`.

Mean, variances, ratios, components (up to sign) and training and held-out scores are compared at 1e-9 relative, after first checking the two references against each other. Component signs are additionally compared with scikit-learn. Looser bounds: scores of the 1e8-offset case use 1e-7, because centering at that magnitude carries about 1.5e-8 of mean rounding; variances below 1e-20 of the largest are only required to be below 1e-12 of it. No divergence or disagreement between references was found.

Not ported: sparse input, whitening, `mle` and fractional `n_components`, likelihood scoring, solver selection, array-API and dtype cases.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Everything compared | matches reference | Component signs follow scikit-learn |
