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
