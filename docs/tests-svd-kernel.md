# Truncated SVD and Kernel PCA test provenance

The contract tests were written before implementation. They use independently derived small matrices and invariants inspired by the primary scikit-learn suites, rather than requiring scikit-learn at runtime:

- [TruncatedSVD tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_truncated_svd.py): singular-value/score-norm consistency, variance ratios computed from population variance of scores, inverse reconstruction and component limits.
- [KernelPCA tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_kernel_pca.py): training fit-transform consistency, retained independent training data, out-of-sample transforms, rank deficiency and kernel validation.
- [Kernel PCA original formulation](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/scholkopf98.pdf): centered kernel eigensystem and projection onto normalized feature-space axes.

Analytic SVD fixture diag(3,2), with one zero row, has singular values 3 and 2; projected population variances 2 and 8/9; variance ratios 9/13 and 4/13. A large nonzero feature mean distinguishes uncentered SVD from PCA.

For RBF data [-1,0,1], let a=exp(-gamma), b=exp(-4 gamma). Centered kernel eigenvalues are 1-b, 1-4a/3+b/3, and zero. For polynomial (xy+1)^2 on the same rows the nonzero eigenvalues are 4 and 2/3. Cosine tests compare score Gram matrices to centered normalized dot products, including a zero vector. The two-training-point RBF fixture computes an out-of-sample projection analytically and checks independence from query batch composition.

Property tests check orthogonality, singular/eigenvalue ordering, reconstruction monotonicity and full-rank recovery, row permutations, and RBF translation/reflection invariance. Targeted tests cover scale changes, duplicates, zero rank, one sample, nonfinite input and nonrepresentable results. Comparisons use Gram matrices/projectors where eigenspace signs or rotations are nonunique.

The initial implementation targets dense ndarray input with exact bounded Jacobi eigensolvers, not sparse storage or randomized solvers. Truncated SVD accepts 1 <= k <= min(n,d), uses no centering, and reports zero variance ratios for constant data. Kernel PCA keeps requested zero modes as zero columns, validates positive gamma / positive integer polynomial degree / nonnegative coef0, and has no inverse-transform contract (a nonlinear inverse requires a separate approximation).

Independent review and follow-up regressions cover near-constant RBF kernels (coordinate scales 1e-4 through 1e-8), large polynomial constant terms (coef0=1e12), constant RBF kernels with seven rows, and SVD variance atop a 1e16 offset. Each regression failed before its numerical fix. RBF uses expm1 and polynomial evaluation subtracts its common constant term before centering; these changes retain the same centered kernel while preserving small genuine modes. SVD subtracts an origin before scaling only for variance reporting, without centering fitted singular axes or transformed scores.

A final near-constant cosine regression covers rows [1, t*s] for t=[0,1,3,7], s=1e-4 through 1e-8, including held-out and zero-vector queries. The initial implementation failed with IndefiniteKernel; cosine now evaluates the common-shifted kernel through negative half squared distance between unit vectors. Zero vectors keep actual cosine zero, represented as -1 after the uniform shift. This preserves the same centered geometry without rounding tiny angular separations away.

## Truncated SVD reference suite (`tests/truncated_svd_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause). Fixtures in `tests/fixtures/truncated_svd/` come from scikit-learn `TruncatedSVD(algorithm="arpack")` and R `svd` (only run). Singular values, variances and ratios are compared at 1e-9 relative, components and scores up to sign at 1e-9; component signs also match scikit-learn. No disagreement between references.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Singular values, variances, components, scores | matches reference |  |
| Recovery of prescribed singular values | intended difference (accepted accuracy) | Gram-matrix diagonalisation; tested at 5e-14 (worst of 200 seeds 1.68e-14); upstream asks 1e-14 |

## Kernel PCA reference suite (`tests/kernel_pca_reference.rs`)

Cases ported from scikit-learn 1.9.1 (BSD-3-Clause). Fixtures in `tests/fixtures/kernel_pca/` come from scikit-learn `KernelPCA(eigen_solver="dense")` and MultivariateStats.jl: RBF (including a nearly constant Gram matrix), polynomial degree 2 and 3, and cosine. Eigenvalues are compared at 1e-9 relative, training and held-out scores up to sign at 1e-9 of the column's magnitude. No divergence or disagreement. Not ported: precomputed and callable kernels, inverse transform, solver selection, sparse input.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Eigenvalues and scores for all fixtures; ported cases | matches reference |  |
