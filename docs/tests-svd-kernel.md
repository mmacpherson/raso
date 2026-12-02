# Truncated SVD and Kernel PCA test provenance

The contract tests were written before implementation. They use independently derived small matrices and invariants inspired by the primary scikit-learn suites, rather than requiring scikit-learn at runtime:

- [TruncatedSVD tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_truncated_svd.py): singular-value/score-norm consistency, variance ratios computed from population variance of scores, inverse reconstruction and component limits.
- [KernelPCA tests](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/decomposition/tests/test_kernel_pca.py): training fit-transform consistency, retained independent training data, out-of-sample transforms, rank deficiency and kernel validation.
- [Kernel PCA original formulation](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/scholkopf98.pdf): centered kernel eigensystem and projection onto normalized feature-space axes.

Analytic SVD fixture diag(3,2), with one zero row, has singular values 3 and 2; projected population variances 2 and 8/9; variance ratios 9/13 and 4/13. A large nonzero feature mean distinguishes uncentered SVD from PCA.

For RBF data [-1,0,1], let a=exp(-gamma), b=exp(-4 gamma). Centered kernel eigenvalues are 1-b, 1-4a/3+b/3, and zero. For polynomial (xy+1)^2 on the same rows the nonzero eigenvalues are 4 and 2/3. Cosine tests compare score Gram matrices to centered normalized dot products, including a zero vector. The two-training-point RBF fixture computes an out-of-sample projection analytically and checks independence from query batch composition.

Property tests check orthogonality, singular/eigenvalue ordering, reconstruction monotonicity and full-rank recovery, row permutations, and RBF translation/reflection invariance. Targeted tests cover scale changes, duplicates, zero rank, one sample, nonfinite input and nonrepresentable results. Comparisons use Gram matrices/projectors where eigenspace signs or rotations are nonunique.

The initial implementation targets dense ndarray input with exact bounded Jacobi eigensolvers, not sparse storage or randomized solvers. Truncated SVD accepts 1 <= k <= min(n,d), uses no centering, and reports zero variance ratios for constant data. Kernel PCA keeps requested zero modes as zero columns, validates positive gamma / positive integer polynomial degree / nonnegative coef0, and has no inverse-transform contract (a nonlinear inverse requires a separate approximation).
