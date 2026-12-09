"""Symmetric-eigenproblem fixtures for the solver's baseline suite.

The tests are in src/linalg/baseline.rs.

Run from the repository root:

    uv run --no-project --python 3.12 --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/eigen.py

Needs Rscript (R 4.6.2) and julia (1.13.4) on the PATH for the cross-check below;
both are base-only here (no packages). The reference is LAPACK `dsyev` through
scipy. R's `eigen(symmetric = TRUE)` (dsyevr) and Julia's `eigvals(Symmetric(A))`
(LAPACK too) are only run to confirm the numbers: **they are three front ends on
one numerical library, not three independent oracles**, and the fixture says so.
The cases whose spectra are known to high precision (Wilkinson W21+, by Sturm
bisection in `decimal`) are the independent references; the closed forms are in the
Rust tests themselves.

The matrices are exactly symmetric, generated from fixed seeds. Eigenpairs are
sorted ascending; the Rust tests sort whatever the solver returns the same way.
"""

import decimal
import os
import subprocess
import sys
import tempfile

import numpy as np
import scipy
import scipy.linalg as sl

from _common import write

SEED = 20261208
CROSSCHECK_TOLERANCE = 1e-12  # relative to the largest |eigenvalue|


def symmetrize(a):
    return 0.5 * (a + a.T)


def orthogonal(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def swiss_roll_gram(rng, n):
    """Centred Gram matrix of n swiss roll points, rank 2 to 3 plus near-zeros."""
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    x = np.stack([t * np.cos(t), 21 * rng.random(n), t * np.sin(t)], axis=1)
    x = x - x.mean(axis=0)
    return x @ x.T


def cases():
    rng = np.random.default_rng(SEED)
    yield "dense_10", symmetrize(rng.normal(size=(10, 10)))
    yield "dense_40", symmetrize(rng.normal(size=(40, 40)))
    x = rng.normal(size=(60, 30))
    yield "gram_30", x.T @ x
    q = orthogonal(rng, 24)
    lam = np.concatenate(
        [np.full(8, 3.0), np.full(8, 3.0) + 1e-9 * np.arange(8), np.full(8, -2.0)]
    )
    yield "clustered_24", symmetrize(q @ np.diag(lam) @ q.T)
    q = orthogonal(rng, 14)
    yield (
        "graded_12_orders",
        symmetrize(q @ np.diag(10.0 ** -np.linspace(0, 12, 14)) @ q.T),
    )
    q = orthogonal(rng, 20)
    yield (
        "graded_30_orders",
        symmetrize(q @ np.diag(10.0 ** -np.linspace(0, 30, 20)) @ q.T),
    )
    q = orthogonal(rng, 25)
    yield "indefinite_25", symmetrize(q @ np.diag(np.linspace(-5, 7, 25)) @ q.T)
    w = np.abs(rng.normal(size=(30, 30)))
    w = symmetrize(w) * (rng.random((30, 30)) < 0.3)
    w = symmetrize(w)
    np.fill_diagonal(w, 0.0)
    w[0, 1] = w[1, 0] = 1.0  # no isolated row
    d = w.sum(axis=1)
    d[d == 0] = 1.0
    laplacian = np.eye(30) - w / np.sqrt(np.outer(d, d))
    yield "normalised_laplacian_30", symmetrize(laplacian)
    yield "swiss_roll_gram_50", symmetrize(swiss_roll_gram(rng, 50))
    n = 18
    t = (
        np.diag(rng.normal(size=n))
        + np.diag(rng.normal(size=n - 1), 1)
        + np.diag(rng.normal(size=n - 1), -1)
    )
    yield "tridiagonal_18", symmetrize(t)


def reference(a):
    values, vectors = sl.eigh(a, driver="ev")
    return values, vectors


def crosscheck(a, values):
    """Run R and Julia on `a` and return their versions; fail loudly on disagreement."""
    scale = np.abs(values).max()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.csv")
        np.savetxt(path, a, delimiter=",", fmt="%.17g")
        r = subprocess.run(
            [
                "Rscript",
                "-e",
                "m <- as.matrix(read.csv(commandArgs(TRUE)[1], header = FALSE));"
                'cat(sprintf("%.17g", sort(eigen(m, symmetric = TRUE, '
                'only.values = TRUE)$values)), sep = "\\n")',
                path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        r_values = np.array([float(x) for x in r.stdout.split()])
        j = subprocess.run(
            [
                "julia",
                "-e",
                "using LinearAlgebra, DelimitedFiles; m = readdlm(ARGS[1], ','); "
                "for v in sort(eigvals(Symmetric(m))) println(string(v)) end",
                path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        j_values = np.array([float(x) for x in j.stdout.split()])
    worst = (
        max(np.abs(r_values - values).max(), np.abs(j_values - values).max()) / scale
    )
    if worst > CROSSCHECK_TOLERANCE:
        sys.exit(f"cross-check disagrees: {worst:e} relative to the largest eigenvalue")


def versions():
    r = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        check=True,
        capture_output=True,
        text=True,
    )
    j = subprocess.run(
        ["julia", "-e", "print(VERSION)"], check=True, capture_output=True, text=True
    )
    return r.stdout.strip(), j.stdout.strip()


def wilkinson_plus(n=21, digits=40):
    """Eigenvalues of W_n^+ by decimal Sturm bisection.

    The diagonal is |m - i| and the off-diagonals are 1.
    """
    decimal.getcontext().prec = digits + 10
    m = (n - 1) // 2
    diagonal = [decimal.Decimal(abs(m - i)) for i in range(n)]

    def below(x):
        """Number of eigenvalues below x (Sturm sequence of the tridiagonal)."""
        count, q = 0, diagonal[0] - x
        if q < 0:
            count += 1
        for i in range(1, n):
            q = diagonal[i] - x - 1 / (q if q != 0 else decimal.Decimal("1e-60"))
            if q < 0:
                count += 1
        return count

    values = []
    for k in range(n):
        low, high = (
            decimal.Decimal(-3),
            decimal.Decimal(2 * m + 3),
        )  # Gershgorin: |l - d_i| <= 2
        for _ in range(200):
            mid = (low + high) / 2
            if below(mid) > k:
                high = mid
            else:
                low = mid
        values.append((low + high) / 2)
    return diagonal, [format(v, f".{digits}f") for v in values]


r_version, julia_version = versions()
packages = {
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "lapack_driver": "dsyev (scipy.linalg.eigh, driver='ev')",
    "R": r_version,
    "julia": julia_version,
    "cross_check": "R eigen(symmetric=TRUE) and Julia eigvals(Symmetric) agree to "
    "1e-12 of the largest eigenvalue; "
    "all three are LAPACK front ends, one numerical oracle, not independent ones",
}

for name, a in cases():
    values, vectors = reference(a)
    crosscheck(a, values)
    write(
        f"eigen/{name}.json",
        "eigen.py",
        packages,
        {
            "n": a.shape[0],
            "matrix": a.tolist(),
            "eigenvalues": values.tolist(),
            "eigenvectors_by_column": vectors.T.tolist(),
        },
    )

diagonal, values = wilkinson_plus()
write(
    "eigen/wilkinson_21_plus.json",
    "eigen.py",
    {"decimal": "Python standard library, 40 digits, Sturm bisection"},
    {
        "n": 21,
        "diagonal": [float(d) for d in diagonal],
        "off_diagonal": 1.0,
        "eigenvalues_decimal": values,
    },
)
