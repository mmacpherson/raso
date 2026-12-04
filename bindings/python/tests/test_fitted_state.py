"""Fitting keeps the Rust model (stage 2B reshape).

Every stateful class stores the model its fit returned: after ``fit_transform``
or ``fit_predict`` the out-of-sample method works without refitting, and where
both calls compute the same thing they return the same values.
"""

import numpy as np
import pytest

from raso import (
    PCA,
    PPCA,
    UMAP,
    GaussianMixture,
    Isomap,
    KernelPCA,
    KMeans,
    TruncatedSVD,
)

# Three separated groups of ten points in four dimensions.
X = np.vstack(
    [
        np.arange(40, dtype=np.float64).reshape(10, 4) % 7 * 0.1 + offset
        for offset in (0.0, 5.0, 10.0)
    ]
)


@pytest.mark.parametrize(
    "make",
    [
        lambda: PCA(n_components=2),
        lambda: PPCA(n_components=2),
        lambda: TruncatedSVD(n_components=2),
    ],
    ids=["PCA", "PPCA", "TruncatedSVD"],
)
def test_transform_after_fit_transform_equals_it(make):
    est = make()
    y = est.fit_transform(X)
    np.testing.assert_array_equal(est.transform(X), y)


@pytest.mark.parametrize(
    "make",
    [
        lambda: KernelPCA(n_components=2),
        lambda: Isomap(n_components=2, n_neighbors=12),
        lambda: UMAP(n_neighbors=5, n_epochs=20, random_state=0),
    ],
    ids=["KernelPCA", "Isomap", "UMAP"],
)
def test_transform_after_fit_transform_needs_no_refit(make):
    # The training embedding and transform(X) are different computations here,
    # so only shape and finiteness are compared.
    est = make()
    y = est.fit_transform(X)
    z = est.transform(X[:5])
    assert z.shape == (5, y.shape[1])
    assert np.isfinite(z).all()


def test_kmeans_predict_and_transform_after_fitting_equal_the_fit_results():
    est = KMeans(n_clusters=3, random_state=0)
    labels = est.fit_predict(X)
    np.testing.assert_array_equal(est.predict(X), labels)
    distances = est.fit_transform(X)
    np.testing.assert_array_equal(est.transform(X), distances)


def test_gaussian_mixture_predict_after_fit_predict_equals_it():
    est = GaussianMixture(n_components=3, random_state=0)
    labels = est.fit_predict(X)
    np.testing.assert_array_equal(est.predict(X), labels)
