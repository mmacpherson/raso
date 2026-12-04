"""The estimator-protocol details that 0.4's migration notes promise."""

import sys

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from raso import HDBSCAN, MDS, PCA, PPCA, UMAP, SpectralEmbedding

X = np.vstack(
    [np.arange(12.0).reshape(6, 2), np.arange(12.0).reshape(6, 2)[::-1] + 0.5]
)


@pytest.mark.parametrize(
    ("cls", "method"),
    [
        (PCA, "transform"),
        (PCA, "inverse_transform"),
        (PPCA, "transform"),
        (PPCA, "inverse_transform"),
        (PPCA, "observation_mean"),
        (UMAP, "transform"),
    ],
    ids=lambda v: v if isinstance(v, str) else v.__name__,
)
def test_use_before_fit_raises_a_not_fitted_error_that_is_a_value_error(
    cls, method
) -> None:
    with pytest.raises(NotFittedError, match="not fitted") as caught:
        getattr(cls(), method)(X)
    # Existing `except ValueError` code keeps working.
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, AttributeError)


def test_hdbscan_rejects_complex_input() -> None:
    # 0.3.0 converted complex input with a ComplexWarning, dropping the
    # imaginary part; HDBSCAN now rejects it, as the other clusterers do.
    with pytest.raises(ValueError, match="Complex data is not supported"):
        HDBSCAN(min_cluster_size=2).fit(X + 1j)


def test_without_scikit_learn_use_before_fit_raises_value_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sklearn.exceptions", None)  # import now fails
    with pytest.raises(ValueError, match="not fitted") as caught:
        PCA().transform(X)
    assert not isinstance(caught.value, NotFittedError)


def test_a_parameter_set_after_construction_takes_effect_at_the_next_fit() -> None:
    pca = PCA(n_components=1)
    pca.n_components = 2
    assert pca.fit(X).components_.shape == (2, 2)
    ppca = PPCA(n_components=1)
    ppca.solver = "em"
    assert ppca.fit(X).solver_used_ == "em"


@pytest.mark.parametrize(
    ("estimator", "pairwise"),
    [
        (MDS(), False),
        (MDS(dissimilarity="precomputed"), True),
        (SpectralEmbedding(), False),
        (SpectralEmbedding(affinity="precomputed"), True),
    ],
    ids=["MDS", "MDS-precomputed", "Spectral", "Spectral-precomputed"],
)
def test_precomputed_input_is_tagged_pairwise(estimator, pairwise) -> None:
    assert estimator.__sklearn_tags__().input_tags.pairwise is pairwise
