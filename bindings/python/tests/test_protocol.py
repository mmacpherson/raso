"""The estimator-protocol details that 0.4's migration notes promise."""

import sys

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from raso import MDS, PCA, PPCA, UMAP, SpectralEmbedding

X = np.vstack(
    [np.arange(12.0).reshape(6, 2), np.arange(12.0).reshape(6, 2)[::-1] + 0.5]
)


@pytest.mark.parametrize("cls", [PCA, PPCA, UMAP], ids=lambda c: c.__name__)
def test_use_before_fit_raises_a_not_fitted_error_that_is_a_value_error(cls) -> None:
    with pytest.raises(NotFittedError, match="not fitted") as caught:
        cls().transform(X)
    # Existing `except ValueError` code keeps working.
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, AttributeError)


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
