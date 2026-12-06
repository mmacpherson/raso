"""Which estimators pickle, exactly as the README says.

Unfitted estimators pickle. The seven classes without out-of-sample methods
pickle fitted or not. The eight fitted classes that hold a native model do
not, until fitted-model persistence lands.
"""

import pickle

import numpy as np
import pytest

import raso
from raso import (
    DBSCAN,
    HDBSCAN,
    MDS,
    PCA,
    PPCA,
    TSNE,
    UMAP,
    AgglomerativeClustering,
    GaussianMixture,
    Isomap,
    KernelPCA,
    KMeans,
    PaCMAP,
    SpectralEmbedding,
    TruncatedSVD,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(30, 3))

# Parameters small enough for 30 rows.
PLAIN = {
    MDS: {},
    TSNE: {"perplexity": 5.0, "n_iter": 50},
    SpectralEmbedding: {"n_neighbors": 10},
    PaCMAP: {"n_neighbors": 5},
    HDBSCAN: {"min_cluster_size": 5},
    DBSCAN: {"eps": 1.0},
    AgglomerativeClustering: {"n_clusters": 2},
}
NATIVE = {
    PCA: {},
    PPCA: {},
    TruncatedSVD: {},
    KernelPCA: {},
    Isomap: {"n_neighbors": 10},
    UMAP: {"n_neighbors": 5, "n_epochs": 10},
    KMeans: {"n_clusters": 2},
    GaussianMixture: {"n_components": 2},
}
ids = lambda cls: cls.__name__  # noqa: E731


def test_the_lists_cover_every_estimator() -> None:
    names = {cls.__name__ for cls in (*PLAIN, *NATIVE)}
    progress = {"Interrupted", "PhaseName", "Progress", "ProgressCallback"}
    assert names == set(raso.__all__) - progress


@pytest.mark.parametrize("cls", [*PLAIN, *NATIVE], ids=ids)
def test_unfitted_estimators_pickle(cls) -> None:
    estimator = cls(**{**PLAIN, **NATIVE}[cls])
    restored = pickle.loads(pickle.dumps(estimator))
    assert type(restored) is cls
    assert restored.get_params() == estimator.get_params()


@pytest.mark.parametrize("cls", PLAIN, ids=ids)
def test_fitted_estimators_without_out_of_sample_methods_pickle(cls) -> None:
    fitted = cls(**PLAIN[cls]).fit(X)
    restored = pickle.loads(pickle.dumps(fitted))
    learned = [k for k in vars(fitted) if k.endswith("_") and not k.startswith("_")]
    assert learned
    for key in learned:
        np.testing.assert_equal(
            getattr(restored, key), getattr(fitted, key), err_msg=key
        )


@pytest.mark.parametrize("cls", NATIVE, ids=ids)
def test_fitted_estimators_holding_a_native_model_do_not_pickle(cls) -> None:
    fitted = cls(**NATIVE[cls]).fit(X)
    with pytest.raises((TypeError, pickle.PicklingError)):
        pickle.dumps(fitted)
