"""Public estimator contracts; numerical references live in the Rust test suites."""

import numpy as np
import pytest

from raso import Isomap, KernelPCA, PaCMAP, SpectralEmbedding, TruncatedSVD

X = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [3.0, 1.0, 1.0],
        [4.0, 2.0, 1.0],
        [5.0, 3.0, 2.0],
    ]
)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TruncatedSVD(n_components=2),
        lambda: KernelPCA(n_components=2, kernel="rbf", gamma=0.2),
        lambda: SpectralEmbedding(n_components=2, n_neighbors=3),
        lambda: Isomap(n_components=2, n_neighbors=3),
        lambda: PaCMAP(n_components=2, n_neighbors=2, n_iter=30, random_state=42),
    ],
)
def test_estimator_contract(factory):
    model = factory()
    assert model.fit(X, y=None) is model
    out = model.fit_transform(X, y=None)
    assert out.shape == (6, 2)
    assert np.isfinite(out).all()
    assert model.n_features_in_ == 3
    params = model.get_params()
    assert params["n_components"] == 2
    assert model.set_params(n_components=1) is model
    assert model.fit_transform(X).shape == (6, 1)
    with pytest.raises(ValueError):
        model.set_params(not_a_parameter=1)


def test_svd_is_uncentered_and_reconstructs():
    model = TruncatedSVD(n_components=3)
    y = model.fit_transform(X + 100)
    np.testing.assert_allclose(model.inverse_transform(y), X + 100, atol=1e-9)
    np.testing.assert_allclose(model.transform(X + 100), y, atol=1e-9)
    assert model.components_.shape == (3, 3)
    np.testing.assert_allclose(
        model.singular_values_, np.linalg.svd(X + 100, compute_uv=False), rtol=1e-8
    )


@pytest.mark.parametrize("kernel", ["rbf", "poly", "cosine"])
def test_kernel_fit_transform_consistency(kernel):
    model = KernelPCA(n_components=2, kernel=kernel, gamma=0.2)
    y = model.fit_transform(X)
    np.testing.assert_allclose(model.transform(X), y, atol=1e-7)
    assert np.all(model.eigenvalues_ >= 0)


def test_seed_and_input_conversion():
    model = PaCMAP(n_neighbors=2, n_iter=30, random_state=17)
    a = model.fit_transform(X.tolist())
    b = model.fit_transform(X[:, ::-1][:, ::-1])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "model",
    [
        TruncatedSVD(),
        KernelPCA(),
        SpectralEmbedding(n_neighbors=3),
        Isomap(n_neighbors=3),
        PaCMAP(n_neighbors=2, n_iter=10),
    ],
)
def test_invalid_inputs_fail(model):
    with pytest.raises(ValueError):
        model.fit_transform([[float("nan"), 0], [1, 2], [3, 4]])
    with pytest.raises(ValueError):
        model.fit_transform([1, 2, 3])


def test_disconnected_graphs_are_explicit():
    x = [[0.0, 0.0], [0.1, 0.0], [100.0, 0.0], [100.1, 0.0]]
    for model in [
        SpectralEmbedding(n_components=1, n_neighbors=1),
        Isomap(n_components=1, n_neighbors=1),
    ]:
        with pytest.raises(ValueError, match=r"[Dd]isconnected"):
            model.fit_transform(x)


def test_bad_kernel():
    with pytest.raises(ValueError):
        KernelPCA(kernel="typo").fit_transform(X)  # ty: ignore[invalid-argument-type]  # rejected at run time


def test_sklearn_clone_and_pipeline():
    sklearn_base = pytest.importorskip("sklearn.base")
    make_pipeline = pytest.importorskip("sklearn.pipeline").make_pipeline

    model = TruncatedSVD(n_components=2)
    cloned = sklearn_base.clone(model)
    assert cloned.get_params() == model.get_params()
    np.testing.assert_allclose(
        make_pipeline(cloned).fit_transform(X), model.fit_transform(X)
    )


def test_svd_and_kernel_against_sklearn():
    decomposition = pytest.importorskip("sklearn.decomposition")
    for kernel in ["rbf", "poly", "cosine"]:
        ours = KernelPCA(n_components=2, kernel=kernel, gamma=0.2).fit_transform(X)
        ref = decomposition.KernelPCA(
            n_components=2, kernel=kernel, gamma=0.2, eigen_solver="dense"
        ).fit_transform(X)
        np.testing.assert_allclose(ours @ ours.T, ref @ ref.T, atol=1e-7)
    ours = TruncatedSVD(n_components=2).fit_transform(X)
    ref = decomposition.TruncatedSVD(n_components=2, random_state=0).fit_transform(X)
    np.testing.assert_allclose(ours @ ours.T, ref @ ref.T, atol=1e-7)


def test_isomap_heldout_against_sklearn():
    manifold = pytest.importorskip("sklearn.manifold")
    ours = Isomap(n_components=2, n_neighbors=3)
    ref = manifold.Isomap(n_components=2, n_neighbors=3, eigen_solver="dense")
    a, b = ours.fit_transform(X), ref.fit_transform(X)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-7)
    query = X[:2] + 0.05
    np.testing.assert_allclose(
        ours.transform(query) @ a.T, ref.transform(query) @ b.T, atol=1e-7
    )
