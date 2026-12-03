"""UMAP golden fixtures from umap-learn: 0.6.0 defaults (the legacy pipeline),
with 0.5.12 as a second check.

Run from the repository root, once for each version:

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
        --with umap-learn==0.6.0 python tests/fixtures/generate/umap_reference.py
    (the same with --with umap-learn==0.5.12)

The legacy pipeline is selected explicitly with compatibility_layout=True on
0.6.0, which is what its default None resolves to without a modern optimizer
(umap/umap_.py:1587-1610 at release-0.6.0).
"""

import warnings
from importlib.metadata import version

import numpy as np
import umap
from sklearn.datasets import load_iris

from _common import write
from quality_data import NEIGHBORS, SEEDS, datasets, measure, summarise

warnings.filterwarnings("ignore")
RELEASE = version("umap-learn")
packages = {
    name: version(name)
    for name in ["umap-learn", "pynndescent", "numba", "numpy", "scikit-learn"]
}
legacy = {"compatibility_layout": True} if RELEASE.startswith("0.6") else {}
suffix = "" if RELEASE.startswith("0.6") else ".0512"

for name, x in datasets():
    reference = {}
    for init in ["spectral", "random"]:
        runs = []
        for seed in SEEDS:
            y = umap.UMAP(init=init, random_state=seed, **legacy).fit_transform(x)
            runs.append(measure(x, y))
            if seed == 0 and init == "spectral":
                example, example_measures = y, runs[0]
        reference[init] = summarise(runs)
    write(
        f"umap/{name}{suffix}.json",
        "umap_reference.py",
        packages,
        {
            "neighbors": NEIGHBORS,
            "data": x.tolist(),
            "reference_spectral_init": reference["spectral"],
            "reference_random_init": reference["random"],
            "example_embedding": example.astype(float).tolist(),
            "example_measures": example_measures,
        },
    )

if not suffix:
    # Inputs of ported upstream tests. Iris is Fisher's data set (UCI, CC BY 4.0),
    # taken from scikit-learn.
    iris = load_iris().data
    write(
        "umap/upstream_inputs.json",
        "umap_reference.py",
        packages,
        {
            "iris": iris.tolist(),
            # umap/tests/conftest.py: iris_selection and nn_data (SEED = 189212).
            "iris_selection": np.random.RandomState(189212 + 5)
            .choice([True, False], 150, replace=True, p=[0.75, 0.25])
            .tolist(),
            "nn_data": np.round(
                np.random.RandomState(189212 + 2).uniform(0, 1, size=(1000, 5))[:150],
                12,
            ).tolist(),
        },
    )
