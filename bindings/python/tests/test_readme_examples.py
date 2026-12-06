"""The Python examples in the "Progress and early stop" section of
docs/methods.md run as written, so they cannot rot."""

from __future__ import annotations

import importlib
import os
import re
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import raso

DOC = Path(__file__).resolve().parents[3] / "docs" / "methods.md"
X = np.random.default_rng(0).normal(size=(60, 3))


def optional(module: str) -> ModuleType:
    """Import ``module``, or skip; with RASO_REQUIRE_OPTIONAL=1 (make and CI),
    a missing optional library fails instead, so these cases keep running."""
    if os.environ.get("RASO_REQUIRE_OPTIONAL") == "1":
        return importlib.import_module(module)
    return pytest.importorskip(module)


def examples() -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split("\n## Progress and early stop\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)


def run(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"raso": raso, "X": X}
    exec(compile(source, str(DOC), "exec"), namespace)
    return namespace


def test_the_section_has_the_two_examples() -> None:
    sources = examples()
    assert len(sources) == 2
    assert "tqdm" in sources[0]
    assert "deadline" in sources[1]


def test_the_tqdm_example_runs_and_closes_its_bar() -> None:
    optional("tqdm")
    namespace = run(examples()[0])
    model = namespace["model"]
    assert isinstance(model, raso.UMAP)
    assert model.n_epochs_run_ == 500
    bar = namespace["bar"]
    assert bar.n == 500
    assert bar.total == 500
    assert bar.disable  # tqdm marks a closed bar disabled


def test_the_tqdm_example_resets_the_bar_for_each_restart() -> None:
    optional("tqdm")
    source = examples()[0].replace(
        "raso.UMAP(n_epochs=500)", "raso.KMeans(3, n_init=3, random_state=0)"
    )
    resets: list[object] = []
    tqdm = importlib.import_module("tqdm")
    original = tqdm.tqdm.reset

    def recording_reset(self: object, total: object = None) -> None:
        resets.append(total)
        original(self, total=total)

    tqdm.tqdm.reset = recording_reset
    try:
        namespace = run(source)
    finally:
        tqdm.tqdm.reset = original
    assert isinstance(namespace["model"], raso.KMeans)
    assert len(resets) == 3  # one optimization segment per restart


def test_the_time_budget_example_runs_within_its_budget() -> None:
    model = run(examples()[1])["model"]
    assert isinstance(model, raso.UMAP)
    assert model.stopped_early_ is False


def test_the_time_budget_example_stops_when_the_budget_runs_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A clock that passes the deadline at the second completed epoch.
    events: list[raso.Progress] = []
    raso.UMAP(n_epochs=500).fit(X, callback=events.append)
    second = next(
        i for i, p in enumerate(events) if p.phase == "optimization" and p.step == 2
    )
    ticks = iter(range(10**6))
    step = 5.0 / (second + 0.5)
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks) * step)
    model = run(examples()[1])["model"]
    assert isinstance(model, raso.UMAP)
    assert model.stopped_early_ is True
    assert model.n_epochs_run_ == 2


def test_the_time_budget_example_raises_before_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter(range(10**6))
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks) * 10.0)
    with pytest.raises(raso.Interrupted):
        run(examples()[1])
