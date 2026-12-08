"""Tests of the normalization statistics."""
import copy

import numpy as np
import pytest

from pneumonia.data import compute_norm_stats, load_or_compute_norm_stats


def test_constant_image():
    """A constant image of value 51 has mean 51/255 = 0.2 and zero standard deviation."""
    stats = compute_norm_stats(np.full((10, 8, 8), 51, dtype=np.uint8))
    assert stats["mean"] == pytest.approx(0.2)
    assert stats["std"] == pytest.approx(0.0, abs=1e-6)      # floating point: never compare with ==


def test_matches_numpy():
    """The chunked computation gives the same result as numpy on the whole array."""
    X = np.random.default_rng(0).integers(0, 256, (50, 16, 16), dtype=np.uint8)
    reference = X.astype(np.float64) / 255
    stats = compute_norm_stats(X)
    assert stats["mean"] == pytest.approx(reference.mean())
    assert stats["std"] == pytest.approx(reference.std())


def test_chunk_size_does_not_change_result():
    """The memory-saving chunking must not change the numbers."""
    X = np.random.default_rng(1).integers(0, 256, (50, 16, 16), dtype=np.uint8)
    small, large = compute_norm_stats(X, chunk_size=7), compute_norm_stats(X, chunk_size=1000)
    assert small["mean"] == pytest.approx(large["mean"])
    assert small["std"] == pytest.approx(large["std"])


def test_stats_stay_frozen_once_computed(tmp_path, cfg):
    """Requirement: statistics are computed once on the training set, saved, and then only reloaded,
    so images from other splits can never change them."""
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["norm_json"] = str(tmp_path / "norm.json")
    rng = np.random.default_rng(2)
    train_like = rng.integers(0, 100, (10, 8, 8), dtype=np.uint8)
    other_data = rng.integers(150, 256, (10, 8, 8), dtype=np.uint8)

    first = load_or_compute_norm_stats(train_like, cfg)
    second = load_or_compute_norm_stats(other_data, cfg)     # different data, but the file already exists
    assert first == second
