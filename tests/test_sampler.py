"""Test of the balanced sampler."""
import numpy as np
import pandas as pd

from pneumonia.data import make_balanced_sampler


def test_balanced_sampler_gives_equal_weight_to_each_group():
    """Requirement: the 4 groups (target x view) have the same total sampling probability."""
    y = np.array([0] * 60 + [1] * 30 + [0] * 5 + [1] * 5, dtype=np.uint8)
    views = np.array(["AP"] * 90 + ["PA"] * 10)

    sampler = make_balanced_sampler(y, views, seed=0)

    weights = pd.Series(sampler.weights.numpy())
    groups = pd.Series(y.astype(str)) + "_" + pd.Series(views)
    total_per_group = weights.groupby(groups).sum()
    assert len(total_per_group) == 4
    assert np.allclose(total_per_group.values, 1.0)
