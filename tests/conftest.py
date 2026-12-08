"""Shared fixtures for all tests."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pneumonia.config import load_config


@pytest.fixture(scope="session")
def cfg():
    """The real project configuration (config.yaml in the repository root)."""
    return load_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))


@pytest.fixture
def fake_patients():
    """2000 fake patients with the same confounder as the real data:
    pneumonia is much more frequent in AP (38%) than in PA (9%) images."""
    rng = np.random.default_rng(0)
    n = 2000
    views = rng.choice(["AP", "PA"], n)
    target = (rng.random(n) < np.where(views == "AP", 0.38, 0.09)).astype(int)
    return pd.DataFrame({"patientId": [f"p{i}" for i in range(n)],
                         "Target": target, "view_position": views})
