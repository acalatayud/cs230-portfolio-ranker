"""Shared fixtures: the synthetic market (no internet) and the dataset built from it."""
import pytest

from cs230_baselines.data import make_synthetic
from cs230_baselines.features import build_dataset


@pytest.fixture(scope="session")
def market():
    """(close, volume, fred) of the synthetic market."""
    return make_synthetic()


@pytest.fixture(scope="session")
def dataset(market):
    """(rows, daily) built from the synthetic market."""
    close, volume, fred = market
    return build_dataset(close, volume, fred)
