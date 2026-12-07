"""Shared fixtures: the synthetic market (no internet) and the dataset built from it."""
import pytest

from portfolio_ranker.data.features import build_dataset
from portfolio_ranker.data.sources import make_synthetic


@pytest.fixture(scope="session")
def market():
    """(close, volume, fred) of the synthetic market."""
    return make_synthetic()


@pytest.fixture(scope="session")
def dataset(market):
    """(rows, daily) built from the synthetic market."""
    close, volume, fred = market
    return build_dataset(close, volume, fred)
