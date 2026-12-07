"""Every strategy and forecaster implements its protocol, so the backtest and training treat them alike."""
import pytest

from portfolio_ranker.model.forecasters import Forecaster, GBTForecast, LSTMForecast, RidgeForecast, ZeroForecast
from portfolio_ranker.strategies.base import MarketContext, Strategy
from portfolio_ranker.strategies.baselines import (
    AllCash,
    BuyAndHold,
    MeanVariance,
    RuleBasedRanker,
    SpyCash,
    TopKDropout,
)
from portfolio_ranker.strategies.certified import CertifiedRankerStrategy
from portfolio_ranker.strategies.penalty import RankerStrategy
from portfolio_ranker.strategies.published import DeepPPPStrategy, DLPOStrategy


@pytest.mark.parametrize("strategy", [AllCash(), BuyAndHold(), TopKDropout("f"), SpyCash(1.0), RuleBasedRanker("f"),
                                      MeanVariance("mv")])
def test_baselines_are_strategies(strategy):
    assert isinstance(strategy, Strategy)


@pytest.mark.parametrize("cls", [CertifiedRankerStrategy, RankerStrategy, DeepPPPStrategy, DLPOStrategy])
def test_learned_strategies_have_the_interface(cls):
    assert callable(cls.weights) and isinstance(cls.goal_aware, bool)


@pytest.mark.parametrize("model", [ZeroForecast(), RidgeForecast(["a"]), GBTForecast(["a"]), LSTMForecast(4)])
def test_forecasters_follow_the_protocol(model):
    assert isinstance(model, Forecaster)


def test_market_context_is_immutable():
    ctx = MarketContext(close=None, cash_ret=0.001)
    assert ctx.drawdown == 0.0
    with pytest.raises(AttributeError):
        ctx.cash_ret = 0.0
