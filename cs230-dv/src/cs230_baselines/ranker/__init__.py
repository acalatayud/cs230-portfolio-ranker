"""Goal-conditioned ranker: one network that adjusts the main-baseline portfolio for any investor.

  base.py      base portfolio (main baseline's target without trading costs), any gamma
  data.py      week-by-week arrays, goal vector
  model.py     the network (goal-modulated stock encoder, cross-stock attention, capped softmax,
               trade gate) and the differentiable investor score
  train.py     rollout training on the ranker's own holdings, consistency and drawdown losses
  strategy.py  the trained ranker as a backtest strategy
  certified.py the certified ranker (ours, final): shared mix + monotone exposure + order-preserving
               loss-limit controller; goal consistency and loss limits guaranteed on executed portfolios
"""
from .base import BaseQP
from .certified import CertifiedConfig, CertifiedPolicy, CertifiedRankerStrategy, LossLimitController, train_certified
from .data import TRAIN_GAMMAS, WeekData, build_weeks, goal_vector
from .model import GoalRanker, capped_softmax, week_utility
from .strategy import RankerStrategy
from .train import RankerConfig, train_ranker

__all__ = ["BaseQP", "CertifiedConfig", "CertifiedPolicy", "CertifiedRankerStrategy", "LossLimitController",
           "train_certified", "GoalRanker", "RankerConfig", "RankerStrategy", "TRAIN_GAMMAS", "WeekData", "build_weeks",
           "capped_softmax", "goal_vector", "train_ranker", "week_utility"]
