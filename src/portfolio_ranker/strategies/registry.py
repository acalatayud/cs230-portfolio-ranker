"""The list of strategies an experiment evaluates, built from its params and trained models.

Order matters only for the report: goal-blind baselines, goal-aware baselines, the rankers (ours first),
then the published methods.
"""
from __future__ import annotations

from dataclasses import fields

from ..checkpoints import TrainedExperiment
from ..config import MAIN_BASELINE as MAIN
from ..goals import EXTRA_GOALS, GOALS, Goal
from ..model.base_qp import BaseQP
from ..model.forecasters import ZERO
from ..params import CertifiedConfig, ExperimentParams, RankerConfig
from .base import Strategy
from .baselines import AllCash, BuyAndHold, MeanVariance, RuleBasedRanker, SpyCash, TopKDropout
from .certified import CertifiedRankerStrategy
from .penalty import RankerStrategy
from .published import DEEP_PPP_CASH, DLPO_CASH, DeepPPPStrategy, DLPOStrategy

Run = tuple[Strategy, str]              # (strategy, name of the return forecaster it reads)


def experiment_goals(params: ExperimentParams) -> list[Goal]:
    """The milestone's investors; with the ranker, also unseen risk aversions and a loss-averse investor."""
    return GOALS + EXTRA_GOALS if params.ranker.enabled else list(GOALS)


def _config(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def build_strategies(params: ExperimentParams, trained: TrainedExperiment, mu_market: float,
                     forecaster_names: list[str], goals: list[Goal]) -> list[Run]:
    best = trained.returns.best
    runs: list[Run] = [(AllCash(), ZERO), (BuyAndHold(), ZERO), (SpyCash(trained.spy_ratio), ZERO)]
    runs += [(TopKDropout(name), name) for name in forecaster_names if name != ZERO]
    runs += [(RuleBasedRanker(best), best)]
    if params.forecast.include_markowitz:
        runs += [(MeanVariance("Markowitz, historical means", mu="historical", sigma="historical"), ZERO),
                 (MeanVariance("Markowitz, equal expected returns", sigma="historical"), ZERO),
                 (MeanVariance(MAIN), ZERO),
                 (MeanVariance(f"Markowitz + HAR risk + {best} returns"), best)]

    policy = trained.policy
    if trained.rankers is not None and policy is not None:
        qp, cov_cache = BaseQP(len(policy.tickers)), {}            # shared: each week's QP is solved once
        for v in trained.rankers.variants:
            if v.kind == "certified":
                cfg = _config(CertifiedConfig, v.config)
                s = CertifiedRankerStrategy(v.name, v.nets, policy.tickers, mu_market, cfg, qp, cov_cache, goals,
                                            (policy.miss_pv, policy.miss_rv), ca_start=policy.ca_start)
            else:
                s = RankerStrategy(v.name, v.nets, policy.tickers, mu_market, _config(RankerConfig, v.config), qp,
                                   cov_cache)
            runs.append((s, ZERO))
    if trained.published is not None and policy is not None:
        pub = trained.published
        runs += [(DeepPPPStrategy(pub.deep_ppp, policy.tickers), ZERO),
                 (DLPOStrategy(pub.dlpo, policy.tickers, pub.dlpo_scale), ZERO)]
        if pub.deep_ppp_cash:
            runs.append((DeepPPPStrategy(pub.deep_ppp_cash, policy.tickers, DEEP_PPP_CASH), ZERO))
        if pub.dlpo_cash:
            runs.append((DLPOStrategy(pub.dlpo_cash, policy.tickers, pub.dlpo_scale, DLPO_CASH), ZERO))
    return runs
