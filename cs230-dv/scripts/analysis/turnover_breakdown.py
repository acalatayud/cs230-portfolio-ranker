"""Split the untrained certified ranker's weekly turnover into mix changes and exposure changes (validation).

  PYTHONPATH=src python scripts/analysis/turnover_breakdown.py               cost-aware stock mix (the default since run 04)
  PYTHONPATH=src python scripts/analysis/turnover_breakdown.py --cost-free   the cost-free mix (EXPERIMENTS.md section 10)
"""
import argparse
import logging

import numpy as np

from portfolio_ranker.data.dataset import load_market, prepare_data
from portfolio_ranker.data.weeks import MARKET_COLS, STOCK_COLS
from portfolio_ranker.evaluation.backtest import covariances, simulate
from portfolio_ranker.goals import GOALS
from portfolio_ranker.model.base_qp import BaseQP
from portfolio_ranker.model.certified import CertifiedPolicy
from portfolio_ranker.params import CertifiedConfig, DataParams
from portfolio_ranker.strategies.certified import CertifiedRankerStrategy
from portfolio_ranker.training.forecasters import fit_risk_model
from portfolio_ranker.training.weeks import build_policy_weeks

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cost-free", action="store_true", help="shared mix from the cost-free Markowitz portfolio")
args = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
market = load_market(DataParams())
ds = prepare_data(market, "val")
risk = fit_risk_model(ds)
weeks = build_policy_weeks(ds, market)
cfg = CertifiedConfig(max_epochs=0, use_controller=False, cost_aware_mix=not args.cost_free)
net = CertifiedPolicy(len(STOCK_COLS) + 1, len(MARKET_COLS))
goals = GOALS[:4]
s = CertifiedRankerStrategy("u", [net.eval()], weeks.tickers, ds.mu_market, cfg, BaseQP(len(weeks.tickers)), {},
                            goals, (weeks.dev.pv, weeks.dev.rv))
ev = ds.ev.copy()
ev["sigma_hat"] = risk.model.predict(ds.ev)
wk = simulate(s, ev, market.close, market.rf, goals, covariances(ev, market.close))
fam = next(iter(s.families.values()))
dates = sorted(ev.date.unique())
for g in goals:
    W = np.array([fam.cache[(g.name, d)].drop("CASH").reindex(weeks.tickers).fillna(0).to_numpy() for d in dates])
    x = W.sum(1)
    mix = W / np.maximum(x[:, None], 1e-12)
    mix_to = np.abs(np.diff(mix, axis=0)).sum(1) * x[1:]
    exp_to = np.abs(np.diff(x))
    print(f"{g.name:9s} total turnover {wk[wk.goal == g.name].turnover.mean():.3f} | from mix changes "
          f"~{mix_to.mean():.3f} | from exposure changes ~{exp_to.mean():.3f} | exposure mean {x.mean():.2f} "
          f"sd {x.std():.2f}")
