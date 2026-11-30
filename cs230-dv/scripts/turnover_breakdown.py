"""Split the untrained certified ranker's weekly turnover into mix changes and exposure changes (validation)."""
import logging, numpy as np, pandas as pd
from cs230_baselines import pipeline
from cs230_baselines.backtest import simulate, covariances
from cs230_baselines.data import load_data
from cs230_baselines.features import cash_rate
from cs230_baselines.goals import GOALS
from cs230_baselines.ranker import BaseQP, CertifiedConfig, CertifiedPolicy, CertifiedRankerStrategy
from cs230_baselines.ranker.data import STOCK_COLS, MARKET_COLS
logging.basicConfig(level=logging.WARNING)
close, volume, fred = load_data()
rf = cash_rate(fred, close.sort_index().index)
ds = pipeline.prepare_data(close, volume, fred, None, "val")
risk = pipeline.fit_risk_model(ds)
tickers, train_w, dev_w = pipeline.training_weeks(ds, close, rf)
cfg = CertifiedConfig(max_epochs=0, use_controller=False)
net = CertifiedPolicy(len(STOCK_COLS) + 1, len(MARKET_COLS))
goals = GOALS[:4]
s = CertifiedRankerStrategy("u", [net.eval()], tickers, ds.mu_market, cfg, BaseQP(len(tickers)), {}, goals, (dev_w.pv, dev_w.rv))
ev = ds.ev.copy(); ev["sigma_hat"] = risk.sigma_eval
wk = simulate(s, ev, close, rf, goals, covariances(ev, close))
fam = next(iter(s.families.values()))
dates = sorted(ev.date.unique())
P = np.array([fam.cache[(goals[1].name, d)].drop("CASH").reindex(tickers).fillna(0).to_numpy() for d in dates])
for g in goals:
    W = np.array([fam.cache[(g.name, d)].drop("CASH").reindex(tickers).fillna(0).to_numpy() for d in dates])
    x = W.sum(1); mix = W / np.maximum(x[:, None], 1e-12)
    mix_to = np.abs(np.diff(mix, axis=0)).sum(1) * x[1:]
    exp_to = np.abs(np.diff(x))
    print(f"{g.name:9s} total turnover {wk[wk.goal==g.name].turnover.mean():.3f} | from mix changes ~{mix_to.mean():.3f} | from exposure changes ~{exp_to.mean():.3f} | exposure mean {x.mean():.2f} sd {x.std():.2f}")
