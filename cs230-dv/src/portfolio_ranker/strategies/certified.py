"""The certified ranker (ours) as a strategy: decides for a whole family of investors once per week, applies
the no-trade bands and the order-preserving loss-limit controller, and serves each investor its x_i * p."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..config import COST, HORIZON, MAX_W
from ..covariance import full_covariance
from ..data.weeks import MARKET_COLS, TRAIN_GAMMAS, base_mix, drift_holdings, risk_miss_value, stock_inputs
from ..goals import Goal, is_excluded
from ..model.base_qp import BaseQP
from ..model.certified import REF_GAMMA_INDEX, CertifiedPolicy, family_step, target_base_mix
from ..model.controller import LossLimitController
from ..params import CertifiedConfig
from .base import MarketContext


class _Family:
    """Investors with the same exclusions, decided together so the guarantees hold across them."""

    def __init__(self, goals: list[Goal], eta: float):
        self.goals = goals
        self.controller = LossLimitController(goals, eta)
        self.last = None                                    # (date, mix, exposures, cash return)
        self.cache: dict = {}


class CertifiedRankerStrategy:
    """Decides for a whole family once per week; each goal reads its own x_i * p."""
    goal_aware = True

    def __init__(self, name: str, models: list[CertifiedPolicy], tickers: list[str], mu_market: float,
                 cfg: CertifiedConfig, qp: BaseQP, cov_cache: dict, goals: list[Goal], miss_history=None,
                 ca_start: np.ndarray | None = None, cap: float = MAX_W, cost: float = COST):
        """miss_history: (pv, rv) of the base mix for the weeks before the evaluation split;
        ca_start: holdings of the cost-aware base path at the start of the evaluation split."""
        self.name, self.models, self.tickers, self.mu_market, self.cfg = name, models, tickers, mu_market, cfg
        self.qp, self.cov_cache, self.goals, self.cap = qp, cov_cache, goals, cap
        self.families: dict = {}
        pv, rv = miss_history if miss_history is not None else ([], [])
        self.pv, self.rv = list(pv), list(rv)
        self.last_mix = None                                # (date, base mix) for the realized variance
        self.miss_cache: dict = {}
        self.ca_qp = BaseQP(len(tickers), cost=cost)
        self.ca_h = np.zeros(len(tickers)) if ca_start is None else np.asarray(ca_start, dtype=float)
        self.ca_last = None                                 # (date, cost-aware weights, cash return)
        self.ca_cache: dict = {}

    def _family(self, goal: Goal) -> _Family:
        key = tuple(sorted(goal.excluded))
        if key not in self.families:
            members = [g for g in self.goals if tuple(sorted(g.excluded)) == key] or [goal]
            if goal.name not in {g.name for g in members}:
                members.append(goal)
            self.families[key] = _Family(members, self.cfg.controller_eta)
        return self.families[key]

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        fam = self._family(goal)
        d = pred["date"].iloc[0]
        if (goal.name, d) not in fam.cache:
            self._decide(fam, pred, ctx, d)
        return fam.cache[(goal.name, d)]

    def _decide(self, fam: _Family, pred: pd.DataFrame, ctx: MarketContext, d) -> None:
        close = ctx.close
        n = len(self.tickers)
        p_prev, x_prev = np.zeros(n), np.zeros(len(fam.goals))
        if fam.last is not None:
            d0, p0, x0, cash0 = fam.last
            pos0 = close.index.get_loc(d0)
            px = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill()
            r = px.pct_change().iloc[1:].fillna(0.0).to_numpy()
            rf = np.full(len(r), cash0 / HORIZON)
            growth = np.prod(1 + r, axis=0)
            vp = float(p0 @ growth)
            p_prev = p0 * growth / max(vp, 1e-12)
            for i, g in enumerate(fam.goals):
                c = float(np.prod(1 + rf))
                x_prev[i] = x0[i] * vp / (x0[i] * vp + (1 - x0[i]) * c)
                fam.controller.update(g, x0[i] * (vp - 1) + (1 - x0[i]) * (c - 1))
        z, valid, sig = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        if d not in self.cov_cache:
            self.cov_cache[d] = full_covariance(close, pd.Series(sig, index=self.tickers), self.tickers)
        cov = self.cov_cache[d]
        ref = TRAIN_GAMMAS[REF_GAMMA_INDEX]
        if self.cfg.cost_aware_mix:
            base = self._cost_aware(d, close, cov, valid, ctx.cash_ret)
        else:
            base = self.qp.solve(cov, self.mu_market, ctx.cash_ret, ref, self.cap * valid.astype(float), key=(d, ref))
        allowed = valid & ~np.array([is_excluded(t, fam.goals[0]) for t in self.tickers])
        miss = self._risk_miss(d, close, base_mix(base, valid), cov)
        t = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt)[None]   # noqa: E731
        x_mix = target_base_mix(t(base), t(allowed, torch.bool))
        gam = t([g.risk_aversion for g in fam.goals])
        kap = t([g.loss_aversion for g in fam.goals])
        ps, xs = [], []
        with torch.no_grad():
            for model in self.models:
                p, x, _, _ = family_step(model, t(z), t(pred[MARKET_COLS].iloc[0].to_numpy(float)), x_mix,
                                         t(allowed, torch.bool), t(cov), t(self.mu_market - ctx.cash_ret)[0:1],
                                         t(p_prev), t(x_prev), gam, kap, self.cfg.use_band, cap=self.cap,
                                         miss=t(miss)[0:1], miss_input=self.cfg.use_miss,
                                         miss_rule=self.cfg.miss_rule)
                ps.append(p[0].numpy())
                xs.append(x[0].numpy())
        p, x = np.mean(ps, axis=0), np.mean(xs, axis=0)    # seed average keeps the order
        if self.cfg.use_controller:
            caps = fam.controller.caps()
            x = np.array([min(x[i], caps[g.name]) for i, g in enumerate(fam.goals)])
        for i, g in enumerate(fam.goals):
            w = pd.Series(x[i] * p, index=self.tickers)
            w = w[w > 1e-9]
            w["CASH"] = max(1.0 - float(w.sum()), 0.0)
            fam.cache[(g.name, d)] = w
        fam.last = (d, p, x, float(ctx.cash_ret))

    def _cost_aware(self, d, close, cov, valid, cash_ret) -> np.ndarray:
        """The cost-aware Markowitz (gamma = 9) portfolio at date d, along its own holdings path."""
        if d in self.ca_cache:
            return self.ca_cache[d]
        if self.ca_last is not None:
            d0, x0, cash0 = self.ca_last
            pos0 = close.index.get_loc(d0)
            r = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill().pct_change().iloc[1:].fillna(0.0).to_numpy()
            self.ca_h = drift_holdings(x0, r, np.full(len(r), cash0 / HORIZON))
        x = self.ca_qp.solve(cov, self.mu_market, cash_ret, TRAIN_GAMMAS[REF_GAMMA_INDEX],
                             self.cap * valid.astype(float), h=self.ca_h * valid)
        self.ca_last = (d, x, float(cash_ret))
        self.ca_cache[d] = x
        return x

    def _risk_miss(self, d, close, mix: np.ndarray, cov: np.ndarray) -> float:
        """Signal at date d, from the base mix's past predicted and realized variance (shared by families)."""
        if d in self.miss_cache:
            return self.miss_cache[d]
        if self.last_mix is not None:
            d0, mix0 = self.last_mix
            pos0 = close.index.get_loc(d0)
            r = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill().pct_change().iloc[1:].fillna(0.0)
            self.rv.append(float(((r.to_numpy() @ mix0) ** 2).sum()))
        value = risk_miss_value(self.pv[:-1], self.rv[:-1])      # weeks t-2 and earlier, as in training
        self.pv.append(float(mix @ cov @ mix))
        self.last_mix = (d, mix)
        self.miss_cache[d] = value
        return value
