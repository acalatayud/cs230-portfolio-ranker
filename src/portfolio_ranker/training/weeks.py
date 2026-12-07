"""Weekly training arrays for the learned policies (built once per training run and shared)."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.dataset import FIT_SPLITS, HISTORY, Dataset, Market
from ..data.features import holding_days, holding_window
from ..data.weeks import WeekData, attach_risk_miss, build_weeks
from ..model.base_qp import BaseQP
from ..model.risk import RiskForecast

log = logging.getLogger(__name__)


@dataclass
class PolicyWeeks:
    """tickers; training weeks (2005-2017, cross-fitted risk forecasts) and dev weeks (2018); folds(year) gives
    the strict walk-forward arrays (fit weeks, held weeks) of one year."""
    tickers: list[str]
    train: WeekData
    dev: WeekData
    folds: Callable[[int], tuple[WeekData, WeekData]] | None = None


def cross_fitted_sigma(rows: pd.DataFrame, risk_cols: list[str], n_folds: int = 4) -> np.ndarray:
    """Out-of-sample risk forecasts for training weeks: each block of years from a model fit on the others."""
    years = rows["date"].dt.year
    out = np.full(len(rows), np.nan)
    for block in np.array_split(np.array(sorted(years.unique())), n_folds):
        held = years.isin(block).to_numpy()
        out[held] = RiskForecast(risk_cols).fit(rows[~held]).predict(rows[held])
    return out


def build_policy_weeks(ds: Dataset, market: Market) -> PolicyWeeks:
    """The risk-miss signal runs across training and dev in order; the dev block starts from the training
    block's cost-aware holdings."""
    tickers = sorted(ds.rows["ticker"].unique())
    fit_rows = (pd.concat([ds.parts[HISTORY], ds.train, ds.parts["train_dev"]])
                .sort_values(["date", "ticker"]).reset_index(drop=True))
    log.info("[policies] cross-fitted risk forecasts and base portfolios for %d training weeks",
             fit_rows["date"].nunique())
    qp = BaseQP(len(tickers))
    train_w = build_weeks(fit_rows, cross_fitted_sigma(fit_rows, ds.risk_cols), market.close, market.rf, tickers,
                          ds.mu_market, qp)
    dev_w = build_weeks(ds.dev, RiskForecast(ds.risk_cols).fit(fit_rows).predict(ds.dev), market.close, market.rf,
                        tickers, ds.mu_market, qp, h0=train_w.ca_end)
    attach_risk_miss(train_w, dev_w)
    return PolicyWeeks(tickers, train_w, dev_w, folds=lambda year: strict_fold(ds, market, year))


def strict_fold(ds: Dataset, market: Market, year: int) -> tuple[WeekData, WeekData]:
    """Walk-forward fold `year` built from earlier data only: the no-skill mean return, the HAR risk model and its
    cross-fitting use the weeks whose holding period ends before the year; then the year's weeks (from the fit
    path's cost-aware holdings). Slicing the full arrays instead would use statistics of later years."""
    tickers = sorted(ds.rows["ticker"].unique())
    rows = (pd.concat([ds.parts[HISTORY]] + [ds.parts[s] for s in FIT_SPLITS])
            .sort_values(["date", "ticker"]).reset_index(drop=True))
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    days = market.close.sort_index().index
    pos = pd.Series(np.arange(len(days)), index=days)
    hd = holding_days(days)
    last_before = pos[days[days < start][-1]]
    ends = rows["date"].map({d: pos[d] + holding_window(hd, d) for d in rows["date"].unique()})
    fit = rows[(rows["date"] < start) & (ends <= last_before)].reset_index(drop=True)   # purge the boundary week
    held = rows[(rows["date"] >= start) & (rows["date"] <= end)].reset_index(drop=True)
    mu = float(fit.loc[fit["split"].isin(FIT_SPLITS), "fwd_ret"].mean())
    qp = BaseQP(len(tickers))                            # fresh: its cache is keyed by date, not by mu
    fit_w = build_weeks(fit, cross_fitted_sigma(fit, ds.risk_cols), market.close, market.rf, tickers, mu, qp)
    held_w = build_weeks(held, RiskForecast(ds.risk_cols).fit(fit).predict(held), market.close, market.rf, tickers,
                         mu, qp, h0=fit_w.ca_end)
    attach_risk_miss(fit_w, held_w)
    return fit_w, held_w
