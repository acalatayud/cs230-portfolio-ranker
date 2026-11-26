"""Weekly forecast covariance: Ledoit-Wolf on the last year, optionally rescaled to forecast vols."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON

LOOKBACK = 252


def forecast_covariance(close_hist: pd.DataFrame, sigma: pd.Series | None = None,
                        lookback: int = LOOKBACK) -> pd.DataFrame:
    """With sigma, keeps the Ledoit-Wolf correlations and uses sigma as volatilities."""
    from pypfopt import risk_models
    hist = close_hist.iloc[-lookback:].dropna(axis=1)
    cov = risk_models.CovarianceShrinkage(hist, frequency=HORIZON).ledoit_wolf()
    if sigma is not None:
        sd = np.sqrt(np.diag(cov))
        sig = sigma.reindex(cov.index).to_numpy(float)
        cov = cov * np.outer(sig / sd, sig / sd)
    return cov


def full_covariance(close_hist: pd.DataFrame, sigma: pd.Series, tickers: list[str]) -> np.ndarray:
    """(N, N) in `tickers` order; tickers without full history get no correlation."""
    cols = [t for t in tickers if t in close_hist.columns]
    cov = forecast_covariance(close_hist[cols], sigma)
    out = np.diag(np.nan_to_num(sigma.reindex(tickers).to_numpy(float), nan=0.05) ** 2)
    idx = [tickers.index(t) for t in cov.index]
    out[np.ix_(idx, idx)] = cov.to_numpy()
    return out
