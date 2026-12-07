"""Risk model: next week's realized variance from short, medium and long trailing
volatility plus market risk (a HAR-style regression on logs). Trailing 20-day
volatility is kept as the reference in evaluation.risk_metrics."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class RiskForecast:
    """Ridge regression of log next-week realized variance on log trailing
    volatilities (5/20/60 days), market volatility, VIX and beta. Returns weekly
    volatility; exp(pred + s^2/2) corrects the log-normal bias so the variance
    forecast is unbiased in levels."""
    name = "HAR risk model"

    def __init__(self, features):
        self.features = features
    def fit(self, rows):
        y = np.log(rows["fwd_rv"].clip(lower=1e-8))
        self.model = Ridge(alpha=1.0).fit(rows[self.features], y)
        self.s2 = float(np.var(y - self.model.predict(rows[self.features])))
        return self
    def predict(self, rows):
        return np.sqrt(np.exp(self.model.predict(rows[self.features]) + self.s2 / 2))
