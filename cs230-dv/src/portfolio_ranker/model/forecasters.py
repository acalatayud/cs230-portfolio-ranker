"""Return models: predict next week's *alpha* (log return minus that week's average
over the universe, column 'fwd_alpha'), and turn forecasts into expected returns.

  * ZeroForecast  - no skill (the reference for R^2_oos)
  * RidgeForecast - linear model on within-week ranked features
  * GBTForecast   - gradient-boosted trees on the same features
  * LSTMForecast  - LSTM over the last WINDOW days, averaged over several seeds
  * ensemble()    - average of the per-week z-scored predictions of several models

expected_returns() turns a forecast into an expected weekly return for the
optimizers: mu_market + IC * sigma * z (Grinold's "alpha = IC x volatility x
score"). With no skill on dev (IC <= 0) it falls back to the same expected
return for every stock, so noisy forecasts cannot push the portfolio around.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from ..config import MAX_IC, SEED

log = logging.getLogger(__name__)

TARGET = "fwd_alpha"


@dataclass
class ForecastInput:
    """One split: its rows and, for sequence models, the (N, WINDOW, F) daily windows."""
    rows: pd.DataFrame
    seq: np.ndarray | None = None


@runtime_checkable
class Forecaster(Protocol):
    """A return model. needs_sequences: fit/predict read ForecastInput.seq; refit_on_full: after model selection
    on dev, refit on all pre-evaluation weeks before forecasting the evaluation split."""
    name: str
    needs_sequences: bool
    refit_on_full: bool

    def fit(self, data: ForecastInput, dev: ForecastInput | None = None) -> Forecaster: ...

    def predict(self, data: ForecastInput) -> np.ndarray: ...


def _winsorized_target(rows, lo=0.01, hi=0.99):
    y = rows[TARGET]
    return y.clip(y.quantile(lo), y.quantile(hi))


class ZeroForecast:
    name = "Naive (zero alpha)"
    needs_sequences, refit_on_full = False, True

    def fit(self, data: ForecastInput, dev: ForecastInput | None = None) -> ZeroForecast:
        return self

    def predict(self, data: ForecastInput) -> np.ndarray:
        return np.zeros(len(data.rows))


class RidgeForecast:
    needs_sequences, refit_on_full = False, True

    def __init__(self, features: list[str], name: str = "Ridge"):
        self.features, self.name = features, name

    def fit(self, data: ForecastInput, dev: ForecastInput | None = None) -> RidgeForecast:
        self.model = Ridge(alpha=10.0).fit(data.rows[self.features], _winsorized_target(data.rows))
        return self

    def predict(self, data: ForecastInput) -> np.ndarray:
        return self.model.predict(data.rows[self.features])


class GBTForecast:
    """Shallow, heavily regularized trees: weekly alpha is mostly noise, so the
    leaves need many samples (min_samples_leaf) to avoid fitting it."""
    needs_sequences, refit_on_full = False, True

    def __init__(self, features: list[str], name: str = "Gradient-boosted trees"):
        self.features, self.name = features, name

    def fit(self, data: ForecastInput, dev: ForecastInput | None = None) -> GBTForecast:
        rows = data.rows
        self.model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_depth=3, max_leaf_nodes=8, min_samples_leaf=500,
            l2_regularization=1.0, random_state=SEED)
        self.model.fit(rows[self.features], _winsorized_target(rows))
        return self

    def predict(self, data: ForecastInput) -> np.ndarray:
        return self.model.predict(data.rows[self.features])


def _lstm_net(n_features: int, hidden: int, layers: int, dropout: float):
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(h[-1]).squeeze(-1)
    return LSTMNet()


class LSTMForecast:
    """2-layer LSTM over daily sequences, trained with a Huber loss on the
    standardized alpha and early stopping on the dev year (never on validation or
    test). n_seeds networks are trained and their predictions averaged, which
    reduces the seed-to-seed variance that dominates on low-signal targets."""
    name = "LSTM"
    needs_sequences, refit_on_full = True, False      # early-stopped on dev, so not refit without it

    def __init__(self, n_features, hidden=32, layers=2, dropout=0.2, lr=1e-3,
                 epochs=30, batch=512, patience=4, n_seeds=3):
        self.cfg = dict(n_features=n_features, hidden=hidden, layers=layers, dropout=dropout)
        self.lr, self.epochs, self.batch, self.patience, self.n_seeds = lr, epochs, batch, patience, n_seeds
        self.states, self.scale = [], 1.0

    def __getstate__(self):                            # picklable: weights only, nets rebuilt on load
        return {k: v for k, v in self.__dict__.items() if k != "_nets"}

    @property
    def nets(self):
        if getattr(self, "_nets", None) is None:               # after unpickling: rebuild from the weights
            import torch
            with torch.random.fork_rng():                     # building a net must not move the global RNG
                self._nets = [_lstm_net(**self.cfg) for _ in self.states]
            for net, state in zip(self._nets, self.states, strict=True):
                net.load_state_dict(state)
                net.eval()
        return self._nets

    def fit(self, data: ForecastInput, dev: ForecastInput | None = None) -> LSTMForecast:
        import torch
        if data.seq is None or dev is None or dev.seq is None:
            raise ValueError("LSTMForecast needs sequences for the training and dev splits")
        y = _winsorized_target(data.rows).to_numpy(np.float32)
        self.scale = float(np.std(y)) or 1.0           # train on standardized targets
        X, Y = torch.from_numpy(data.seq), torch.from_numpy(y / self.scale)
        Xd = torch.from_numpy(dev.seq)
        Yd = torch.from_numpy((dev.rows[TARGET].to_numpy(np.float32) / self.scale).clip(-5, 5))
        loss_fn = torch.nn.HuberLoss(delta=1.0)
        self.states, self._nets = [], []
        for s in range(self.n_seeds):
            torch.manual_seed(SEED + s)
            net = _lstm_net(**self.cfg)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-5)
            best, best_state, bad = np.inf, None, 0
            for epoch in range(self.epochs):  # noqa: B007 (epoch is logged after the loop)
                net.train()
                perm = torch.randperm(len(X))
                for i in range(0, len(X), self.batch):
                    b = perm[i:i + self.batch]
                    opt.zero_grad()
                    loss = loss_fn(net(X[b]), Y[b])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    dev_loss = loss_fn(net(Xd), Yd).item()
                if dev_loss < best - 1e-5:
                    best, bad = dev_loss, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(best_state)
            log.info("[LSTM] seed %d: %d epochs, best dev loss %.4f", s, epoch + 1, best)
            self.states.append(best_state)
            self._nets.append(net)
        return self

    def predict(self, data: ForecastInput) -> np.ndarray:
        import torch
        seq = data.seq
        outs = []
        with torch.no_grad():
            for net in self.nets:
                net.eval()
                outs.append(torch.cat([net(torch.from_numpy(seq[i:i + 4096]))
                                       for i in range(0, len(seq), 4096)]).numpy())
        return np.mean(outs, axis=0) * self.scale


ZERO = ZeroForecast.name                       # the no-skill reference forecaster


def cs_zscore(dates, pred):
    """Z-score a forecast within each date (clipped to +-3)."""
    s = pd.Series(np.asarray(pred, dtype=float))
    g = s.groupby(np.asarray(dates))
    z = (s - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.fillna(0.0).clip(-3, 3).to_numpy()


def ensemble(dates, preds):
    """Equal-weight average of several models' per-date z-scored forecasts,
    rescaled to the members' average spread so it stays in return units."""
    scale = np.mean([np.std(p) for p in preds])
    return np.mean([cs_zscore(dates, p) for p in preds], axis=0) * scale


def expected_returns(score, sigma, ic, mu_market):
    """Expected weekly return per stock: mu_market + IC * sigma * score, with
    IC from the dev year clipped to [0, MAX_IC]."""
    ic = float(np.clip(np.nan_to_num(ic), 0.0, MAX_IC))
    return mu_market + ic * np.asarray(sigma) * np.asarray(score)
