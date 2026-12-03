"""The deep forecaster network and its inputs (panel/forecast.py trains it).

  sequence  last WINDOW days: return (clipped +-0.3), return minus SPY, log high/low range, log dollar volume
            minus its 60-day mean, SPY return, valid flag, [+ FinBERT mean sentiment, log(1+count), has news]
  static    the week's stock features (panel/features.py: price, news, earnings)
  network   2-layer GRU (d=64, dropout 0.1) on the sequence, concatenated with a 32-unit MLP of the static
            features, then a linear head (1 output for risk, 2 for the two return labels). About 40k parameters.
  losses    QLIKE for risk; minus the mean within-week Pearson correlation for returns.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import Panel
from .features import week_features
from .targets import return_targets, targets

WINDOW = 60


class Forecaster(nn.Module):
    def __init__(self, n_seq: int, n_static: int, d: int = 64, dropout: float = 0.1, n_out: int = 1):
        super().__init__()
        self.init_kwargs = dict(n_seq=n_seq, n_static=n_static, d=d, dropout=dropout, n_out=n_out)
        self.gru = nn.GRU(n_seq, d, num_layers=2, batch_first=True, dropout=dropout)
        self.static = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(d + 32, n_out)

    def forward(self, seq, static):
        """(B,) for one output, (B, n_out) otherwise."""
        _, h = self.gru(seq)
        out = self.head(torch.cat([h[-1], self.static(static)], -1))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


class WeekTensors:
    """Daily sequence inputs for the tickers that ever enter the universe, and per-week static features and
    targets; batches are whole weeks."""

    def __init__(self, P: Panel, use_news: bool, use_earnings: bool, device):
        self.P, self.device = P, device
        self.cols = np.unique(P.univ)
        pos = np.full(len(P.tickers), -1)
        pos[self.cols] = np.arange(len(self.cols))
        self.univ_local = pos[P.univ]                                     # (W, N) column in the daily arrays
        r = np.clip(P.ret[:, self.cols], -0.3, 0.3)
        dv = P.logdv[:, self.cols]
        feats = [r, r - np.clip(P.spy_ret, -0.3, 0.3)[:, None], P.logrange[:, self.cols],
                 np.nan_to_num(dv, nan=0.0), np.repeat(P.spy_ret[:, None], len(self.cols), 1),
                 P.valid[:, self.cols]]
        self.dv_col = 3
        if use_news:
            feats += [P.extra["news_sent"][:, self.cols], P.extra["news_lcount"][:, self.cols],
                      P.extra["news_has"][:, self.cols]]
        self.daily = torch.from_numpy(np.stack(feats, -1).astype(np.float32))          # (D, T', F)
        self.n_seq = self.daily.shape[-1]
        self.static, self.rv, self.ret, ends = [], [], [], []
        for w in range(P.n_weeks):
            z, _ = week_features(P, w, use_news, use_earnings)
            y, e = return_targets(P, w)
            self.static.append(z)
            self.rv.append(targets(P, w)[0])
            self.ret.append(np.nan_to_num(y, nan=0.0))
            ends.append(e)
        self.static = torch.from_numpy(np.stack(self.static))
        self.rv = torch.from_numpy(np.stack(self.rv))
        self.ret = torch.from_numpy(np.stack(self.ret))                               # (W, 2, N)
        self.ret_end = np.stack(ends)                                                 # (W, 2) day index or -1
        self.mean = torch.zeros(self.n_seq)
        self.std = torch.ones(self.n_seq)

    def fit_scaler(self, weeks) -> None:
        """Mean / std of the sequence features over the fit weeks' windows (dollar volume after demeaning)."""
        xs = torch.cat([self._raw(w) for w in weeks[:: max(len(weeks) // 50, 1)]]).reshape(-1, self.n_seq)
        self.mean, self.std = xs.mean(0), xs.std(0) + 1e-6
        self.mean[5], self.std[5] = 0.0, 1.0                                      # valid flag: as is
        if self.n_seq > 6:
            self.mean[8], self.std[8] = 0.0, 1.0                                  # has-news flag: as is

    def _raw(self, w) -> torch.Tensor:
        t = int(self.P.dec_idx[w])
        x = self.daily[t - WINDOW + 1:t + 1][:, self.univ_local[w]].permute(1, 0, 2).clone()   # (N, 60, F)
        dv = x[..., self.dv_col]
        mask = dv != 0
        mean = (dv * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        x[..., self.dv_col] = torch.where(mask, dv - mean, torch.zeros_like(dv))
        return x

    def batch(self, weeks):
        seq = torch.cat([(self._raw(w) - self.mean) / self.std for w in weeks]).to(self.device)
        static = torch.cat([self.static[w] for w in weeks]).to(self.device)
        return seq, static, self.rv[weeks].to(self.device), self.ret[weeks].to(self.device)

    def label_ok(self, weeks, limit_day: int) -> torch.Tensor:
        """(len(weeks), 2) 1 where the return label's window ends by limit_day (and inside the panel)."""
        e = self.ret_end[np.asarray(weeks)]
        return torch.from_numpy(((e >= 0) & (e <= limit_day)).astype(np.float32)).to(self.device)


def qlike(log_s2, rv):
    return (log_s2 + rv / torch.exp(log_s2)).mean()


def neg_ic(pred, y, ok):
    """Minus the mean within-week Pearson correlation. pred, y: (weeks, N); ok: (weeks,) 1 for usable weeks."""
    p, t = pred - pred.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    ic = (p * t).sum(1) / (p.norm(dim=1) * t.norm(dim=1) + 1e-8)
    return -(ic * ok).sum() / ok.sum().clamp(min=1)
