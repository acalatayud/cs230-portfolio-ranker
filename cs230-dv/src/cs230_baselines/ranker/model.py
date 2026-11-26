"""Goal-conditioned ranker (consistency by penalty): target t = capped softmax of
log(base) + f(stock features, holdings | goal), then a learned no-trade band around t.
Untrained, t equals the base portfolio."""
from __future__ import annotations

import torch
from torch import nn

EPS = 1e-6
GOAL_DIM = 5


def capped_softmax(scores: torch.Tensor, cap: float, iters: int = 20) -> torch.Tensor:
    """Softmax (cash last) with every stock weight <= cap; excess is water-filled."""
    p = torch.softmax(scores, dim=-1)
    stocks, cash = p[..., :-1], p[..., -1:]
    for _ in range(iters):
        excess = torch.relu(stocks - cap).sum(-1, keepdim=True)
        if float(excess.detach().max()) < 1e-9:
            break
        stocks = torch.clamp(stocks, max=cap)
        free = (stocks < cap - 1e-9).to(stocks.dtype) * stocks
        room = free.sum(-1, keepdim=True) + cash
        stocks = stocks + excess * free / room
        cash = cash + excess * cash / room
    return torch.cat([stocks, cash], dim=-1)


def _zero(layer: nn.Linear, bias: float = 0.0) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, bias)
    return layer


class GoalRanker(nn.Module):
    def __init__(self, n_stock_features: int, n_market: int, d: int = 64, heads: int = 4, band: float = 0.01,
                 dropout: float = 0.0):
        super().__init__()
        self.enc = nn.Linear(n_stock_features + 2, d)
        self.drop = nn.Dropout(dropout)
        self.film = _zero(nn.Linear(GOAL_DIM, 2 * d))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), _zero(nn.Linear(d, 1)))
        self.cash = nn.Sequential(nn.Linear(n_market + GOAL_DIM + 1 + d, d), nn.ReLU(), _zero(nn.Linear(d, 1)))
        self.band_scale = band
        self.gate = nn.Sequential(nn.Linear(n_market + GOAL_DIM + 2, d), nn.ReLU(),
                                  _zero(nn.Linear(d, 1), 0.5413))        # softplus(0.5413) = 1

    def forward(self, z, m, x, h, g, allowed, cap: float, use_gate: bool = True, max_turnover: float | None = None):
        """z (B,N,F) stock features, m (B,M) market features, x (B,N) base weights, h (B,N) holdings,
        g (B,GOAL_DIM) goal vector, allowed (B,N) bool (valid and not excluded).
        Returns (w, target, band): w (B,N) stock weights after trading (cash = 1 - sum)."""
        lx = torch.log(x + EPS)
        e = self.drop(torch.relu(self.enc(torch.cat([z, lx[..., None] / 10, 10 * h[..., None]], -1))))
        a, b = self.film(g).chunk(2, dim=-1)
        e = e * (1 + a[:, None]) + b[:, None]
        q = self.norm(e)
        att, _ = self.attn(q, q, q, key_padding_mask=~allowed, need_weights=False)
        e = e + att
        s = (lx + self.head(e).squeeze(-1)).masked_fill(~allowed, float("-inf"))
        mask = allowed[..., None].to(e.dtype)
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        xc = (1 - x.sum(1)).clamp(min=0)
        sc = torch.log(xc + EPS) + self.cash(torch.cat([m, g, xc[:, None], pooled], -1)).squeeze(-1)
        target = capped_softmax(torch.cat([s, sc[:, None]], -1), cap)[:, :-1]

        hs = h * allowed
        if use_gate:
            gin = torch.cat([m, g, (target - hs).abs().sum(1, keepdim=True), 1 - hs.sum(1, keepdim=True)], -1)
            band = self.band_scale * nn.functional.softplus(self.gate(gin))
            lo = torch.where(allowed, target - band, torch.zeros_like(target))
            hi = torch.where(allowed, target + band, torch.zeros_like(target))
            w = torch.minimum(torch.maximum(hs, lo), hi)
            w = w / torch.clamp(w.sum(1, keepdim=True), min=1.0)
        else:
            band = torch.zeros_like(xc[:, None])
            w = target
        step = w - hs
        if max_turnover is not None:
            step = step * torch.clamp(max_turnover / (step.abs().sum(1, keepdim=True) + 1e-12), max=1.0)
        w = torch.clamp(hs + step, min=0.0, max=cap)
        return w, target, band


def week_utility(w, h, r, rf, gamma, kappa, cost: float):
    """Differentiable weekly investor score (matches backtest.utility).
    w, h (B,N); r (B,H,N) daily simple returns; rf (B,H); gamma, kappa (B,).
    Returns U (B,), end-of-week weights (B,N), weekly net return (B,), turnover (B,)."""
    v = w[:, None, :] * torch.cumprod(1 + r, dim=1)
    cash = (1 - w.sum(1))[:, None] * torch.cumprod(1 + rf, dim=1)
    tot = v.sum(2) + cash
    R = tot / torch.cat([torch.ones_like(tot[:, :1]), tot[:, :-1]], dim=1) - 1
    turnover = (w - h).abs().sum(1)
    tc = cost * turnover
    U = R.sum(1) - gamma / 2 * (R ** 2).sum(1) - kappa * torch.relu(-R).sum(1) - tc
    return U, v[:, -1] / tot[:, -1:], torch.prod(1 + R, dim=1) - 1 - tc, turnover
