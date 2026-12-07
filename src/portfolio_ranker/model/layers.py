"""Building blocks shared by the policy networks: capped normalizations and zero initialization."""
from __future__ import annotations

import torch
from torch import nn

EPS = 1e-6


def zero_init(layer: nn.Linear, bias: float = 0.0) -> nn.Linear:
    """Zero weights and a constant bias, so an untrained head returns its neutral value."""
    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, bias)
    return layer


def cap_renorm(q: torch.Tensor, cap: float, iters: int = 20) -> torch.Tensor:
    """Scale non-negative weights to sum 1 with every weight <= cap (water-filling)."""
    q = torch.relu(q)
    q = q / q.sum(-1, keepdim=True).clamp(min=1e-12)
    for _ in range(iters):
        excess = torch.relu(q - cap).sum(-1, keepdim=True)
        if float(excess.detach().max()) < 1e-9:
            break
        q = torch.clamp(q, max=cap)
        free = (q < cap - 1e-9).to(q.dtype) * q
        q = q + excess * free / free.sum(-1, keepdim=True).clamp(min=1e-12)
    return q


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
