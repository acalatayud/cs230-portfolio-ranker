"""Built-in scorers and exposure heads. Family files (families/*.py) add their own with the same decorators.

A scorer is built as SCORERS[name](cfg, info) and maps the input dict b to a correction c (B,N) to the log
weights; an exposure head is EXPOSURES[name](cfg, info) and maps b to log k (B,), the log of the multiplier on
the share in stocks. Both return zero when untrained (last layer at zero), so epoch 0 is the baseline.
Input dict b (see core.Split.batch): z (B,N,9), x (B,N) baseline weights, h (B,N) holdings, g (B,) standardized
log gamma, gamma (B,), gi (B,) investor index, ms (B,13) market state, bg (B,6) baseline diagnostics for this
investor, fc (B,N,2), news (B,N,3), week (B,), and if the configuration lists them in "needs": emb (B,N,128),
seq (B,N,60,9).
"""
import torch
import torch.nn as nn

import ranker as R
from core import EXPOSURES, INFO, SCORERS, register, state_dim, state_tensor, stock_dim, stock_tensor

ACT = dict(relu=nn.ReLU, tanh=nn.Tanh, gelu=nn.GELU, leaky=nn.LeakyReLU, elu=nn.ELU, silu=nn.SiLU)


class Legacy(nn.Module):
    """ranker.py's scorers (linear, mlp, resmlp), built by ranker.scorer: same layers, same init."""

    def __init__(self, cfg, info):
        super().__init__()
        self.f = R.scorer(cfg['name'], cfg.get('width', 64), cfg.get('depth', 2), cfg.get('dropout', 0.0))
        head = self.f[-1]
        nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)

    def forward(self, b):
        return self.f(stock_tensor(b, ['z', 'lx', 'h', 'g'])).squeeze(-1)


for _name in ('linear', 'mlp', 'resmlp'):
    register(SCORERS, _name)(Legacy)


class StockBatchNorm(nn.Module):
    """Batch normalization of per-stock features (B,N,d): statistics over every stock of the batch."""

    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, v):
        return self.bn(v.reshape(-1, v.shape[-1])).reshape(v.shape)


@register(SCORERS, 'mlpx')
class MLPX(nn.Module):
    """MLP on any per-stock inputs. cfg: inputs (column specs of core.stock_tensor; default the legacy 12),
    width, depth (0 = linear), act, norm (none | layer | batch: batch normalization over all stocks of the batch),
    dropout, in_dropout (drops whole input columns), residual (skip connections between equal-width layers),
    init (default: PyTorch's | he | xavier | small: normal with sd 0.01) for the hidden layers; the last layer
    is always zero."""

    def __init__(self, cfg, info):
        super().__init__()
        self.cols = cfg.get('inputs', ['z', 'lx', 'h', 'g'])
        d, depth, n_in = cfg.get('width', 16), cfg.get('depth', 1), stock_dim(self.cols)
        self.residual, self.in_drop = cfg.get('residual', False), nn.Dropout1d(cfg.get('in_dropout', 0.0))
        self.blocks = nn.ModuleList()
        for k in range(depth):
            layers = [nn.Linear(n_in if k == 0 else d, d)]
            if cfg.get('norm', 'none') == 'layer':
                layers.append(nn.LayerNorm(d))
            elif cfg.get('norm', 'none') == 'batch':
                layers.append(StockBatchNorm(d))
            init = cfg.get('init', 'default')
            if init == 'he':
                nn.init.kaiming_normal_(layers[0].weight, nonlinearity='relu'), nn.init.zeros_(layers[0].bias)
            elif init == 'xavier':
                nn.init.xavier_uniform_(layers[0].weight), nn.init.zeros_(layers[0].bias)
            elif init == 'small':
                nn.init.normal_(layers[0].weight, std=0.01), nn.init.zeros_(layers[0].bias)
            layers.append(ACT[cfg.get('act', 'relu')]())
            if cfg.get('dropout', 0.0):
                layers.append(nn.Dropout(cfg['dropout']))
            self.blocks.append(nn.Sequential(*layers))
        self.head = nn.Linear(d if depth else n_in, 1)
        nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)

    def forward(self, b):
        v = stock_tensor(b, self.cols)
        if self.in_drop.p:
            B_, N, F = v.shape
            v = self.in_drop(v.reshape(B_ * N, F, 1)).reshape(B_, N, F)
        for k, blk in enumerate(self.blocks):
            v = v + blk(v) if self.residual and k > 0 else blk(v)
        return self.head(v).squeeze(-1)


@register(EXPOSURES, 'goal')
class GoalExposure(nn.Module):
    """ranker.py --cash goal: log k = a - b (g - g_min), b >= 0. Two numbers."""

    def __init__(self, cfg, info):
        super().__init__()
        self.ea, self.eb = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))

    def forward(self, b):
        return self.ea - self.eb * (b['g'] - INFO['gmin'])

    def project(self):
        with torch.no_grad():
            self.ea.clamp_(*R.A_RANGE), self.eb.clamp_(*R.B_RANGE)


@register(EXPOSURES, 'free')
class FreeExposure(nn.Module):
    """One free log multiplier per investor (4 numbers, no monotonicity)."""

    def __init__(self, cfg, info):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(len(info['gammas'])))

    def forward(self, b):
        return self.a[b['gi']]


@register(EXPOSURES, 'state')
class StateExposure(nn.Module):
    """log k = a - b (g - g_min) + S tanh(delta / S): the goal rule plus a bounded reaction to the state.
    delta is linear in the state features (cfg feats, specs of core.state_tensor, e.g. ['bg:miss13']), with a
    slope that may depend on the investor (gamma_inter: delta = sum_j (c_j + d_j (g - g_min)) f_j), or an MLP on
    [features, g] if hidden > 0. S = cfg bound (1.0). The features arrive clipped at +-mclip training sd, and the
    tanh bounds the reaction, so the head cannot extrapolate. goal = False drops the a, b part.
    pivot = True pins the least cautious investor to the baseline: a = 0 and c = 0, so log k is proportional to
    g - g_min. That investor is fully invested on almost every training week, so its multiplier is not identified
    by training and otherwise drifts to the ceiling; in 2008 that pushed it back into stocks the baseline had sold.
    pivot = 'quad' adds a term -q (g - g_min)^2 to the goal part (three numbers through the pivot instead of the
    two-number line), so the most cautious investor can be cut without cutting the middle ones as much."""

    def __init__(self, cfg, info):
        super().__init__()
        self.feats, self.S, self.goal = cfg.get('feats', ['bg:miss13']), cfg.get('bound', 1.0), cfg.get('goal', True)
        self.inter, hidden, F = cfg.get('gamma_inter', True), cfg.get('hidden', 0), state_dim(cfg.get('feats', ['bg:miss13']))
        self.pivot = cfg.get('pivot', False)
        self.ea, self.eb = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        if self.pivot == 'quad':
            self.eq = nn.Parameter(torch.zeros(()))
        if hidden:
            self.net = nn.Sequential(nn.Linear(F + 1, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        else:
            self.net = None
            self.c, self.d = nn.Parameter(torch.zeros(F)), nn.Parameter(torch.zeros(F))

    def forward(self, b):
        f, dg = state_tensor(b, self.feats), b['g'] - INFO['gmin']
        if self.net is not None:
            delta = self.net(torch.cat([f, b['g'][:, None]], 1)).squeeze(-1)
        else:
            delta = (f * ((0 if self.pivot else self.c) + (self.d * dg[:, None] if self.inter else 0))).sum(1)
        out = self.S * torch.tanh(delta / self.S) if self.S else delta
        if self.pivot == 'quad':
            out = out - self.eq * dg ** 2
        return out + ((0 if self.pivot else self.ea) - self.eb * dg if self.goal else 0)

    def project(self):
        with torch.no_grad():
            self.ea.clamp_(*R.A_RANGE), self.eb.clamp_(*R.B_RANGE)
