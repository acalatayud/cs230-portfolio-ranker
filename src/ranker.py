"""Goal-conditioned ranker: a learned correction to the plug-in portfolio that cannot leave the feasible set.

For week t and investor (gamma, cost) with holdings h, the plug-in QP (equal expected returns; Ledoit-Wolf Sigma,
optionally rescaled to forecast vols) gives base stock weights x (N,) and cash x_c = 1 - sum x. The ranker
rescores the stocks,
    s_i = log(x_i + eps) + squash(f_theta([z_i, log(x_i + eps), 10 h_i, g])),      squash(v) = B tanh(v / B),
so no weight moves by more than a factor e^B against the others (B = --bound; 0 = unbounded), and returns stock
weights w (cash = 1 - sum w):
    --cash base      w = (sum x) softmax(s): the ranker changes the stock mix, the share in stocks stays the base's
    --cash goal      as base, then the share in stocks is multiplied by k(gamma) = exp(a - b (g - g_min)), b >= 0:
                     two learned numbers; a more cautious investor never gets a larger multiplier, k is cut to
                     [0.05, 1.5] and the portfolio is at most fully invested. a and b are trained by the same
                     mini-batch steps as the rest, with learning rate --expo_lr times --lr (--expo_fit sgd), or
                     solved after every epoch on all (investor, week) pairs of the fitted weeks at once by
                     bounded L-BFGS (--expo_fit exact: deterministic, the optimum of the training objective).
                     <name>_exposure.csv has the multipliers with a block-bootstrap interval over the training
                     weeks (--boot)
    --cash learned   softmax over stocks and cash with s_c = log(x_c + eps) + squash(f_c([m, x_c, g])); the market
                     features m are clipped to +-mclip training standard deviations
    --cap hard       weights above the 10% cap are cut inside the forward pass and the excess is spread pro rata
                     over the stocks below the cap (and cash, if learned): every output satisfies the cap
    --cap soft       a penalty on weights above the cap, nothing enforced (the milestone ranker)
z_i: 9 trailing stock features (z-scored across the week's universe); m: 3 market features; g: standardized
log(gamma). f_theta (--arch, --width, --depth) is a linear map, a ReLU MLP (default: 2 hidden layers of 64) or a
residual MLP (--arch none: no correction to the stock mix), with optional --dropout after every hidden
activation. f_c is a 2-layer MLP. Their last layer starts at
zero, so the untrained ranker returns the plug-in portfolio. Loss: minus the realized weekly utility of w
(buy-and-hold over the 5 days, as in common.backtest), gamma sampled from the grid, holdings = the base
portfolio's own holdings.
--kappa > 0 makes the four investors loss-averse: their score is U - kappa * (sum of the week's daily losses),
in training and in every reported CE. The plug-in base ignores kappa, so it is no longer the optimal rule.

Splits: a random --train_dev share of the training weeks is held out (train-dev: same period as training, never
trained on). After every epoch the ranker and the base are scored by the same function on train, train-dev, dev
and val; early stopping on dev CE, with epoch 0 (the base itself) a candidate (--select train_dev stops on the
held-out training weeks instead, which leaves dev untouched; --select last keeps the last epoch). The kept model
is then backtested on its own holdings on dev and val, next to the base.

Outputs (name = ranker_v1[_sigma_<enc>] or --name), in data/processed/results/:
    curves/<name>.csv, .png     per-epoch loss and its parts on the four splits (curves.py)
    <name>_splits.csv           error analysis: CE minus base by split and investor, on base and on own holdings
    <name>_worst_weeks.csv      the weeks where the ranker lost most to the base (own holdings)
    <name>_val.parquet, <name>_val_summary.csv, <name>_closed_loop.parquet      weekly backtest rows
--milestone reproduces the milestone rankers (ranker_v0 / ranker_sigma_<enc>): soft cap, unbounded, learned cash,
no clipping, no train-dev weeks, epoch 0 not a candidate, cap not enforced in the backtest.
"""
import argparse
import copy
import inspect
import os
import sys
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import baselines as B
import common as C
import curves as CV

EPS = 1e-6
K, KM = 9, 3
OUT = 'data/processed/results'
TD_SEED = 230                    # which training weeks are train-dev: fixed, the same for every run
PARTS = ('ret', 'pen', 'cost')   # U = ret - pen - cost; pen = variance penalty (+ loss penalty if kappa > 0)
PC = 5200.0                      # weekly utility -> % per year
K_RANGE = (0.05, 1.5)            # --cash goal: range of the multiplier on the share in stocks
A_RANGE, B_RANGE = (float(np.log(0.25)), float(np.log(10.0))), (0.0, 2.0)   # of a and b in k = exp(a - b (g - g_min))


def gstd(gamma):
    return (np.log(gamma) - np.log(C.GAMMAS).mean()) / np.log(C.GAMMAS).std()


def stock_features(P, w):
    t, idx = P.dec_idx[w], P.univ[w]
    r = P.ret[t - 251:t + 1][:, idx]
    spy = P.spy_ret[t - 59:t + 1]
    lg = np.log1p(r)
    r60, r20 = r[-60:], r[-20:]
    beta = ((r60 - r60.mean(0)) * (spy - spy.mean())[:, None]).mean(0) / (spy.var() + 1e-12)
    dv = np.nanmedian(P.logdv[t - 59:t + 1][:, idx], 0)
    f = np.stack([r20.std(0), r60.std(0), lg[-5:].sum(0), lg[-20:].sum(0), lg[-60:].sum(0), lg[:-21].sum(0),
                  beta, r20.max(0), np.nan_to_num(dv, nan=np.nanmedian(dv))], 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-8)
    return np.clip(f, -4, 4).astype(np.float32)


def market_features(P, w):
    t, idx = P.dec_idx[w], P.univ[w]
    spy = P.spy_ret[t - 19:t + 1]
    return np.array([spy.std() * np.sqrt(252), np.log1p(spy).sum(), P.ret[t - 59:t + 1][:, idx].std(0).mean()],
                    np.float32)


def cap_fill(w, cap=C.MAX_W, to_cash=False, iters=30):
    """Cut stock weights w (B,N) at cap and spread the excess pro rata over the stocks below the cap
    (and over cash = 1 - sum w if to_cash). The total in stocks is kept unless every held stock is at the cap."""
    for _ in range(iters):
        ex = torch.relu(w - cap).sum(1, keepdim=True)
        if float(ex.detach().max()) < 1e-9:
            break
        w = w.clamp(max=cap)
        free = w * (w < cap - 1e-9)
        room = free.sum(1, keepdim=True)
        if to_cash:
            room = room + (1 - w.sum(1, keepdim=True) - ex).clamp(min=0)
        w = w + ex * free / room.clamp(min=1e-12)
    return w.clamp(max=cap)


class ResBlock(nn.Module):
    def __init__(self, d, dropout=0.0):
        super().__init__()
        self.norm, self.a, self.b, self.drop = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d), nn.Dropout(dropout)

    def forward(self, h):
        return h + self.b(self.drop(torch.relu(self.a(self.norm(h)))))


def scorer(arch, d, depth, dropout=0.0):
    """f_theta: K + 3 inputs per stock -> one score correction.
    linear: no hidden layer; mlp: depth hidden layers of d units; resmlp: depth residual blocks of d units."""
    if arch == 'none':
        return None
    if arch == 'linear':
        return nn.Sequential(nn.Linear(K + 3, 1))
    drop = [nn.Dropout(dropout)] if dropout else []
    if arch == 'resmlp':
        return nn.Sequential(nn.Linear(K + 3, d), *[ResBlock(d, dropout) for _ in range(depth)], nn.LayerNorm(d),
                             nn.ReLU(), nn.Linear(d, 1))
    layers = [nn.Linear(K + 3, d), nn.ReLU()] + drop
    for _ in range(depth - 1):
        layers += [nn.Linear(d, d), nn.ReLU()] + drop
    return nn.Sequential(*layers, nn.Linear(d, 1))


class Ranker(nn.Module):
    def __init__(self, d=64, bound=1.0, cash='base', cap='hard', mclip=3.0, arch='mlp', depth=2, dropout=0.0):
        super().__init__()
        self.bound, self.cash, self.cap, self.mclip = bound, cash, cap, mclip
        self.f = scorer(arch, d, depth, dropout)
        heads = [] if self.f is None else [self.f[-1]]
        if cash == 'goal':
            self.ea, self.eb = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        if cash == 'learned':
            self.fc = nn.Sequential(nn.Linear(KM + 2, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
            heads.append(self.fc[-1])
        for head in heads:
            nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)

    def squash(self, v):
        return self.bound * torch.tanh(v / self.bound) if self.bound else v

    def k(self, g):
        """Multiplier on the share in stocks for standardized log gamma g; never larger for a more cautious investor."""
        return torch.exp(self.ea - self.eb * (g - gstd(min(C.GAMMAS)))).clamp(*K_RANGE)   # b >= 0 by project()

    def project(self):
        """After every optimizer step: keep the exposure rule bounded and monotone (b >= 0)."""
        if self.cash == 'goal':
            with torch.no_grad():
                self.ea.clamp_(*A_RANGE)
                self.eb.clamp_(*B_RANGE)

    def forward(self, z, m, x, h, g):
        """z (B,N,K), m (B,KM), x (B,N) base weights, h (B,N) holdings, g (B,) standardized log gamma."""
        return self.finish(self.mix(z, m, x, h, g), g)

    def finish(self, w, g):
        """The exposure rule (--cash goal) and the cap, applied to the stock weights of mix()."""
        if self.cash == 'goal':
            w = w * torch.minimum(self.k(g)[:, None], 1 / w.sum(1, keepdim=True).clamp(min=1e-9))
        return cap_fill(w, to_cash=self.cash == 'learned') if self.cap == 'hard' else w

    def mix(self, z, m, x, h, g):
        """Stock weights before the exposure rule and the cap."""
        B_, N = x.shape
        lx = torch.log(x + EPS)
        gi = g[:, None, None].expand(B_, N, 1)
        s = lx
        if self.f is not None:
            s = lx + self.squash(self.f(torch.cat([z, lx[..., None] / 10, 10 * h[..., None], gi], -1)).squeeze(-1))
        if self.cash in ('base', 'goal'):
            return x.sum(1, keepdim=True) * torch.softmax(s, 1)
        else:
            xc = (1 - x.sum(1)).clamp(min=0)
            if self.mclip:
                m = m.clamp(-self.mclip, self.mclip)
            sc = torch.log(xc + EPS) + self.squash(self.fc(torch.cat([m, xc[:, None], g[:, None]], -1)).squeeze(-1))
            return torch.softmax(torch.cat([s, sc[:, None]], 1), 1)[:, :N]


def parts(ws, h, r, rf, gamma, cost=C.COST, kappa=0.0):
    """Differentiable common.hold_week + utility, in its three parts (U = ret - pen - cost).
    ws, h (B,N); r (B,H,N); rf (B,H); gamma (B,). kappa > 0 adds kappa * (sum of daily losses) to pen."""
    v = ws[:, None, :] * torch.cumprod(1 + r, 1)
    cash = (1 - ws.sum(1))[:, None] * torch.cumprod(1 + rf, 1)
    tot = v.sum(2) + cash
    R = tot / torch.cat([torch.ones_like(tot[:, :1]), tot[:, :-1]], 1) - 1
    pen = gamma / 2 * (R ** 2).sum(1)
    if kappa:
        pen = pen + kappa * torch.relu(-R).sum(1)
    return R.sum(1), pen, cost * (ws - h).abs().sum(1)


def utility(ws, h, r, rf, gamma, cost=C.COST, kappa=0.0):
    ret, pen, tc = parts(ws, h, r, rf, gamma, cost, kappa)
    return ret - pen - tc


class WeekData:
    """One split's weeks: features, next-week returns, and the base portfolio x and its holdings h per gamma."""

    def __init__(self, P, split, dev, base_path):
        base = np.load(base_path)
        to = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.dev = dev
        self.weeks = base[f'{split}_g{C.GAMMAS[0]}_weeks']
        self.z = to(np.stack([stock_features(P, w) for w in self.weeks]))
        self.m_raw = np.stack([market_features(P, w) for w in self.weeks])
        fw = [P.fwd(w) for w in self.weeks]
        self.r, self.rf = to(np.stack([f[0] for f in fw])), to(np.stack([f[1] for f in fw]))
        self.x = to(np.stack([base[f'{split}_g{g}_x'] for g in C.GAMMAS]))      # (G,W,N)
        self.h = to(np.stack([base[f'{split}_g{g}_h'] for g in C.GAMMAS]))

    def take(self, idx):
        d, i = copy.copy(self), torch.as_tensor(idx, device=self.dev)
        d.weeks, d.m_raw = self.weeks[idx], self.m_raw[idx]
        d.z, d.r, d.rf, d.x, d.h = self.z[i], self.r[i], self.rf[i], self.x[:, i], self.h[:, i]
        return d

    def set_m(self, mstats):
        self.m = torch.tensor((self.m_raw - mstats[0]) / mstats[1], dtype=torch.float32, device=self.dev)


def load_data(P, a, dev):
    """{split: WeekData} with train cut into train (fitted) and train_dev, and the market-feature statistics
    of the fitted weeks."""
    full = WeekData(P, 'train', dev, a.base)
    n = len(full.weeks)
    td = np.sort(np.random.default_rng(TD_SEED).choice(n, int(round(a.train_dev * n)), replace=False))
    data = {'train': full.take(np.setdiff1d(np.arange(n), td))}
    if len(td):
        data['train_dev'] = full.take(td)
    data['dev'], data['val'] = WeekData(P, 'dev', dev, a.base), WeekData(P, 'val', dev, a.base)
    m = data['train'].m_raw
    mstats = (m.mean(0), m.std(0) + 1e-8)
    for d in data.values():
        d.set_m(mstats)
    return data, mstats


@torch.no_grad()
def split_eval(model, d, kappa=0.0):
    """Ranker (_r) and base (_b) on every (gamma, week) of d, with the base's holdings as in training.
    Returns {key: (G,W) array}: U, ret, pen, cost, inv (share in stocks), and the ranker's maxw, turn, moved."""
    out = defaultdict(list)
    for gi, gamma in enumerate(C.GAMMAS):
        x, h = d.x[gi], d.h[gi]
        full = lambda v: torch.full((x.shape[0],), float(v), device=d.dev)
        w = model(d.z, d.m, x, h, full(gstd(gamma)))
        for tag, ww in (('r', w), ('b', x)):
            p = parts(ww, h, d.r, d.rf, full(gamma), kappa=kappa)
            for k, v in zip(PARTS, p):
                out[f'{k}_{tag}'].append(v)
            out[f'U_{tag}'].append(p[0] - p[1] - p[2])
            out[f'inv_{tag}'].append(ww.sum(1))
        out['maxw'].append(w.max(1)[0])
        out['turn'].append((w - h).abs().sum(1))
        out['moved'].append(0.5 * ((w - x).abs().sum(1) + (w.sum(1) - x.sum(1)).abs()))
    return {k: torch.stack(v).cpu().numpy() for k, v in out.items()}


def curve_row(e):
    """One row of the learning curves from split_eval output: loss (= -CE, %/yr, mean over investors) and parts."""
    row = dict(loss=-PC * e['U_r'].mean(), loss_base=-PC * e['U_b'].mean(), dCE=PC * (e['U_r'] - e['U_b']).mean())
    for gi, g in enumerate(C.GAMMAS):
        row[f'dCE_g{g}'] = PC * (e['U_r'][gi] - e['U_b'][gi]).mean()
    for k in PARTS:
        row[f'd_{k}'] = PC * (e[f'{k}_r'] - e[f'{k}_b']).mean()
    row.update(maxw=e['maxw'].mean(), maxw_max=e['maxw'].max(), d_invested=(e['inv_r'] - e['inv_b']).mean(),
               turnover=e['turn'].mean(), moved=e['moved'].mean())
    return {k: float(v) for k, v in row.items()}


def fit_exposure(model, d, kappa=0.0, wi=None):
    """Solve the two exposure numbers on every (investor, week) pair of d at once (weeks wi: all by default),
    for the model's current stock mix: bounded L-BFGS on minus the mean utility, in double precision.
    Deterministic, so the multipliers do not depend on a seed or on the epoch that early stopping keeps."""
    from scipy.optimize import minimize
    wi = torch.arange(len(d.weeks), device=d.dev) if wi is None else wi
    gi = torch.arange(len(C.GAMMAS), device=d.dev).repeat_interleave(len(wi))
    ww = wi.repeat(len(C.GAMMAS))
    gam = torch.tensor(C.GAMMAS, dtype=torch.float64, device=d.dev)[gi]
    gs = torch.tensor([gstd(g) for g in C.GAMMAS], dtype=torch.float32, device=d.dev)[gi]
    with torch.no_grad():
        w0 = model.mix(d.z[ww], d.m[ww], d.x[gi, ww], d.h[gi, ww], gs).double()
    h, r, rf, gs = d.h[gi, ww].double(), d.r[ww].double(), d.rf[ww].double(), gs.double()

    def f(p):
        with torch.no_grad():
            model.ea.fill_(float(p[0])), model.eb.fill_(float(p[1]))
        loss = -100 * utility(model.finish(w0, gs), h, r, rf, gam, kappa=kappa).mean()
        ga, gb = torch.autograd.grad(loss, [model.ea, model.eb])
        return float(loss), np.array([float(ga), float(gb)])

    res = minimize(f, [model.ea.item(), model.eb.item()], jac=True, method='L-BFGS-B', bounds=[A_RANGE, B_RANGE])
    with torch.no_grad():
        model.ea.fill_(float(res.x[0])), model.eb.fill_(float(res.x[1]))


@torch.no_grad()
def multipliers(model, dev):
    return [float(model.k(torch.tensor(gstd(g), device=dev))) for g in C.GAMMAS]


def exposure_interval(model, d, kappa, reps, block=4, seed=0):
    """How well the training weeks pin the multipliers down: refit the exposure numbers on reps block-bootstrap
    samples of the fitted weeks (stock mix fixed) and return the 2.5% and 97.5% quantiles per investor."""
    a0, b0 = model.ea.item(), model.eb.item()
    rng, n, ks = np.random.default_rng(seed), len(d.weeks), []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        with torch.no_grad():
            model.ea.fill_(a0), model.eb.fill_(b0)             # every refit starts from the fitted rule
        fit_exposure(model, d, kappa, torch.as_tensor(idx, device=d.dev))
        ks.append(multipliers(model, d.dev))
    with torch.no_grad():
        model.ea.fill_(a0), model.eb.fill_(b0)
    return np.quantile(ks, 0.025, 0), np.quantile(ks, 0.975, 0)


def known_args(saved):
    """The constructor arguments of a saved ranker that Ranker takes (a checkpoint may carry others)."""
    keep = inspect.signature(Ranker.__init__).parameters
    return {k: v for k, v in saved.items() if k in keep}


def arch(a):
    return dict(d=a.width, bound=a.bound, cash=a.cash, cap=a.cap, mclip=a.mclip, arch=a.arch, depth=a.depth,
                dropout=a.dropout)


def train(a, data, seed, dev):
    """Returns the kept model, its per-epoch curve rows and a short log."""
    torch.manual_seed(seed), np.random.seed(seed)
    model = Ranker(**arch(a)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    net = [p for n, p in model.named_parameters() if n not in ('ea', 'eb')]
    expo = [p for n, p in model.named_parameters() if n in ('ea', 'eb')] if a.expo_fit == 'sgd' else []
    groups = ([dict(params=net)] if net else []) + ([dict(params=expo, lr=a.expo_lr * a.lr, weight_decay=0.0)]
                                                    if expo else [])
    opt = torch.optim.Adam(groups, lr=a.lr, weight_decay=a.wd) if groups else None
    tr = data['train']
    steps = a.epochs * -(-len(tr.weeks) * len(C.GAMMAS) // a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if opt and a.lr_decay == 'cosine' else None
    G = torch.tensor(C.GAMMAS, dtype=torch.float32, device=dev)
    Gs = torch.tensor([gstd(g) for g in C.GAMMAS], dtype=torch.float32, device=dev)
    nW, nG = len(tr.weeks), len(C.GAMMAS)

    def score(ep, batch_loss=np.nan):
        model.eval()
        mult = dict(zip([f'mult_g{g}' for g in C.GAMMAS], multipliers(model, dev))) if a.cash == 'goal' else {}
        rows = [dict(seed=seed, epoch=ep, split=s, params=n_params,
                     batch_loss=batch_loss if s == 'train' else np.nan,
                     **curve_row(split_eval(model, d, a.kappa)), **mult) for s, d in data.items()]
        model.train()
        return rows, {r['split']: -r['loss'] / 100 for r in rows}                       # CE per split, as a fraction

    snap = lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}
    pick = lambda ce, ep: ep if a.select == 'last' else ce[a.select]                    # what early stopping maximizes
    rows, ce = score(0)
    hist = [round(ce['dev'], 5)]
    best, best_ep, best_state, bad = (-np.inf, None, None, 0) if a.milestone else (pick(ce, 0), 0, snap(), 0)
    for ep in range(1, (a.epochs if opt else 1) + 1):          # nothing to step: one exact solve of the exposure rule
        perm, tot = np.random.permutation(nW * nG), 0.0
        for k in range(0, len(perm) if opt else 0, a.bs):
            p = perm[k:k + a.bs]
            gi, wi = torch.tensor(p // nW, device=dev), torch.tensor(p % nW, device=dev)
            ws = model(tr.z[wi], tr.m[wi], tr.x[gi, wi], tr.h[gi, wi], Gs[gi])
            u = utility(ws, tr.h[gi, wi], tr.r[wi], tr.rf[wi], G[gi], kappa=a.kappa)
            loss = -100 * u.mean()
            if a.cap == 'soft':
                loss = loss + a.cap_pen * torch.relu(ws - C.MAX_W).pow(2).sum(1).mean()
            opt.zero_grad(), loss.backward(), opt.step()
            if sched:
                sched.step()
            model.project()
            tot += float(u.detach().sum())
        if a.cash == 'goal' and a.expo_fit == 'exact':
            fit_exposure(model, tr, a.kappa)
        r, ce = score(ep, -PC * tot / len(perm) if opt else np.nan)
        rows += r
        hist.append(round(ce['dev'], 5))
        if pick(ce, ep) > best + 1e-6:
            best, best_ep, best_state, bad = pick(ce, ep), ep, snap(), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    for r in rows:
        r['kept'] = r['epoch'] == best_ep                    # the epoch whose weights are saved
    log = dict(seed=seed, params=n_params, epochs=len(hist) - 1, best_epoch=best_ep, dev_CE_hist=hist)
    if a.cash == 'goal':
        log['stock_share_multiplier'] = dict(zip(C.GAMMAS, np.round(multipliers(model, dev), 3).tolist()))
    return model, rows, log


def closed_loop(job):
    """One backtest on own holdings, in a worker process: the base portfolio (seed None) or a saved ranker."""
    name, base_name, sigma_enc, split, gamma, seed = job
    torch.set_num_threads(1)
    P = C.load_panel()
    mu = B.train_moments(P)['mu_stock']
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    weeks = P.weeks(split)
    row = {w: k for k, w in enumerate(weeks)}
    if sigma_enc:
        from plugin import forecasts
        sig = forecasts(sigma_enc, split)[1]

    def base(w, h, g, c):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]] if sigma_enc else None)
        return qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())

    if seed is None:
        df = C.backtest(P, weeks, base, gamma, name=base_name)
    else:
        ck = torch.load(f'data/processed/models/{name}_s{seed}.pt', map_location='cpu', weights_only=False)
        model = Ranker(**known_args(ck['arch']))
        model.load_state_dict(ck['state'])
        model.eval()
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

        @torch.no_grad()
        def pol(w, h, g, c):
            m = (market_features(P, w) - ck['mstats'][0]) / ck['mstats'][1]
            return model(t(stock_features(P, w)), t(m), t(base(w, h, g, c)), t(h), t(gstd(gamma)))[0].numpy()
        df = C.backtest(P, weeks, pol, gamma, name=f'{name}_s{seed}',
                        cap=C.MAX_W if ck['arch']['cap'] == 'hard' else None)
    df['split'], df['seed'] = split, -1 if seed is None else seed
    return df


def run_backtests(name, base_name, sigma_enc, seeds):
    jobs = [(name, base_name, sigma_enc, s, g, seed) for s in ('dev', 'val') for g in C.GAMMAS
            for seed in [None] + seeds]
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'                                  # workers are single-threaded; the pool is the parallelism
    with get_context('spawn').Pool(min(len(jobs), 10)) as p:
        return pd.concat(p.map(closed_loop, jobs, chunksize=1), ignore_index=True)


def error_analysis(name, base_name, final, cl, kappa=0.0):
    """CE minus base (pp/yr) by split and investor: with the base's holdings (as trained; all four splits) and on
    own holdings (the backtest; dev and val, with a paired block-bootstrap interval on the seed-mean ranker).
    Also the weeks that cost most on own holdings. final: {seed: {split: split_eval output}}; cl: backtest rows."""
    rows = []
    for split in next(iter(final.values())):
        ev = [f[split] for f in final.values()]
        for gi, g in list(enumerate(C.GAMMAS)) + [(slice(None), 'mean')]:
            d = [PC * (e['U_r'][gi] - e['U_b'][gi]).mean() for e in ev]
            mean = lambda k: float(np.mean([e[k][gi].mean() for e in ev]))
            rows.append(dict(holdings='base', split=split, gamma=g, weeks=ev[0]['U_b'].shape[1], dCE=np.mean(d),
                             seed_sd=np.std(d), CE_base=PC * mean('U_b'),
                             **{f'd_{k}': PC * (mean(f'{k}_r') - mean(f'{k}_b')) for k in PARTS},
                             max_w=mean('maxw'), turnover=mean('turn'), invested=mean('inv_r'),
                             invested_base=mean('inv_b')))
    worst = []
    if cl is not None:
        cl = cl.assign(U=cl.U - kappa * cl.dloss, pen=cl.pen + kappa * cl.dloss, cost=C.COST * cl.turnover,
                       ret=cl.U + cl.pen + C.COST * cl.turnover)                # the investor's score, loss-averse or not
        cols = ['U', 'ret', 'pen', 'cost', 'turnover', 'invested', 'max_w']
        rk, bs = cl[cl.strategy != base_name], cl[cl.strategy == base_name]
        avg = rk.groupby(['split', 'gamma', 'week', 'date'], as_index=False)[cols].mean()
        m = avg.merge(bs[['split', 'gamma', 'week'] + cols], on=['split', 'gamma', 'week'], suffixes=('', '_base'))
        for split, ms in m.groupby('split', sort=False):
            for g, d in list(ms.groupby('gamma')) + [('mean', ms)]:
                d = d.sort_values(['gamma', 'week'])
                if g == 'mean':
                    lo = hi = np.nan
                else:
                    _, lo, hi = C.block_bootstrap_diff(d.U.to_numpy(), d.U_base.to_numpy())
                sd = np.std([PC * (x.U.mean() - d.U_base.mean()) for _, x in
                             rk[(rk.split == split) & rk.gamma.isin(d.gamma.unique())].groupby('seed')])
                rows.append(dict(holdings='own', split=split, gamma=g, weeks=d.week.nunique(),
                                 dCE=PC * (d.U - d.U_base).mean(), seed_sd=sd, lo=100 * lo, hi=100 * hi,
                                 CE_base=PC * d.U_base.mean(),
                                 **{f'd_{k}': PC * (d[k] - d[f'{k}_base']).mean() for k in PARTS},
                                 max_w=d.max_w.mean(), turnover=d.turnover.mean(), invested=d.invested.mean(),
                                 invested_base=d.invested_base.mean()))
            w = ms.assign(dU=100 * (ms.U - ms.U_base), U=100 * ms.U, U_base=100 * ms.U_base).nsmallest(10, 'dU')
            worst.append(w[['split', 'date', 'gamma', 'dU', 'U', 'U_base', 'invested', 'invested_base', 'max_w',
                            'turnover']])
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/{name}_splits.csv', index=False)
    show = tab.assign(gamma=tab.gamma.astype(str)).pivot(index=['holdings', 'split'], columns='gamma', values='dCE')
    show = show.reindex(index=pd.MultiIndex.from_frame(tab[['holdings', 'split']].drop_duplicates()),
                        columns=[str(g) for g in C.GAMMAS] + ['mean'])
    print(f'\n{name}: CE minus {base_name}, pp/yr, mean of seeds (holdings = base: as trained; own: backtest)',
          file=sys.stderr)
    print(show.round(1).to_string(), file=sys.stderr)
    if worst:
        worst = pd.concat(worst, ignore_index=True)
        worst.to_csv(f'{OUT}/{name}_worst_weeks.csv', index=False)
        print('\nweeks that cost most against the base on own holdings (U in % of wealth, mean of seeds)',
              file=sys.stderr)
        top = worst.groupby('split', sort=False).head(5)
        print(top.assign(date=top.date.dt.strftime('%Y-%m-%d')).round(3).to_string(index=False), file=sys.stderr)
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--sigma', default='', help='use the sigma-only plug-in base built with this encoder')
    ap.add_argument('--name', default='')
    ap.add_argument('--cap', default='hard', choices=['hard', 'soft'])
    ap.add_argument('--bound', type=float, default=1.0, help='largest correction to a log weight; 0 = unbounded')
    ap.add_argument('--cash', default='base', choices=['base', 'goal', 'learned'])
    ap.add_argument('--kappa', type=float, default=0.0, help='loss aversion: score = U - kappa * sum of daily losses')
    ap.add_argument('--mclip', type=float, default=3.0, help='clip standardized market features; 0 = no clipping')
    ap.add_argument('--arch', default='mlp', choices=['none', 'linear', 'mlp', 'resmlp'])
    ap.add_argument('--width', type=int, default=64, help='units per hidden layer')
    ap.add_argument('--depth', type=int, default=2, help='hidden layers (mlp) or residual blocks (resmlp)')
    ap.add_argument('--wd', type=float, default=1e-5, help='weight decay (L2 in Adam)')
    ap.add_argument('--dropout', type=float, default=0.0, help='dropout after every hidden activation')
    ap.add_argument('--train_dev', type=float, default=0.1, help='share of training weeks held out as train-dev')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--select', default='dev', choices=['dev', 'train_dev', 'last'],
                    help='early stopping on the CE of this split (epoch 0 included); last = keep the last epoch')
    ap.add_argument('--cap_pen', type=float, default=10.0, help='soft cap only')
    ap.add_argument('--milestone', action='store_true', help='the milestone ranker and its file names')
    ap.add_argument('--skip_backtest', action='store_true', help='curves and base-holdings analysis only')
    ap.add_argument('--boot', type=int, default=200, help='--cash goal: bootstrap samples for the multiplier interval')
    ap.add_argument('--expo_fit', default='sgd', choices=['sgd', 'exact'], help='--cash goal: how a and b are fitted')
    ap.add_argument('--expo_lr', type=float, default=1.0, help='--cash goal, sgd: learning rate of a and b, times --lr')
    ap.add_argument('--lr_decay', default='none', choices=['none', 'cosine'],
                    help='cosine: every learning rate falls to zero over --epochs')
    a = ap.parse_args()
    if a.milestone:
        a.cap, a.bound, a.cash, a.mclip, a.train_dev = 'soft', 0.0, 'learned', 0.0, 0.0
        a.arch, a.width, a.depth, a.wd, a.select, a.kappa, a.lr_decay = 'mlp', 64, 2, 1e-5, 'dev', 0.0, 'none'
        a.dropout = 0.0
    if a.arch == 'none' and a.cash != 'goal':
        ap.error('--arch none has nothing to learn unless --cash goal')
    sig = f'_sigma_{a.sigma}' if a.sigma else ''
    name = a.name or (('ranker' + sig if a.sigma else 'ranker_v0') if a.milestone else 'ranker_v1' + sig)
    base_name = f'plugin_{a.sigma}_risk' if a.sigma else 'plugin_const'
    a.base = f'data/processed/forecasts/plugin{sig}_base.npz' if a.sigma else 'data/processed/forecasts/plugin_const_base.npz'
    seeds = [int(s) for s in a.seeds.split(',')]
    dev = 'cuda'
    P = C.load_panel()
    data, mstats = load_data(P, a, dev)
    for path in (f'data/processed/models/{name}', f'{OUT}/{name}', f'{OUT}/curves/{name}'):
        os.makedirs(os.path.dirname(path), exist_ok=True)       # a name like ablation/mlp8 keeps a sweep together
    hist, logs, final = [], [], {}
    for seed in seeds:
        model, rows, log = train(a, data, seed, dev)
        torch.save(dict(state=model.state_dict(), mstats=mstats, arch=arch(a), kappa=a.kappa),
                   f'data/processed/models/{name}_s{seed}.pt')
        final[seed] = {s: split_eval(model, d, a.kappa) for s, d in data.items()}
        if a.cash == 'goal' and a.boot and seed == seeds[0]:
            lo, hi = exposure_interval(model, data['train'], a.kappa, a.boot)
            expo = pd.DataFrame(dict(gamma=C.GAMMAS, multiplier=multipliers(model, dev), lo=lo, hi=hi))
            expo.to_csv(f'{OUT}/{name}_exposure.csv', index=False)
            print('multiplier on the share in stocks, with a 95% block-bootstrap interval over the training weeks '
                  f'(seed {seed}):\n' + expo.round(2).to_string(index=False), file=sys.stderr)
        hist += rows
        logs.append(log)
        print(seed, 'epochs', log['epochs'], 'kept', log['best_epoch'], 'dev CE', log['dev_CE_hist'][0], '->',
              max(log['dev_CE_hist']), log.get('stock_share_multiplier', ''), file=sys.stderr)
    hist = pd.DataFrame(hist)
    hist.to_csv(f'{OUT}/curves/{name}.csv', index=False)
    net = {'linear': 'linear', 'none': 'no mix correction'}.get(a.arch, f'{a.arch} {a.depth} x {a.width}')
    if a.arch in ('mlp', 'resmlp'):
        net += (f', dropout {a.dropout:g}' if a.dropout else '') + f', weight decay {a.wd:g}'
    net += f', loss aversion {a.kappa:g}' if a.kappa else ''
    opts = f'{net}, {logs[0]["params"]:,} parameters, cap {a.cap}, bound {a.bound:g}, cash {a.cash}' + (
        f', market features clipped at {a.mclip:g}' if a.cash == 'learned' and a.mclip else '')
    CV.ranker_figure(hist, f'{OUT}/curves/{name}.png', f"{name}: ranker on {base_name}, scored with the baseline's "
                     'holdings', C.GAMMAS, C.MAX_W, subtitle=opts)

    cl, summ = None, []
    if not a.skip_backtest:
        cl = run_backtests(name, base_name, a.sigma, seeds)
        cl.to_parquet(f'{OUT}/{name}_closed_loop.parquet', index=False)
        val = cl[(cl.split == 'val') & (cl.strategy != base_name)].drop(columns=['split', 'seed'])
        if a.kappa:                      # another score than the tables of report.py: keep it out of *_val.parquet
            val = val.assign(U=val.U - a.kappa * val.dloss)
        else:
            val.to_parquet(f'{OUT}/{name}_val.parquet', index=False)
        summ = pd.DataFrame([dict(strategy=s, gamma=g, **C.summarize(d)) for (s, g), d in
                             val.groupby(['strategy', 'gamma'])])
        summ.to_csv(f'{OUT}/{name}_val_summary.csv', index=False)
        print(summ.round(4).to_string(index=False), file=sys.stderr)
        summ = summ.to_dict('records')
    tab = error_analysis(name, base_name, final, cl, a.kappa)
    C.log_run(f'{OUT}/runs.jsonl', dict(script='ranker.py', name=name, base=a.base, base_strategy=base_name,
                                         seeds=a.seeds, gammas=C.GAMMAS, cost=C.COST, eps=EPS, **arch(a),
                                         train_dev=a.train_dev, train_dev_seed=TD_SEED, epochs=a.epochs, bs=a.bs,
                                         lr=a.lr, wd=a.wd, patience=a.patience, select=a.select, kappa=a.kappa,
                                         expo_fit=a.expo_fit, expo_lr=a.expo_lr, lr_decay=a.lr_decay,
                                         milestone=a.milestone,
                                         weeks={s: len(d.weeks) for s, d in data.items()}, train=logs),
              dict(val_summary=summ, splits=tab.to_dict('records')))


if __name__ == '__main__':
    main()
