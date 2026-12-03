"""The shared part of the experiments: data, the portfolio wrapper, the training loop and the scoring.

A configuration (a JSON-able dict) describes one ranker:
    scorer    {name, ...}     corrects the stock mix (registry SCORERS); none: the baseline's mix
    exposure  {name, ...}     multiplies the share in stocks (registry EXPOSURES); none: the baseline's share
    bound     B               the correction to a log weight is B tanh(c / B) (1.0; 0 = unbounded)
    kappa     0 | 0.1         loss aversion of the investors (score = U - kappa * sum of daily losses)
    mclip     3.0             market-state and baseline-diagnostic inputs are clipped at +-mclip training sd
    k_range   [0.05, 1.5]     the exposure multiplier is cut to this range (and to at most fully invested)
    needs     []              heavy inputs to load: 'emb' (frozen forecaster embeddings), 'seq' (60-day windows)
    train     {...}           optimizer, schedule, regularizers, selection (TRAIN below); scorer_epochs = n
                              freezes the scorer after n epochs while the exposure head trains to the end
The wrapper Portfolio is ranker.Ranker with --cap hard: w = (share in stocks) * softmax(log x + squash(c)), then
the exposure multiplier k cut to [0.05, 1.5] with the portfolio at most fully invested, then the 10% cap. A
scorer returns c (B,N) and an exposure head returns log k (B,); both must return zero when untrained, so that
epoch 0 is the baseline. Models never see next-week returns: Split.batch returns (inputs, targets) and only the
inputs are passed to the model.

Scoring (evaluate / score_weights) is the project's: ranker.parts on the baseline's holdings, for every
(investor, week) of a split, ranker and baseline by the same function. A job also scores
the ranker carried on its own holdings through dev and val (evaluate_own; arrays *_own): the baseline's holdings
charge a ranker every week for the whole distance between its portfolio and the baseline's, as if it rebuilt
its tilt weekly, which penalizes a persistent stock-mix tilt by about its size times the cost. A job fits the configuration on every
fold (folds.py) and seed; its selection score "wf" is the CE minus baseline on the val year of the four
walk-forward folds plus the dev year of the real fold. Files in families/*.py add scorers, exposure
heads and training hooks through the registries; the scoring is the same for all of them.
"""
import copy
import glob
import importlib.util
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import torch
import torch.nn as nn

import common as C
import features as FT
import folds as FD
import ranker as R

EPS, PC = R.EPS, R.PC
SCORERS, EXPOSURES, HOOKS = {}, {}, {}
TRAIN = dict(epochs=60, bs=32, lr=1e-3, wd=1e-5, opt='adam', momentum=0.9, nesterov=False, lr_decay='none',
             step_epochs=20, step_gamma=0.3, exp_gamma=0.97, warmup=3, expo_lr=1.0, select='last', patience=8,
             grad_clip=0.0, l1=0.0, track_pen=0.0, z_noise=0.0, bag=0, ema=0.0, swa_start=0.0, hooks=[],
             curve_points=30, scorer_epochs=0)
INFO = dict(K=9, N=500, n_ms=len(FT.MS_NAMES), n_bg=len(FT.BG_NAMES), n_bg2=len(FT.BG2_NAMES), n_bg3=len(FT.BG3_NAMES), n_fc=2, n_news=3,
            n_emb=128, seq_F=9, seq_L=60, ms_names=FT.MS_NAMES, bg_names=FT.BG_NAMES, bg2_names=FT.BG2_NAMES, bg3_names=FT.BG3_NAMES, gammas=C.GAMMAS, gmin=float(R.gstd(min(C.GAMMAS))),
            gmax=float(R.gstd(max(C.GAMMAS))))


def register(registry, name):
    def deco(obj):
        registry[name] = obj
        return obj
    return deco


# ---------------------------------------------------------------------------------------------------- data

class Split:
    """One split of one fold on the device. x, h, bg are per investor: (G,W,...)."""
    KEYS_W = ('z', 'r', 'rf', 'ms', 'fc', 'news', 'emb', 'seq')        # indexed by week
    KEYS_GW = ('x', 'h', 'bg', 'bg2', 'bg3')                                  # indexed by (investor, week)

    def __init__(self, Z, base, s, device):
        to = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.device, self.mclip = device, 3.0
        self.weeks = np.asarray(Z[f'{s}_weeks'])
        self.z, self.r, self.rf = to(Z[f'{s}_z']), to(Z[f'{s}_r']), to(Z[f'{s}_rf'])
        self.ms, self.bg, self.fc, self.news = to(Z[f'{s}_ms']), to(Z[f'{s}_bg']), to(Z[f'{s}_fc']), to(Z[f'{s}_news'])
        self.bg2 = to(Z[f'{s}_bg2']) if f'{s}_bg2' in Z.files else torch.zeros(
            len(C.GAMMAS), len(self.weeks), len(FT.BG2_NAMES), device=device)
        self.bg3 = to(Z[f'{s}_bg3']) if f'{s}_bg3' in Z.files else torch.zeros(
            len(C.GAMMAS), len(self.weeks), len(FT.BG3_NAMES), device=device)
        self.x = to(np.stack([base[f'{s}_g{g}_x'] for g in C.GAMMAS]))
        self.h = to(np.stack([base[f'{s}_g{g}_h'] for g in C.GAMMAS]))
        self.emb = self.seq = None
        self.G = torch.tensor(C.GAMMAS, dtype=torch.float32, device=device)
        self.Gs = torch.tensor([R.gstd(g) for g in C.GAMMAS], dtype=torch.float32, device=device)

    def take(self, idx):
        d, i = copy.copy(self), torch.as_tensor(idx, device=self.device)
        d.weeks = self.weeks[idx]
        if hasattr(self, 'univ'):
            d.univ = self.univ[idx]
        for k in self.KEYS_W:
            if getattr(self, k) is not None:
                setattr(d, k, getattr(self, k)[i])
        for k in self.KEYS_GW:
            setattr(d, k, getattr(self, k)[:, i])
        return d

    def batch(self, gi, wi):
        """(inputs, targets) for investor indices gi and week indices wi (B,). Only inputs go to the model."""
        c = self.mclip
        inp = dict(z=self.z[wi], x=self.x[gi, wi], h=self.h[gi, wi], g=self.Gs[gi], gamma=self.G[gi], gi=gi,
                   ms=self.ms[wi].clamp(-c, c) if c else self.ms[wi],
                   bg=self.bg[gi, wi].clamp(-c, c) if c else self.bg[gi, wi],
                   bg2=self.bg2[gi, wi].clamp(-c, c) if c else self.bg2[gi, wi],
                   bg3=self.bg3[gi, wi].clamp(-c, c) if c else self.bg3[gi, wi], fc=self.fc[wi], news=self.news[wi],
                   week=torch.as_tensor(self.weeks, device=self.device)[wi], wi=wi)
        if self.emb is not None:
            inp['emb'] = self.emb[wi].float()
        if self.seq is not None:
            inp['seq'] = self.seq[wi].float()
        return inp, dict(r=self.r[wi], rf=self.rf[wi])


def build_seq(P, fold, weeks, device):
    """(W,N,60,9) float16: the forecaster's standardized 60-day windows (calculated features + news)."""
    import forecaster as F
    ck = torch.load(FD.ck_path(fold, 0), map_location=device)
    data = F.Data(P, device, news=True)
    data.mean, data.std = ck['mean'].to(device), ck['std'].to(device)
    N = P.univ.shape[1]
    t = torch.tensor(np.repeat(P.dec_idx[weeks], N), device=device)
    i = torch.tensor(P.univ[weeks].ravel(), device=device)
    # the earlier years of the extended panel have a few non-finite or extreme standardized values; in half
    # precision they overflow, so they are zeroed / cut at +-1e4 (nothing in the project's own years is touched)
    out = [torch.nan_to_num(data.batch(t[k:k + 20_000], i[k:k + 20_000])[0], nan=0.0, posinf=1e4, neginf=-1e4)
           .clamp(-1e4, 1e4).half() for k in range(0, len(t), 20_000)]
    return torch.cat(out).reshape(len(weeks), N, F.L, -1)


_UNIV = None


def panel_univ():
    """(weeks, N) ticker indices of every week's universe (loaded once per process)."""
    global _UNIV
    if _UNIV is None:
        _UNIV = np.load(C.PANEL, allow_pickle=True)['univ']
    return _UNIV


class FoldData:
    """{split: Split} of a fold with train cut into train (fitted) and train_dev (a fixed random tenth of the
    fold's training weeks, never fitted), inputs standardized with the fitted weeks' statistics."""

    def __init__(self, fold, device='cuda', needs=(), train_dev=0.1, mclip=3.0):
        self.fold, self.device = fold, device
        Z, base = np.load(f'{FD.EXP_DATA}/feat_{fold}.npz'), np.load(FD.base_path(fold))
        full = {s: Split(Z, base, s, device) for s in ('train', 'dev', 'val')}
        if 'emb' in needs:
            E = np.load(f'{FD.EXP_DATA}/emb_{fold}.npz')
            for s, sp in full.items():
                sp.emb = torch.tensor(np.concatenate([E[f'{s}_vol'], E[f'{s}_alpha']], -1), device=device)
        if 'seq' in needs:
            P = C.load_panel()
            for s, sp in full.items():
                sp.seq = build_seq(P, fold, sp.weeks, device)
        univ = panel_univ()
        for sp in full.values():
            sp.univ = univ[sp.weeks]
        n = len(full['train'].weeks)
        td = np.sort(np.random.default_rng(R.TD_SEED).choice(n, int(round(train_dev * n)), replace=False))
        self.splits = {'train': full['train'].take(np.setdiff1d(np.arange(n), td))}
        if len(td):
            self.splits['train_dev'] = full['train'].take(td)
        self.splits['dev'], self.splits['val'] = full['dev'], full['val']
        tr = self.splits['train']
        self.stats = dict(ms=(tr.ms.mean(0), tr.ms.std(0) + 1e-6),
                          bg=(tr.bg.mean(1, keepdim=True), tr.bg.std(1, keepdim=True) + 1e-3),
                          bg2=(tr.bg2.mean(1, keepdim=True), tr.bg2.std(1, keepdim=True) + 1e-3),
                          bg3=(tr.bg3.mean(1, keepdim=True), tr.bg3.std(1, keepdim=True) + 1e-3))
        if tr.emb is not None:
            e = tr.emb.float()
            self.stats['emb'] = (e.mean((0, 1)), e.std((0, 1)) + 1e-6)
        for sp in self.splits.values():
            sp.mclip = mclip
            sp.ms = (sp.ms - self.stats['ms'][0]) / self.stats['ms'][1]
            sp.bg = (sp.bg - self.stats['bg'][0]) / self.stats['bg'][1]
            sp.bg2 = (sp.bg2 - self.stats['bg2'][0]) / self.stats['bg2'][1]
            sp.bg3 = (sp.bg3 - self.stats['bg3'][0]) / self.stats['bg3'][1]
            if sp.emb is not None:
                sp.emb = ((sp.emb.float() - self.stats['emb'][0]) / self.stats['emb'][1]).half()
        self.info = dict(INFO, fold=fold)


# ---------------------------------------------------------------------------------------------------- model

def col_index(spec, names):
    """'ms' -> all columns; 'ms:log_vix+spy_vol20' -> those columns."""
    return list(range(len(names))) if ':' not in spec else [names.index(n) for n in spec.split(':', 1)[1].split('+')]


def stock_tensor(b, cols):
    """Per-stock input (B,N,F) from column specs: z, lx, h, g, fc, news, emb, ms[:names], bg[:names], bg2[:names].
    Week-level inputs (g, ms, bg) are repeated for every stock."""
    B_, N = b['x'].shape
    out = []
    for c in cols:
        k = c.split(':')[0]
        if k == 'lx':
            out.append(torch.log(b['x'] + EPS)[..., None] / 10)
        elif k == 'h':
            out.append(10 * b['h'][..., None])
        elif k == 'g':
            out.append(b['g'][:, None, None].expand(B_, N, 1))
        elif k in ('ms', 'bg', 'bg2', 'bg3'):
            v = b[k][:, col_index(c, INFO[f'{k}_names'])]
            out.append(v[:, None, :].expand(B_, N, v.shape[1]))
        else:
            out.append(b[k])
    return torch.cat(out, -1)


def stock_dim(cols):
    d = dict(z=INFO['K'], lx=1, h=1, g=1, fc=INFO['n_fc'], news=INFO['n_news'], emb=INFO['n_emb'])
    return sum(len(col_index(c, INFO[f'{c.split(":")[0]}_names'])) if c.split(':')[0] in ('ms', 'bg', 'bg2', 'bg3')
               else d[c] for c in cols)


def state_tensor(b, feats):
    """Week-level state (B,F) from specs like 'bg:miss13', 'bg2:miss52', 'ms:log_vix+spy_vol20', 'ms', 'bg', 'g'."""
    out = []
    for c in feats:
        k = c.split(':')[0]
        out.append(b['g'][:, None] if k == 'g' else b[k][:, col_index(c, INFO[f'{k}_names'])])
    return torch.cat(out, -1)


def state_dim(feats):
    return sum(1 if c == 'g' else len(col_index(c, INFO[f'{c.split(":")[0]}_names'])) for c in feats)


class Portfolio(nn.Module):
    """The fixed wrapper around a scorer and an exposure head (see the module docstring)."""

    def __init__(self, scorer, exposure, bound=1.0, k_range=R.K_RANGE):
        super().__init__()
        self.scorer, self.exposure, self.bound, self.k_range = scorer, exposure, bound, tuple(k_range)

    def squash(self, v):
        return self.bound * torch.tanh(v / self.bound) if self.bound else v

    def mix(self, b):
        x = b['x']
        s = torch.log(x + EPS)
        if self.scorer is not None:
            s = s + self.squash(self.scorer(b))
        return x.sum(1, keepdim=True) * torch.softmax(s, 1)

    def k(self, b):
        return torch.exp(self.exposure(b)).clamp(*self.k_range)

    def forward(self, b):
        w = self.mix(b)
        if self.exposure is not None:
            w = w * torch.minimum(self.k(b)[:, None], 1 / w.sum(1, keepdim=True).clamp(min=1e-9))
        return R.cap_fill(w)

    def project(self):
        for m in (self.scorer, self.exposure):
            if m is not None and hasattr(m, 'project'):
                m.project()


def make_model(cfg):
    sc, ex = cfg.get('scorer') or {}, cfg.get('exposure') or {}
    scorer = SCORERS[sc['name']](sc, INFO) if sc.get('name', 'none') != 'none' else None
    exposure = EXPOSURES[ex['name']](ex, INFO) if ex.get('name', 'none') != 'none' else None
    return Portfolio(scorer, exposure, cfg.get('bound', 1.0), cfg.get('k_range', R.K_RANGE))


# ---------------------------------------------------------------------------------------------------- scoring

@torch.no_grad()
def weights(model, sp, chunk=None):
    """The model's stock weights (G,W,N) on a split, and its exposure multipliers (G,W) (ones if none)."""
    W = len(sp.weeks)
    chunk = chunk or (8 if sp.seq is not None else W)
    ws, ks = [], []
    for gi in range(len(C.GAMMAS)):
        w, k = [], []
        for a in range(0, W, chunk):
            wi = torch.arange(a, min(a + chunk, W), device=sp.device)
            inp, _ = sp.batch(torch.full_like(wi, gi), wi)
            w.append(model(inp))
            k.append(model.k(inp) if model.exposure is not None else torch.ones(len(wi), device=sp.device))
        ws.append(torch.cat(w)), ks.append(torch.cat(k))
    return torch.stack(ws), torch.stack(ks)


@torch.no_grad()
def score_weights(sp, w, kappa=0.0):
    """Ranker weights w (G,W,N) against the baseline on every (investor, week) of a split, on the baseline's
    holdings: {key: (G,W)} as ranker.split_eval (U, ret, pen, cost, inv for _r and _b; maxw, turn, moved)."""
    assert torch.isfinite(w).all(), 'non-finite weights'
    assert float(w.min()) >= -1e-6 and float(w.sum(2).max()) <= 1 + 1e-4 and float(w.max()) <= C.MAX_W + 1e-5, \
        'weights leave the feasible set'
    out = defaultdict(list)
    for gi, gamma in enumerate(C.GAMMAS):
        x, h = sp.x[gi], sp.h[gi]
        gam = torch.full((x.shape[0],), float(gamma), device=sp.device)
        for tag, ww in (('r', w[gi]), ('b', x)):
            p = R.parts(ww, h, sp.r, sp.rf, gam, kappa=kappa)
            for k, v in zip(R.PARTS, p):
                out[f'{k}_{tag}'].append(v)
            out[f'U_{tag}'].append(p[0] - p[1] - p[2])
            out[f'inv_{tag}'].append(ww.sum(1))
        out['maxw'].append(w[gi].max(1)[0])
        out['turn'].append((w[gi] - h).abs().sum(1))
        out['moved'].append(0.5 * ((w[gi] - x).abs().sum(1) + (w[gi].sum(1) - x.sum(1)).abs()))
    return {k: torch.stack(v).cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def evaluate_own(models, sp, kappa=0.0):
    """The ranker carried on its OWN holdings through a split of consecutive weeks (dev or val), as
    common.backtest does: it starts in cash, each week its holdings are last week's portfolio after drift,
    positions that left the universe are sold, and costs are paid on its own trades. One approximation keeps it
    cheap: the baseline portfolio x it corrects is the one on the baseline's path (backtest.py re-solves the QP
    from the ranker's holdings). models: a list; several = the ensemble (their portfolios averaged each week).
    Returns U (G,W). The baseline on its own holdings is the U_b of score_weights."""
    G, W, dev = len(C.GAMMAS), len(sp.weeks), sp.device
    gi = torch.arange(G, device=dev)
    gam = torch.tensor(C.GAMMAS, dtype=torch.float32, device=dev)
    h, sold = torch.zeros_like(sp.x[:, 0]), torch.zeros(G, device=dev)
    U = torch.zeros(G, W, device=dev)
    for t in range(W):
        wi = torch.full((G,), t, device=dev)
        inp, tgt = sp.batch(gi, wi)
        inp['h'] = h
        w = torch.stack([m(inp) for m in models]).mean(0)
        ret, pen, cost = R.parts(w, h, tgt['r'], tgt['rf'], gam, kappa=kappa)
        U[:, t] = ret - pen - cost - C.COST * sold
        v = w * torch.cumprod(1 + tgt['r'], 1)[:, -1]
        end = v / (v.sum(1, keepdim=True) + (1 - w.sum(1, keepdim=True)) * torch.cumprod(1 + tgt['rf'], 1)[:, -1:])
        if t + 1 < W:
            _, src, dst = np.intersect1d(sp.univ[t], sp.univ[t + 1], return_indices=True)
            h = torch.zeros_like(end)
            h[:, torch.as_tensor(dst, device=dev)] = end[:, torch.as_tensor(src, device=dev)]
            sold = end.sum(1) - h.sum(1)
    return U.cpu().numpy()


def evaluate(model, sp, kappa=0.0):
    was = model.training
    model.eval()
    w, k = weights(model, sp)
    model.train(was)
    e = score_weights(sp, w, kappa)
    e['k'] = k.cpu().numpy()
    return e, w


# ---------------------------------------------------------------------------------------------------- training

def make_opt(t, groups):
    if t['opt'] == 'adam':
        return torch.optim.Adam(groups, lr=t['lr'], weight_decay=t['wd'])
    if t['opt'] == 'adamw':
        return torch.optim.AdamW(groups, lr=t['lr'], weight_decay=t['wd'])
    if t['opt'] == 'sgd':
        return torch.optim.SGD(groups, lr=t['lr'], weight_decay=t['wd'], momentum=t['momentum'],
                               nesterov=t['nesterov'])
    if t['opt'] == 'rmsprop':
        return torch.optim.RMSprop(groups, lr=t['lr'], weight_decay=t['wd'], momentum=t['momentum'])
    raise ValueError(t['opt'])


def make_sched(t, opt, total, spe):
    S = torch.optim.lr_scheduler
    d = t['lr_decay']
    if d == 'none':
        return None
    if d == 'cosine':
        return S.CosineAnnealingLR(opt, total)
    if d == 'step':
        return S.StepLR(opt, t['step_epochs'] * spe, t['step_gamma'])
    if d == 'exp':
        return S.LambdaLR(opt, lambda s: t['exp_gamma'] ** (s / spe))
    if d == 'warmup_cosine':
        wu = max(1, t['warmup'] * spe)
        return S.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else
                          0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, total - wu))))
    if d == 'onecycle':
        return S.OneCycleLR(opt, [g['lr'] for g in opt.param_groups], total_steps=total)
    raise ValueError(d)


def block_sample(n, block, rng):
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def train_one(cfg, fd, seed, deadline=None):
    """Fit one seed on a fold. Returns the kept model, per-epoch curve rows and a short log. With the defaults
    and a legacy scorer this is ranker.train step for step (same seeds, batches, optimizer)."""
    t = {**TRAIN, **(cfg.get('train') or {})}
    kappa, dev = cfg.get('kappa', 0.0), fd.device
    torch.manual_seed(seed), np.random.seed(seed)
    model = make_model(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    net = list(model.scorer.parameters()) if model.scorer is not None else []
    expo = list(model.exposure.parameters()) if model.exposure is not None else []
    groups = ([dict(params=net)] if net else []) + \
        ([dict(params=expo, lr=t['expo_lr'] * t['lr'], weight_decay=0.0)] if expo else [])
    opt = make_opt(t, groups) if groups else None
    tr = fd.splits['train']
    nW, nG = len(tr.weeks), len(C.GAMMAS)
    widx = block_sample(nW, t['bag'], np.random.default_rng(1000 + seed)) if t['bag'] else np.arange(nW)
    spe = -(-nW * nG // t['bs'])
    epochs = t['epochs'] if opt else 0
    sched = make_sched(t, opt, epochs * spe, spe) if opt else None
    ctx = SimpleNamespace(model=model, fd=fd, tr=tr, cfg=cfg, t=t, device=dev, seed=seed, kappa=kappa, epoch=0,
                          step=0, epochs=epochs, opt=opt)
    hooks = [HOOKS[h['name']](h, ctx) for h in t['hooks']]
    avg, n_avg = None, 0
    grid = set(np.unique(np.linspace(0, epochs, min(epochs, t['curve_points']) + 1).round().astype(int)).tolist())

    def score(ep, batch_loss=np.nan, splits=None):
        rows, ce = [], {}
        for s, sp in fd.splits.items():
            if splits and s not in splits:
                continue
            e, _ = evaluate(model, sp, kappa)
            mult = {f'mult_g{g}': float(e['k'][gi].mean()) for gi, g in enumerate(C.GAMMAS)} \
                if model.exposure is not None else {}
            rows.append(dict(fold=fd.fold, seed=seed, epoch=ep, split=s, params=n_params,
                             batch_loss=batch_loss if s == 'train' else np.nan, **R.curve_row(e), **mult))
            ce[s] = -rows[-1]['loss'] / 100
        return rows, ce

    snap = lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows, ce = score(0)
    init_dce = float(rows[0]['dCE'])
    stop = t['select'] == 'train_dev'
    best, best_ep, best_state, bad = (ce['train_dev'], 0, snap(), 0) if stop else (None, 0, None, 0)
    ep = 0
    for ep in range(1, epochs + 1):
        if deadline and time.time() > deadline:
            raise TimeoutError(f'budget exceeded at epoch {ep} of fold {fd.fold}, seed {seed}')
        ctx.epoch = ep
        if t['scorer_epochs'] and ep == t['scorer_epochs'] + 1 and expo:
            for p_ in net:                                    # the mix stops here; the exposure head trains on
                p_.requires_grad_(False)
        perm, tot = np.random.permutation(nW * nG), 0.0
        for k in range(0, len(perm), t['bs']):
            p = perm[k:k + t['bs']]
            gi = torch.tensor(p // nW, device=dev)
            wi = torch.tensor(widx[p % nW], device=dev)
            inp, tgt = tr.batch(gi, wi)
            if t['z_noise']:
                inp['z'] = inp['z'] + t['z_noise'] * torch.randn_like(inp['z'])
            for h in hooks:
                if hasattr(h, 'batch'):
                    inp = h.batch(inp, ctx)
            w = model(inp)
            u = R.utility(w, inp['h'], tgt['r'], tgt['rf'], inp['gamma'], kappa=kappa)
            loss = None
            for h in hooks:
                if hasattr(h, 'loss'):
                    loss = h.loss(u, w, inp, ctx)
                    break
            if loss is None:
                loss = -100 * u.mean()
            if t['track_pen']:
                loss = loss + t['track_pen'] * (w - inp['x']).abs().sum(1).mean()
            if t['l1'] and net:
                loss = loss + t['l1'] * sum(p_.abs().sum() for p_ in net)
            for h in hooks:
                if hasattr(h, 'penalty'):
                    loss = loss + h.penalty(w, inp, ctx)
            opt.zero_grad()
            loss.backward()
            if t['grad_clip']:
                nn.utils.clip_grad_norm_(model.parameters(), t['grad_clip'])
            opt.step()
            if sched:
                sched.step()
            model.project()
            ctx.step += 1
            if t['ema']:
                with torch.no_grad():
                    if avg is None:
                        avg = [p_.detach().clone() for p_ in model.parameters()]
                    for a_, p_ in zip(avg, model.parameters()):
                        a_.mul_(t['ema']).add_(p_.detach(), alpha=1 - t['ema'])
            tot += float(u.detach().sum())
        if t['swa_start'] and ep > t['swa_start'] * epochs:
            with torch.no_grad():
                n_avg += 1
                if avg is None:
                    avg = [p_.detach().clone() for p_ in model.parameters()]
                else:
                    for a_, p_ in zip(avg, model.parameters()):
                        a_.add_((p_.detach() - a_) / n_avg)
        for h in hooks:
            if hasattr(h, 'epoch_end'):
                h.epoch_end(ctx)
        if ep in grid:
            r, ce = score(ep, -PC * tot / len(perm))
            rows += r
        elif stop:
            ce = score(ep, splits=('train_dev',))[1]
        if stop:
            if ce['train_dev'] > best + 1e-6:
                best, best_ep, best_state, bad = ce['train_dev'], ep, snap(), 0
            else:
                bad += 1
                if bad >= t['patience']:
                    break
    if stop:
        model.load_state_dict(best_state)
        if best_ep not in {r['epoch'] for r in rows}:
            rows += score(best_ep)[0]
    else:
        best_ep = ep
        if avg is not None:                                   # keep the averaged weights; score them as the last epoch
            with torch.no_grad():
                for a_, p_ in zip(avg, model.parameters()):
                    p_.copy_(a_)
            rows = [r for r in rows if r['epoch'] != ep] + score(ep)[0]
    model.eval()
    for r in rows:
        r['kept'] = r['epoch'] == best_ep
    return model, rows, dict(seed=seed, params=n_params, epochs=ep, best_epoch=best_ep, init_dCE=init_dce)


# ---------------------------------------------------------------------------------------------------- a job

def summarize(e):
    """Scalars of one evaluation, in pp/yr: CE minus baseline (mean and per investor) and its parts."""
    d = e['U_r'] - e['U_b']
    out = dict(dCE=PC * d.mean(), dCE_g=[PC * float(v) for v in d.mean(1)], CE_base=PC * e['U_b'].mean(),
               maxw=e['maxw'].mean(), d_invested=(e['inv_r'] - e['inv_b']).mean(), turnover=e['turn'].mean(),
               moved=e['moved'].mean(), **{f'd_{k}': PC * (e[f'{k}_r'] - e[f'{k}_b']).mean() for k in R.PARTS})
    if 'k' in e:
        out['mult_g'] = [float(v) for v in e['k'].mean(1)]
    return {k: (v if isinstance(v, list) else float(v)) for k, v in out.items()}


def run_job(job, device='cuda'):
    """Fit job['config'] on every fold and seed. Returns (result dict, arrays, curve rows, checkpoints):
    arrays['<fold>_<split>_d'] is the seed-mean weekly U minus baseline (G,W), '_dens' the same for the ensemble
    (the seeds' portfolios averaged); result['folds'][fold][split] summarizes seed mean, seed sd and ensemble."""
    cfg, seeds = job['config'], job['seeds']
    t0 = time.time()
    deadline = t0 + 60 * job.get('budget_min', 20)
    kappa = cfg.get('kappa', 0.0)
    res = dict(job_id=job['job_id'], name=job.get('name', ''), family=job.get('family', ''), tag=job.get('tag', ''),
               config=cfg, seeds=seeds, folds={}, train=[])
    arrays, curves, cks = {}, [], {}
    for fold in job.get('folds') or FD.ALL_FOLDS:
        fd = FoldData(fold, device, needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0))
        evs, ws, models = defaultdict(list), defaultdict(list), []
        for seed in seeds:
            model, rows, log = train_one(cfg, fd, seed, deadline)
            models.append(model)
            curves += rows
            res['train'].append(dict(fold=fold, **log))
            for s, sp in fd.splits.items():
                e, w = evaluate(model, sp, kappa)
                evs[s].append(e), ws[s].append(w)
            if fold in ('real', 'realX'):
                cks[seed] = dict(state={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg,
                                 stats={k: tuple(a.cpu() for a in v) for k, v in fd.stats.items()})
        res['params'] = log['params']
        res['folds'][fold] = {}
        for s, sp in fd.splits.items():
            per = [summarize(e) for e in evs[s]]
            mean = {k: (np.mean([p[k] for p in per], 0).tolist() if isinstance(per[0][k], list)
                        else float(np.mean([p[k] for p in per]))) for k in per[0]}
            ens = score_weights(sp, torch.stack(ws[s]).mean(0), kappa)
            res['folds'][fold][s] = dict(weeks=len(sp.weeks), **mean, seed_sd=float(np.std([p['dCE'] for p in per])),
                                         dCE_ens=summarize(ens)['dCE'], dCE_ens_g=summarize(ens)['dCE_g'])
            if s in ('dev', 'val'):
                ub = evs[s][0]['U_b']
                own = np.mean([evaluate_own([m], sp, kappa) for m in models], 0) - ub
                own_ens = evaluate_own(models, sp, kappa) - ub if len(models) > 1 else own
                arrays[f'{fold}_{s}_own'], arrays[f'{fold}_{s}_ownens'] = own.astype(np.float32), own_ens.astype(np.float32)
                res['folds'][fold][s].update(dCE_own=PC * float(own.mean()), dCE_own_g=[PC * float(v) for v in own.mean(1)],
                                             dCE_own_ens=PC * float(own_ens.mean()))
                arrays[f'{fold}_{s}_d'] = np.mean([e['U_r'] - e['U_b'] for e in evs[s]], 0).astype(np.float32)
                arrays[f'{fold}_{s}_dens'] = (ens['U_r'] - ens['U_b']).astype(np.float32)
                arrays[f'{fold}_{s}_weeks'] = sp.weeks
        del fd
        torch.cuda.empty_cache()
    res['minutes'] = (time.time() - t0) / 60
    return res, arrays, curves, cks


def load_families():
    """Import every families/*.py so its registrations exist. A file that fails to import is reported, not fatal."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in sorted(glob.glob(f'{here}/families/*.py')):
        name = 'family_' + os.path.basename(path)[:-3]
        if name in sys.modules or os.path.basename(path).startswith('_'):
            continue
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(name, None)
            print(f'family {path} failed to import:\n{traceback.format_exc()}', file=sys.stderr)


import models  # noqa: E402,F401  (built-in scorers and exposure heads)
