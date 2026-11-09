"""Goal-conditioned ranker v0: a learned correction to the plug-in portfolio.

For week t and investor (gamma, cost) with holdings h, the plug-in QP (no-skill mu, Ledoit-Wolf Sigma) gives
base weights x (N stocks) and cash x_c = 1 - sum x. The ranker scores every action (N stocks + cash):
    s_i = log(x_i + eps) + f_theta([z_i, log(x_i + eps), 10 h_i, g]),     s_c = log(x_c + eps) + f_c([m, x_c, g])
    w = softmax(s)    (long-only weights over stocks and cash)
z_i: 9 trailing stock features (z-scored across the week's universe); m: 3 market features; g: standardized
log(gamma). f_theta and f_c are 2-layer ReLU MLPs whose last layer starts at zero, so the untrained ranker
returns the plug-in portfolio exactly. Loss: minus the realized weekly utility of w (buy-and-hold over the
5 days, same as common.backtest), plus a penalty on weights above the 10% cap; gamma sampled from the grid.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import baselines as B
import common as C

EPS = 1e-6
K, KM = 9, 3
BASE = 'data/processed/forecasts/plugin_const_base.npz'
OUT = 'data/processed/results'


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


class Ranker(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(K + 3, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.fc = nn.Sequential(nn.Linear(KM + 2, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        for head in (self.f[-1], self.fc[-1]):
            nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)

    def forward(self, z, m, x, h, g):
        """z (B,N,K), m (B,KM), x (B,N) base weights, h (B,N) holdings, g (B,) standardized log gamma."""
        B_, N = x.shape
        lx = torch.log(x + EPS)
        xc = (1 - x.sum(1)).clamp(min=0)
        gi = g[:, None, None].expand(B_, N, 1)
        s = lx + self.f(torch.cat([z, lx[..., None] / 10, 10 * h[..., None], gi], -1)).squeeze(-1)
        sc = torch.log(xc + EPS) + self.fc(torch.cat([m, xc[:, None], g[:, None]], -1)).squeeze(-1)
        wts = torch.softmax(torch.cat([s, sc[:, None]], 1), 1)
        return wts[:, :N]


def utility(ws, h, r, rf, gamma, cost):
    """Differentiable version of common.hold_week + utility. ws, h (B,N); r (B,H,N); rf (B,H); gamma (B,)."""
    v = ws[:, None, :] * torch.cumprod(1 + r, 1)
    cash = (1 - ws.sum(1))[:, None] * torch.cumprod(1 + rf, 1)
    tot = v.sum(2) + cash
    R = tot / torch.cat([torch.ones_like(tot[:, :1]), tot[:, :-1]], 1) - 1
    return R.sum(1) - gamma / 2 * (R ** 2).sum(1) - cost * (ws - h).abs().sum(1)


class WeekData:
    def __init__(self, P, split, dev, mstats=None, base_path=BASE):
        base = np.load(base_path)
        self.weeks = base[f'{split}_g{C.GAMMAS[0]}_weeks']
        self.z = torch.tensor(np.stack([stock_features(P, w) for w in self.weeks]), device=dev)
        m = np.stack([market_features(P, w) for w in self.weeks])
        self.mstats = mstats or (m.mean(0), m.std(0) + 1e-8)
        self.m = torch.tensor((m - self.mstats[0]) / self.mstats[1], device=dev, dtype=torch.float32)
        fw = [P.fwd(w) for w in self.weeks]
        self.r = torch.tensor(np.stack([f[0] for f in fw]), device=dev)
        self.rf = torch.tensor(np.stack([f[1] for f in fw]), device=dev)
        self.x = torch.tensor(np.stack([base[f'{split}_g{g}_x'] for g in C.GAMMAS]), device=dev)  # (G,W,N)
        self.h = torch.tensor(np.stack([base[f'{split}_g{g}_h'] for g in C.GAMMAS]), device=dev)


def gstd(gamma):
    return (np.log(gamma) - np.log(C.GAMMAS).mean()) / np.log(C.GAMMAS).std()


def train(P, seed, dev, epochs=60, bs=32, lr=1e-3, patience=8, cap_pen=10.0, base_path=BASE):
    torch.manual_seed(seed), np.random.seed(seed)
    tr = WeekData(P, 'train', dev, base_path=base_path)
    dv = WeekData(P, 'dev', dev, mstats=tr.mstats, base_path=base_path)
    model = Ranker().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    G = torch.tensor(C.GAMMAS, dtype=torch.float32, device=dev)
    Gs = torch.tensor([gstd(g) for g in C.GAMMAS], dtype=torch.float32, device=dev)

    def batch_u(d, gi, wi):
        ws = model(d.z[wi], d.m[wi], d.x[gi, wi], d.h[gi, wi], Gs[gi])
        u = utility(ws, d.h[gi, wi], d.r[wi], d.rf[wi], G[gi], C.COST)
        return u, ws

    nW, nG = len(tr.weeks), len(C.GAMMAS)
    allg, allw = np.repeat(np.arange(nG), len(dv.weeks)), np.tile(np.arange(len(dv.weeks)), nG)
    best, best_state, bad, hist = -np.inf, None, 0, []
    for ep in range(epochs):
        perm = np.random.permutation(nW * nG)
        for k in range(0, len(perm), bs):
            p = perm[k:k + bs]
            u, ws = batch_u(tr, torch.tensor(p // nW, device=dev), torch.tensor(p % nW, device=dev))
            loss = -100 * u.mean() + cap_pen * torch.relu(ws - C.MAX_W).pow(2).sum(1).mean()
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            u, _ = batch_u(dv, torch.tensor(allg, device=dev), torch.tensor(allw, device=dev))
            du = float(52 * u.mean())
        hist.append(round(du, 5))
        if du > best + 1e-6:
            best, bad, best_state = du, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, tr.mstats, hist


def evaluate(P, model, mstats, gamma, dev, seed, sigma_enc='', name='ranker_v0'):
    M = B.train_moments(P)
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    gs = torch.tensor([gstd(gamma)], dtype=torch.float32, device=dev)
    if sigma_enc:
        from plugin import forecasts
        sig = forecasts(sigma_enc, 'val')[1]
        row = {w: k for k, w in enumerate(P.weeks('val'))}

    @torch.no_grad()
    def pol(w, h, g, c):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]] if sigma_enc else None)
        x = qp.solve(np.full(len(b), M['mu_stock']), A, b, h, P.fwd(w)[1].sum())
        z = torch.tensor(stock_features(P, w), device=dev)[None]
        m = torch.tensor((market_features(P, w) - mstats[0]) / mstats[1], device=dev, dtype=torch.float32)[None]
        t = lambda a: torch.tensor(a, device=dev, dtype=torch.float32)[None]
        return model(z, m, t(x), t(h), gs)[0].cpu().numpy()
    return C.backtest(P, P.weeks('val'), pol, gamma, name=f'{name}_s{seed}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--sigma', default='', help='use the sigma-only plug-in base built with this encoder')
    a = ap.parse_args()
    name = f'ranker_sigma_{a.sigma}' if a.sigma else 'ranker_v0'
    base_path = f'data/processed/forecasts/plugin_sigma_{a.sigma}_base.npz' if a.sigma else BASE
    dev = 'cuda'
    P = C.load_panel()
    dfs, logs = [], []
    for seed in [int(s) for s in a.seeds.split(',')]:
        model, mstats, hist = train(P, seed, dev, base_path=base_path)
        os.makedirs('data/processed/models', exist_ok=True)
        torch.save(dict(state=model.state_dict(), mstats=mstats), f'data/processed/models/{name}_s{seed}.pt')
        for g in C.GAMMAS:
            dfs.append(evaluate(P, model, mstats, g, dev, seed, sigma_enc=a.sigma, name=name))
        logs.append(dict(seed=seed, epochs=len(hist), dev_CE_hist=hist))
        print(seed, 'epochs', len(hist), 'dev CE', hist[:5], '...', max(hist), file=sys.stderr)
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(f'{OUT}/{name}_val.parquet', index=False)
    summ = pd.DataFrame([dict(strategy=s, gamma=g, **C.summarize(d)) for (s, g), d in df.groupby(['strategy', 'gamma'])])
    summ.to_csv(f'{OUT}/{name}_val_summary.csv', index=False)
    C.log_run(f'{OUT}/runs.jsonl', dict(script='ranker.py', name=name, base=base_path, seeds=a.seeds, gammas=C.GAMMAS,
                                         cost=C.COST, eps=EPS, train=logs), summ.to_dict('records'))
    print(summ.round(4).to_string(index=False), file=sys.stderr)


if __name__ == '__main__':
    main()
