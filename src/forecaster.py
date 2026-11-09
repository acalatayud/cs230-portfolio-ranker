"""Per-stock forecaster: 60-day window of daily features -> (mu, sigma) of the next 5-day log return.

Encoders (same inputs, heads, loss and budget): gru, lstm, transformer, cnn (causal dilated TCN).
Features per day: return, return minus SPY, log(high/low), log dollar volume minus its 60-day window mean,
SPY return, valid flag; with --news also FinBERT headline sentiment, log1p article count and a has-news flag
(news dated D assigned to the first trading day after D; see finbert_news.py). Standardized with training-split
statistics. Optimizer: Adam (default) or AdamW (--opt).
Loss: Gaussian NLL  log(sigma) + (y - mu)^2 / (2 sigma^2).
Training samples: every decision week of the train split and the 4 trading days before it (same universe);
early stopping on dev NLL; validation metrics at the weekly decision dates.
Outputs: data/processed/forecasts/<encoder>_s<seed>.npz with mu, sigma (W, N) for dev, val and test weeks,
and a line in data/processed/results/runs.jsonl.
--target alpha trains a separate return model on the cross-sectionally demeaned 5-day log return with its own
loss (--mu_loss mse | ic) and dev-IC early stopping; see train_alpha.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

import common as C

L = 60
FLAGS = (5, 8)                   # valid and has-news flags stay 0/1 (not standardized)
OUT = 'data/processed/forecasts'


class Data:
    def __init__(self, P, dev, news=False):
        self.P = P
        to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        self.news = None
        if news:
            Z = np.load('data/processed/panel/news.npz')
            self.news = [to(Z['sent']), to(Z['lcount']), to(Z['has'])]
        self.F = 9 if news else 6
        ret = np.clip(P.ret, -0.3, 0.3)
        self.ret, self.lr, self.ldv = to(ret), to(P.logrange), to(np.nan_to_num(P.logdv))
        self.ldv_ok, self.valid, self.spy = to(np.isfinite(P.logdv)), to(P.valid), to(P.spy_ret)
        lg = torch.log1p(self.ret)
        csum = torch.cumsum(torch.cat([torch.zeros(1, lg.shape[1], device=dev), lg]), 0)
        self.csum = csum
        self.r2 = torch.cumsum(torch.cat([torch.zeros(1, lg.shape[1], device=dev), self.ret ** 2]), 0)
        self.dev = dev
        self.mean = self.std = None

    def points(self, split, offsets):
        P = self.P
        ws = P.weeks(split)
        t = np.concatenate([np.repeat(P.dec_idx[ws] - k, P.univ.shape[1]) for k in offsets])
        i = np.concatenate([P.univ[ws].ravel() for _ in offsets])
        return torch.tensor(t, device=self.dev), torch.tensor(i, device=self.dev)

    def batch(self, t, i):
        days = t[:, None] + torch.arange(-L + 1, 1, device=self.dev)[None, :]
        ii = i[:, None].expand_as(days)
        r, spy = self.ret[days, ii], self.spy[days]
        ldv, ok = self.ldv[days, ii], self.ldv_ok[days, ii]
        ldv = ldv - (ldv * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1)
        feats = [r, r - spy, self.lr[days, ii], ldv * ok, spy, self.valid[days, ii]]
        if self.news is not None:
            feats += [a[days, ii] for a in self.news]
        x = torch.stack(feats, -1)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        y = self.csum[t + 1 + C.H, i] - self.csum[t + 1, i]                 # log return t+1..t+5
        rv = torch.sqrt(self.r2[t + 1 + C.H, i] - self.r2[t + 1, i])        # realized 5-day vol
        return x, y, rv

    def fit_norm(self, t, i, n=200_000, seed=0):
        g = torch.Generator(device=self.dev).manual_seed(seed)
        k = torch.randint(0, len(t), (n,), device=self.dev, generator=g)
        x, _, _ = self.batch(t[k], i[k])
        self.mean, self.std = x.mean((0, 1)), x.std((0, 1)).clamp(min=1e-6)
        for f in FLAGS:
            if f < x.shape[-1]:
                self.std[f], self.mean[f] = 1.0, 0.0                       # keep flags as 0/1


class Encoder(nn.Module):
    def __init__(self, kind, F=6, d=64):
        super().__init__()
        self.kind = kind
        if kind in ('gru', 'lstm'):
            self.rnn = getattr(nn, kind.upper())(F, d, num_layers=2, batch_first=True, dropout=0.1)
        elif kind == 'transformer':
            self.inp = nn.Linear(F, d)
            self.pos = nn.Parameter(torch.zeros(1, L, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2)
            self.norm = nn.LayerNorm(d)
        elif kind == 'cnn':
            self.inp = nn.Conv1d(F, d, 1)
            self.convs = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k) for k in (1, 2, 4, 8))
            self.norms = nn.ModuleList(nn.GroupNorm(1, d) for _ in range(4))
            self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(d, 2)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.0, np.log(0.04)]))

    def forward(self, x):
        if self.kind in ('gru', 'lstm'):
            h = self.rnn(x)[0][:, -1]
        elif self.kind == 'transformer':
            h = self.norm(self.tf(self.inp(x) + self.pos)).mean(1)
        else:
            z = self.inp(x.transpose(1, 2))
            for conv, norm, k in zip(self.convs, self.norms, (1, 2, 4, 8)):
                z = z + self.drop(torch.relu(norm(conv(nn.functional.pad(z, (2 * k, 0))))))
            h = z[:, :, -1]
        out = self.head(h)
        return out[:, 0], torch.exp(out[:, 1].clamp(-7, 1))


def nll(mu, sigma, y):
    return (torch.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2).mean()


@torch.no_grad()
def predict(model, data, t, i, bs=20_000):
    model.eval()
    mus, sigs, ys, rvs = [], [], [], []
    for k in range(0, len(t), bs):
        x, y, rv = data.batch(t[k:k + bs], i[k:k + bs])
        mu, s = model(x)
        mus.append(mu), sigs.append(s), ys.append(y), rvs.append(rv)
    model.train()
    return [torch.cat(a).cpu().numpy() for a in (mus, sigs, ys, rvs)]


def weekly_metrics(mu, sig, y, rv, N):
    mu, sig, y, rv = (a.reshape(-1, N) for a in (mu, sig, y, rv))
    ic = np.array([spearmanr(a, b)[0] for a, b in zip(mu, y)])
    vic = np.array([spearmanr(a, b)[0] for a, b in zip(sig, rv)])
    q = np.digitize(sig, np.quantile(sig, [0.2, 0.4, 0.6, 0.8]))
    calib = [float(np.sqrt((rv[q == k] ** 2).mean() / (sig[q == k] ** 2).mean())) for k in range(5)]
    return dict(nll=float((np.log(sig) + 0.5 * ((y - mu) / sig) ** 2).mean()), ic=float(ic.mean()),
                ic_t=float(ic.mean() / (ic.std() + 1e-12) * np.sqrt(len(ic))), vol_ic=float(vic.mean()),
                calib_by_vol_quintile=calib)


def weekly_ic(mu, y, N):
    ic = np.array([spearmanr(a, b)[0] for a, b in zip(mu.reshape(-1, N), y.reshape(-1, N))])
    return dict(ic=float(np.nanmean(ic)), ic_t=float(np.nanmean(ic) / (np.nanstd(ic) + 1e-12) * np.sqrt(len(ic))),
                n_weeks=len(ic))


def make_opt(a, model):
    if a.opt == 'adam':
        return torch.optim.Adam(model.parameters(), lr=a.lr)
    return torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)


def train_alpha(a, P, data, tt, ti, ev, dev):
    """Return model: predicts the cross-sectionally demeaned next 5-day log return (alpha).
    Batches are whole weeks (all N stocks of a (week, offset) group), so demeaning is exact.
    mu_loss = mse: mean squared error on demeaned returns, divided by their variance (return units);
    mu_loss = ic:  minus the mean within-week Pearson correlation (scale-free).
    Early stopping on dev rank IC."""
    N = P.univ.shape[1]
    tg, ig = tt.reshape(-1, N)[:, 0], ti.reshape(-1, N)
    model = Encoder(a.encoder, data.F).to(dev)
    nn.init.normal_(model.head.weight, std=0.01)
    nn.init.zeros_(model.head.bias)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_opt(a, model)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    best, best_state, bad, t0, hist = -np.inf, None, 0, time.time(), []
    for ep in range(a.epochs):
        for _ in range(a.steps):
            k = torch.randint(0, len(tg), (a.weeks_per_batch,), device=dev, generator=g)
            t = tg[k].repeat_interleave(N)
            x, y, _ = data.batch(t, ig[k].reshape(-1))
            y = y.reshape(-1, N)
            yd = (y - y.mean(1, keepdim=True)).clamp(-0.3, 0.3)
            mu = model(x)[0].reshape(-1, N)
            if a.mu_loss == 'mse':
                loss = ((mu - yd) ** 2).mean() / yd.var()
            else:
                mc, yc = mu - mu.mean(1, keepdim=True), yd - yd.mean(1, keepdim=True)
                loss = -((mc * yc).sum(1) / (mc.norm(dim=1) * yc.norm(dim=1) + 1e-8)).mean()
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        mu, _, y, _ = predict(model, data, *ev['dev'])
        dic = weekly_ic(mu, y, N)['ic']
        hist.append(round(dic, 5))
        if dic > best + 1e-5:
            best, bad = dic, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    res, save = dict(encoder=a.encoder, seed=a.seed, target='alpha', mu_loss=a.mu_loss, params=n_params,
                     epochs=len(hist), dev_ic_hist=hist, train_min=round((time.time() - t0) / 60, 2)), {}
    ev = dict(ev, train=data.points('train', [0]))
    for s in ('train', 'dev', 'val', 'test'):
        mu, _, y, _ = predict(model, data, *ev[s])
        save[f'{s}_alpha'] = mu.reshape(-1, N)
        if s != 'test':                                                     # test stays untouched
            res[s] = dict(weekly_ic(mu, y, N), alpha_cs_std=float(mu.reshape(-1, N).std(1).mean()))
    os.makedirs(OUT, exist_ok=True)
    tag = f'{a.encoder}{"_news" if a.news else ""}_alpha_{a.mu_loss}_s{a.seed}'
    np.savez_compressed(f'{OUT}/{tag}.npz', **save)
    torch.save(dict(state=best_state, mean=data.mean.cpu(), std=data.std.cpu(), args=vars(a)),
               f'data/processed/models/forecaster_{tag}.pt')
    C.log_run('data/processed/results/runs.jsonl', dict(script='forecaster.py', **vars(a), L=L, features=data.F), res)
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', default='gru')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--bs', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--target', default='vol', choices=['vol', 'alpha'])
    ap.add_argument('--mu_loss', default='mse', choices=['mse', 'ic'])
    ap.add_argument('--weeks_per_batch', type=int, default=4)
    ap.add_argument('--news', action='store_true')
    ap.add_argument('--opt', default='adam', choices=['adam', 'adamw'])
    a = ap.parse_args()
    torch.manual_seed(a.seed), np.random.seed(a.seed)
    dev = 'cuda'
    P = C.load_panel()
    N = P.univ.shape[1]
    data = Data(P, dev, news=a.news)
    tt, ti = data.points('train', range(5))
    data.fit_norm(tt, ti, seed=a.seed)
    ev = {s: data.points(s, [0]) for s in ('dev', 'val', 'test')}

    if a.target == 'alpha':
        return train_alpha(a, P, data, tt, ti, ev, dev)
    model = Encoder(a.encoder, data.F).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_opt(a, model)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    best, best_state, bad, t0, hist = np.inf, None, 0, time.time(), []
    for ep in range(a.epochs):
        for _ in range(a.steps):
            k = torch.randint(0, len(tt), (a.bs,), device=dev, generator=g)
            x, y, _ = data.batch(tt[k], ti[k])
            mu, s = model(x)
            loss = nll(mu, s, y.clamp(-0.5, 0.5))
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        mu, s, y, _ = predict(model, data, *ev['dev'])
        dnll = float((np.log(s) + 0.5 * ((np.clip(y, -0.5, 0.5) - mu) / s) ** 2).mean())
        hist.append(round(dnll, 5))
        if dnll < best - 1e-5:
            best, bad = dnll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)

    res, save = dict(encoder=a.encoder, seed=a.seed, params=n_params, epochs=len(hist), dev_nll_hist=hist,
                     train_min=round((time.time() - t0) / 60, 2)), {}
    for s in ('dev', 'val', 'test'):
        mu, sig, y, rv = predict(model, data, *ev[s])
        save[f'{s}_mu'], save[f'{s}_sigma'] = mu.reshape(-1, N), sig.reshape(-1, N)
        if s != 'test':                                                     # test stays untouched
            res[s] = weekly_metrics(mu, sig, y, rv, N)
    # reference: mu = 0, sigma = trailing 60-day vol * sqrt(5)
    for s in ('val',):
        t, i = ev[s]
        days = t[:, None] + torch.arange(-L + 1, 1, device=dev)[None, :]
        tv = (data.ret[days, i[:, None].expand_as(days)].std(1) * np.sqrt(C.H)).clamp(min=1e-3).cpu().numpy()
        _, _, y, rv = predict(model, data, t, i)
        res[f'{s}_trailing_vol_ref'] = weekly_metrics(np.zeros_like(tv), tv, y, rv, N)
        save[f'{s}_trailvol'] = tv.reshape(-1, N)
    os.makedirs(OUT, exist_ok=True)
    tag = f'{a.encoder}{"_news" if a.news else ""}_s{a.seed}'
    np.savez_compressed(f'{OUT}/{tag}.npz', **save)
    os.makedirs('data/processed/models', exist_ok=True)
    torch.save(dict(state=best_state, mean=data.mean.cpu(), std=data.std.cpu(), args=vars(a)),
               f'data/processed/models/forecaster_{tag}.pt')
    C.log_run('data/processed/results/runs.jsonl', dict(script='forecaster.py', **vars(a), L=L, features=data.F), res)
    print({k: v for k, v in res.items() if k not in ('dev',)})


if __name__ == '__main__':
    main()
