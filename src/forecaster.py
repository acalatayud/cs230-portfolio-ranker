"""Per-stock forecaster: 60-day window of daily features -> (mu, sigma) of the next 5-day log return.

Encoders (same inputs, heads, loss and budget): gru, lstm, transformer, cnn (causal dilated TCN).
Features per day (--inputs calc, the default): return, return minus SPY, log(high/low), log dollar volume minus
its 60-day window mean, SPY return, valid flag; with --news also FinBERT headline sentiment, log1p article count
and a has-news flag (news dated D assigned to the first trading day after D; see finbert_news.py).
--inputs raw replaces the calculated price and volume features by the raw window: log open, high, low and close
of every day relative to the window's last close, log dollar volume as a level, and the log SPY close relative to
its last value (build_candles.py; dividing by the last close is the one step that cannot be dropped: it removes
the price scale and the split adjustment of the files). --inputs both feeds the two sets together.
Standardized with training-split statistics. Optimizer: Adam (default) or AdamW (--opt).
Loss: Gaussian NLL  log(sigma) + (y - mu)^2 / (2 sigma^2).
Training samples: every decision week of the train split and the 4 trading days before it (same universe);
early stopping on dev NLL; validation metrics at the weekly decision dates.
Outputs: data/processed/forecasts/<encoder>_s<seed>.npz with mu, sigma (W, N) for dev, val and test weeks,
and a line in data/processed/results/runs.jsonl.
--target alpha trains a separate return model on the cross-sectionally demeaned 5-day log return with its own
loss (--mu_loss mse | ic) and dev-IC early stopping; see train_alpha.
Learning curves: after every epoch the loss and the rank IC are computed in eval mode on the decision weeks of
train, dev and val and saved with a figure to data/processed/results/curves/forecaster_<target>_<run>.csv/.png
(curves.py). --tag adds a suffix to every output name, so a run does not replace existing forecasts.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

import common as C
import curves as CV

L = 60
OUT = 'data/processed/forecasts'
CALC = ['return', 'return - SPY', 'log(high/low)', 'dollar volume vs window mean', 'SPY return']
RAW = ['close', 'open', 'high', 'low', 'dollar volume', 'SPY close']     # prices: log, relative to the last close


class Data:
    def __init__(self, P, dev, news=False, inputs='calc'):
        self.P, self.inputs = P, inputs
        to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        self.news = None
        if news:
            Z = np.load('data/processed/panel/news.npz')
            self.news = [to(Z['sent']), to(Z['lcount']), to(Z['has'])]
        self.names = (CALC if inputs != 'raw' else []) + (RAW if inputs != 'calc' else []) + ['valid'] + \
            (['sentiment', 'articles', 'has news'] if news else [])
        self.F = len(self.names)
        self.flags = [k for k, n in enumerate(self.names) if n in ('valid', 'has news')]   # stay 0/1
        if inputs != 'calc':
            Z = np.load('data/processed/panel/candle.npz')
            self.oc, self.hc, self.lc = to(Z['oc']), to(Z['hc']), to(Z['lc'])
            self.spy_csum = torch.cumsum(torch.cat([torch.zeros(1, device=dev), torch.log1p(to(P.spy_ret))]), 0)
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
        mdv = (ldv * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1)
        feats = []
        if self.inputs != 'raw':
            feats += [r, r - spy, self.lr[days, ii], (ldv - mdv) * ok, spy]
        if self.inputs != 'calc':
            c = self.csum[days + 1, ii] - self.csum[t + 1, i][:, None]          # log close / last close of the window
            feats += [c, c + self.oc[days, ii], c + self.hc[days, ii], c + self.lc[days, ii],
                      torch.where(ok > 0, ldv, mdv), self.spy_csum[days + 1] - self.spy_csum[t + 1][:, None]]
        feats.append(self.valid[days, ii])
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
        for f in self.flags:
            self.std[f], self.mean[f] = 1.0, 0.0                           # keep flags as 0/1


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


LOSS_NAME = {'vol': 'Loss: Gaussian negative log-likelihood of the 5-day return',
             'mse': 'Loss: squared error on the demeaned 5-day return / its variance',
             'ic': 'Loss: minus the within-week correlation with the demeaned 5-day return'}


def curve_rows(model, data, cv, N, a, epoch, batch_loss=np.nan):
    """One learning-curve row per split in cv: the training loss in eval mode on that split's decision weeks,
    and the weekly rank IC (volatility for the risk model, return for the return model)."""
    rows = []
    for s, (t, i) in cv.items():
        mu, sig, y, rv = predict(model, data, t, i)
        if a.target == 'vol':
            m = dict(loss=float((np.log(sig) + 0.5 * ((np.clip(y, -0.5, 0.5) - mu) / sig) ** 2).mean()),
                     vol_ic=float(np.mean([spearmanr(p, q)[0] for p, q in zip(sig.reshape(-1, N), rv.reshape(-1, N))])))
        else:
            Y, M = y.reshape(-1, N), mu.reshape(-1, N)
            yd = np.clip(Y - Y.mean(1, keepdims=True), -0.3, 0.3)
            if a.mu_loss == 'mse':
                loss = ((M - yd) ** 2).mean() / yd.var()
            else:
                mc, yc = M - M.mean(1, keepdims=True), yd - yd.mean(1, keepdims=True)
                loss = -((mc * yc).sum(1) / (np.linalg.norm(mc, axis=1) * np.linalg.norm(yc, axis=1) + 1e-8)).mean()
            m = dict(loss=float(loss), ic=weekly_ic(mu, y, N)['ic'])
        rows.append(dict(seed=a.seed, epoch=epoch, split=s, batch_loss=batch_loss if s == 'train' else np.nan, **m))
    return rows


def run_tag(a):
    """<encoder>[_news][_raw|_both][tag]: the name of a forecaster configuration in every output file."""
    return f'{a.encoder}{"_news" if a.news else ""}{"" if a.inputs == "calc" else "_" + a.inputs}{a.tag}'


def save_curves(rows, a, best_epoch):
    run = f'{a.target}_{run_tag(a)}_s{a.seed}'
    path = f'data/processed/results/curves/forecaster_{run}'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(rows)
    df['kept'] = df.epoch == best_epoch                      # the epoch whose weights are saved
    df.to_csv(path + '.csv', index=False)
    vol = a.target == 'vol'
    CV.forecaster_figure(df, path + '.png', f'Forecaster {run}: {"risk" if vol else "return"} model, {a.encoder}'
                         f'{" + news" if a.news else ""}, {a.inputs} inputs, early stopping on dev '
                         f'{"loss" if vol else "rank IC"}',
                         LOSS_NAME['vol' if vol else a.mu_loss],
                         [('vol_ic', 'Rank IC of forecast vs realized 5-day volatility')] if vol else
                         [('ic', 'Rank IC of forecast vs realized 5-day return')])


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
    cv = dict(train=data.points('train', [0]), dev=ev['dev'], val=ev['val'])
    curves, best_ep = curve_rows(model, data, cv, N, a, 0), 0
    for ep in range(a.epochs):
        tot = 0.0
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
            tot += loss.item()
        curves += curve_rows(model, data, cv, N, a, ep + 1, tot / a.steps)
        dic = curves[-2]['ic']                                               # dev row
        hist.append(round(dic, 5))
        if dic > best + 1e-5:
            best, bad, best_ep = dic, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    save_curves(curves, a, best_ep)
    res, save = dict(encoder=a.encoder, seed=a.seed, target='alpha', mu_loss=a.mu_loss, params=n_params,
                     epochs=len(hist), best_epoch=best_ep, dev_ic_hist=hist,
                     train_min=round((time.time() - t0) / 60, 2)), {}
    ev = dict(ev, train=data.points('train', [0]))
    for s in ('train', 'dev', 'val', 'test'):
        mu, _, y, _ = predict(model, data, *ev[s])
        save[f'{s}_alpha'] = mu.reshape(-1, N)
        if s != 'test':                                                     # test stays untouched
            res[s] = dict(weekly_ic(mu, y, N), alpha_cs_std=float(mu.reshape(-1, N).std(1).mean()))
    os.makedirs(OUT, exist_ok=True)
    tag = f'{run_tag(a)}_alpha_{a.mu_loss}_s{a.seed}'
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
    ap.add_argument('--tag', default='', help='suffix for every output name (keeps existing forecasts in place)')
    ap.add_argument('--inputs', default='calc', choices=['calc', 'raw', 'both'],
                    help='calculated daily features, the raw price window, or both')
    a = ap.parse_args()
    torch.manual_seed(a.seed), np.random.seed(a.seed)
    dev = 'cuda'
    P = C.load_panel()
    N = P.univ.shape[1]
    data = Data(P, dev, news=a.news, inputs=a.inputs)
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
    cv = dict(train=data.points('train', [0]), dev=ev['dev'], val=ev['val'])
    curves, best_ep = curve_rows(model, data, cv, N, a, 0), 0
    for ep in range(a.epochs):
        tot = 0.0
        for _ in range(a.steps):
            k = torch.randint(0, len(tt), (a.bs,), device=dev, generator=g)
            x, y, _ = data.batch(tt[k], ti[k])
            mu, s = model(x)
            loss = nll(mu, s, y.clamp(-0.5, 0.5))
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        curves += curve_rows(model, data, cv, N, a, ep + 1, tot / a.steps)
        dnll = curves[-2]['loss']                                            # dev row
        hist.append(round(dnll, 5))
        if dnll < best - 1e-5:
            best, bad, best_ep = dnll, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    save_curves(curves, a, best_ep)

    res, save = dict(encoder=a.encoder, seed=a.seed, params=n_params, epochs=len(hist), best_epoch=best_ep,
                     dev_nll_hist=hist, train_min=round((time.time() - t0) / 60, 2)), {}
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
    tag = f'{run_tag(a)}_s{a.seed}'
    np.savez_compressed(f'{OUT}/{tag}.npz', **save)
    os.makedirs('data/processed/models', exist_ok=True)
    torch.save(dict(state=best_state, mean=data.mean.cpu(), std=data.std.cpu(), args=vars(a)),
               f'data/processed/models/forecaster_{tag}.pt')
    C.log_run('data/processed/results/runs.jsonl', dict(script='forecaster.py', **vars(a), L=L, features=data.F), res)
    print({k: v for k, v in res.items() if k not in ('dev',)})


if __name__ == '__main__':
    main()
