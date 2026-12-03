"""Inputs of the rankers, per fold, built once and cached: data/processed/experiments/feat_<fold>.npz.

Everything is known at the close of the decision day t = dec_idx[w] (FRED series are taken from day t-1).
Per split s in train/dev/val of the fold (W weeks, N = 500 stocks, G = 4 investors):
    <s>_weeks   (W,)        week indices into the panel
    <s>_z       (W,N,9)     ranker.stock_features: the 9 trailing features, z-scored across the week's universe
    <s>_ms      (W,13)      market state, raw (MS_NAMES); standardized later with the fitted training weeks
    <s>_bg      (G,W,6)     the baseline portfolio's own diagnostics for each investor, raw (BG_NAMES)
    <s>_bg2     (G,W,9)     more diagnostics of the baseline's path (BG2_NAMES): the risk miss over 26 and 52
                            weeks and exponentially weighted (half-life 8 weeks), its downside version (twice
                            the squared negative daily returns over forecast variance, 13 weeks), the 13-week
                            miss averaged over the four investors, the same ratio for single stocks (squared
                            returns of the universe over squared forecast volatilities), and the baseline
                            portfolio's concentration, log number of positions and turnover this week
    <s>_bg3     (G,W,4)     how much the baseline's portfolio leans on estimated correlations, known at the
                            decision with no lag (BG3_NAMES): the log of the portfolio's variance under a
                            covariance with the correlations shrunk half-way (curse50) or all the way
                            (curse100) to one common value (the universe's average correlation), over the
                            variance the optimiser used; the average sample correlation among the holdings
                            (corr_port) and how far it is below the universe's average (corr_gap)
    <s>_fc      (W,N,2)     the fold's forecasts, z-scored across the universe: log sigma (risk model), alpha
    <s>_news    (W,N,3)     last 5 trading days: mean FinBERT sentiment of days with news, mean log1p(articles),
                            share of days with news (news dated D sits on the first trading day after D)
    <s>_r, <s>_rf           next-week daily returns (W,5,N) and risk-free (W,5): targets, never inputs
The "risk miss" columns of bg compare what the baseline's portfolio realized with what its covariance forecast
over the last 13 / 4 / 1 weeks, using only daily returns up to day t (weeks are 4 or 5 trading days apart and
the holding period is 5, so the last day of the previous week can fall after t and is left out).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import baselines as B
import common as C
import folds as FD
import ranker as R

MS_NAMES = ['spy_vol20', 'spy_ret20', 'stock_vol60', 'spy_vol60', 'spy_ret5', 'spy_dd252', 'avg_corr60',
            'xs_disp20', 'log_vix', 'vix_chg5', 'vix_over_rv', 't10y2y', 'dgs3mo']
BG_NAMES = ['base_invested', 'base_fvol', 'miss13', 'miss4', 'miss1', 'base_rvol13']
BG2_NAMES = ['miss26', 'miss52', 'missew', 'dmiss13', 'miss13_pool', 'smiss13', 'base_hhi', 'base_npos',
             'base_turn']                # a separate input, so bg stays as it was
BG3_NAMES = ['curse50', 'curse100', 'corr_port', 'corr_gap']   # known at the decision, no lag
FRED = '/data/raw/fred' if os.path.isdir('/data/raw/fred') else 'data/raw/fred'


def fred_daily(P, name):
    """A FRED series on the panel's trading days, forward-filled, lagged one trading day."""
    s = pd.read_csv(f'{FRED}/{name}.csv', na_values=['.', ''])
    s = pd.Series(s[name].to_numpy(float), index=pd.to_datetime(s['observation_date'])).dropna()
    v = s.reindex(s.index.union(P.days)).ffill().reindex(P.days).to_numpy()
    return np.concatenate([[np.nan], v[:-1]])


def market_state(P, w, fred):
    t, idx = P.dec_idx[w], P.univ[w]
    m = R.market_features(P, w)
    spy60, spy252 = P.spy_ret[t - 59:t + 1], P.spy_ret[t - 251:t + 1]
    r60 = P.ret[t - 59:t + 1][:, idx]
    cum = np.cumsum(np.log1p(spy252))
    vix = fred['VIXCLS']
    return np.array([m[0], m[1], m[2], spy60.std() * np.sqrt(252), np.log1p(P.spy_ret[t - 4:t + 1]).sum(),
                     cum[-1] - cum.max(), r60.mean(1).var() / (r60.var(0).mean() + 1e-12),
                     np.log1p(P.ret[t - 19:t + 1][:, idx]).sum(0).std(), np.log(vix[t]), np.log(vix[t] / vix[t - 5]),
                     np.log(vix[t] / (100 * m[0] + 1e-6)), fred['T10Y2Y'][t], fred['DGS3MO'][t]], np.float32)


def news_features(P, w, Z):
    t, idx = P.dec_idx[w], P.univ[w]
    sent, lc, has = (Z[k][t - 4:t + 1][:, idx] for k in ('sent', 'lcount', 'has'))
    n = has.sum(0)
    return np.stack([(sent * has).sum(0) / np.maximum(n, 1), lc.mean(0), n / 5], 1).astype(np.float32)


def zs(a):
    return np.clip((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8), -4, 4).astype(np.float32)


def base_diagnostics(P, fold, base, weeks_by_split, sig_by_split):
    """bg (G, W, 6) per split. The baseline's path over the fold's weeks: forecast variance x'Sigma x of every
    week's portfolio, its realized daily returns, and their ratio over trailing windows cut at the decision day."""
    order = [(s, k, w) for s in ('train', 'dev', 'val') for k, w in enumerate(weeks_by_split[s])]
    fac = {w: B.lw_factor(B.trailing(P, w), vol=sig_by_split[s][k]) for s, k, w in order}
    out = {s: np.zeros((len(C.GAMMAS), len(weeks_by_split[s]), len(BG_NAMES)), np.float32) for s in weeks_by_split}
    for gi, g in enumerate(C.GAMMAS):
        fvar, days, r2, inv = {}, {}, {}, {}
        for s, k, w in order:
            x = base[f'{s}_g{g}_x'][k].astype(np.float64)
            A, b = fac[w]
            fvar[w] = float(((A @ x) ** 2).sum() + ((b * x) ** 2).sum())           # weekly variance forecast
            r, rf = P.fwd(w)
            r2[w] = C.hold_week(x, r, rf)[0] ** 2
            days[w], inv[w] = P.dec_idx[w] + 1 + np.arange(C.H), x.sum()
        for s, k, w in order:
            t, row = P.dec_idx[w], [inv[w], 0.5 * np.log(fvar[w] + 1e-12)]
            for n in (13, 4, 1):
                rs = fs = nd = 0.0
                for v in range(w - n, w):
                    if v in fvar:
                        ok = days[v] <= t
                        rs, fs, nd = rs + r2[v][ok].sum(), fs + fvar[v] / C.H * ok.sum(), nd + ok.sum()
                row.append(np.log((rs + 1e-10) / (fs + 1e-10)) if nd >= min(5, 4 * n) else 0.0)
                if n == 13:
                    rv = 0.5 * np.log(rs / nd * C.H + 1e-12) if nd >= 5 else row[1]
            out[s][gi, k] = row + [rv]
    return out


def base_diagnostics2(P, fold, base, weeks_by_split, sig_by_split):
    """bg2 (G, W, 9) per split: see BG2_NAMES and the module docstring. Same timing rule as base_diagnostics:
    only daily returns up to the decision day are used."""
    order = [(s, k, w) for s in ('train', 'dev', 'val') for k, w in enumerate(weeks_by_split[s])]
    fac = {w: B.lw_factor(B.trailing(P, w), vol=sig_by_split[s][k]) for s, k, w in order}
    days = {w: P.dec_idx[w] + 1 + np.arange(C.H) for _, _, w in order}
    sr2 = {w: (P.fwd(w)[0] ** 2).mean(1) for _, _, w in order}                      # (H,) mean over stocks
    sf = {w: float((sig_by_split[s][k] ** 2).mean()) for s, k, w in order}          # weekly, mean over stocks
    G = len(C.GAMMAS)
    out = {s: np.zeros((G, len(weeks_by_split[s]), len(BG2_NAMES)), np.float32) for s in weeks_by_split}
    lam = 0.5 ** (1 / 8)

    def ratio(w, n, num, den, weight=None):
        t, rs, fs, nd = P.dec_idx[w], 0.0, 0.0, 0
        for v in range(w - n, w):
            if v in den:
                ok = days[v] <= t
                c = 1.0 if weight is None else weight ** (w - 1 - v)
                rs, fs, nd = rs + c * num[v][ok].sum(), fs + c * den[v] / C.H * ok.sum(), nd + ok.sum()
        return np.log((rs + 1e-10) / (fs + 1e-10)) if nd >= 5 else 0.0

    miss13 = {}
    for gi, g in enumerate(C.GAMMAS):
        fvar, r2, d2, stat = {}, {}, {}, {}
        for s, k, w in order:
            x = base[f'{s}_g{g}_x'][k].astype(np.float64)
            h = base[f'{s}_g{g}_h'][k].astype(np.float64)
            A, b = fac[w]
            fvar[w] = float(((A @ x) ** 2).sum() + ((b * x) ** 2).sum())
            R = C.hold_week(x, *P.fwd(w))[0]
            r2[w], d2[w] = R ** 2, 2 * np.minimum(R, 0) ** 2
            tot = x.sum()
            stat[w] = [(x ** 2).sum() / (tot ** 2 + 1e-12), np.log((x > 1e-4).sum() + 1.0), np.abs(x - h).sum()]
        for s, k, w in order:
            miss13[gi, w] = ratio(w, 13, r2, fvar)
            out[s][gi, k] = [ratio(w, 26, r2, fvar), ratio(w, 52, r2, fvar), ratio(w, 52, r2, fvar, lam),
                             ratio(w, 13, d2, fvar), 0.0, ratio(w, 13, sr2, sf)] + stat[w]
    for s, k, w in order:
        out[s][:, k, BG2_NAMES.index('miss13_pool')] = np.mean([miss13[gi, w] for gi in range(G)])
    return out


def curse_features(P, fold, base, weeks_by_split, sig_by_split):
    """bg3 (G, W, 4) per split: see BG3_NAMES. An optimiser that chooses among 500 stocks with correlations
    estimated from 252 days favours stocks whose correlations look low by chance; under a covariance that trusts
    those correlations less, the same portfolio has a higher variance. The ratio is an ex-ante measure of how
    much the baseline's risk forecast for its own portfolio is likely to be too low."""
    from sklearn.covariance import ledoit_wolf_shrinkage
    out = {s: np.zeros((len(C.GAMMAS), len(weeks_by_split[s]), len(BG3_NAMES)), np.float32) for s in weeks_by_split}
    for s in ('train', 'dev', 'val'):
        for k, w in enumerate(weeks_by_split[s]):
            X = B.trailing(P, w)
            n, N = X.shape
            Xc = X - X.mean(0)
            Z = Xc / (Xc.std(0) + 1e-8)
            delta = ledoit_wolf_shrinkage(Z, assume_centered=True)
            rho = ((Z.sum(1) ** 2).sum() / n - (Z ** 2).sum() / n) / (N * (N - 1))      # average pairwise correlation
            for gi, g in enumerate(C.GAMMAS):
                y = sig_by_split[s][k].astype(np.float64) * base[f'{s}_g{g}_x'][k].astype(np.float64)
                q, d, t = ((Z @ y) ** 2).sum() / n, (y ** 2).sum(), y.sum() ** 2
                lw = (1 - delta) * q + delta * d                                         # what the optimiser used
                cc = rho * t + (1 - rho) * d                                             # one common correlation
                cp = (q - d) / (t - d + 1e-12)
                out[s][gi, k] = [np.log((0.5 * q + 0.5 * cc + 1e-12) / (lw + 1e-12)), np.log((cc + 1e-12) / (lw + 1e-12)),
                                 cp, rho - cp]
    return out


def build(fold):
    P = C.load_panel()
    weeks = FD.fold_weeks(P, fold)
    base = np.load(FD.base_path(fold))
    fred = {k: fred_daily(P, k) for k in ('VIXCLS', 'T10Y2Y', 'DGS3MO')}
    Z = np.load('data/processed/panel/news.npz')
    fc = {s: FD.fold_forecasts(fold, s) for s in weeks}
    save = {}
    for s, ws in weeks.items():
        assert (base[f'{s}_g{C.GAMMAS[0]}_weeks'] == ws).all()
        fw = [P.fwd(w) for w in ws]
        save[f'{s}_weeks'] = ws
        save[f'{s}_z'] = np.stack([R.stock_features(P, w) for w in ws])
        save[f'{s}_ms'] = np.stack([market_state(P, w, fred) for w in ws])
        save[f'{s}_fc'] = np.stack([zs(np.log(fc[s]['sigma'])), zs(fc[s]['alpha'])], -1)
        save[f'{s}_news'] = np.stack([news_features(P, w, Z) for w in ws])
        save[f'{s}_r'], save[f'{s}_rf'] = np.stack([f[0] for f in fw]), np.stack([f[1] for f in fw])
    bg = base_diagnostics(P, fold, base, weeks, {s: fc[s]['sigma'] for s in weeks})
    bg2 = base_diagnostics2(P, fold, base, weeks, {s: fc[s]['sigma'] for s in weeks})
    bg3 = curse_features(P, fold, base, weeks, {s: fc[s]['sigma'] for s in weeks})
    for s in weeks:
        save[f'{s}_bg'], save[f'{s}_bg2'], save[f'{s}_bg3'] = bg[s], bg2[s], bg3[s]
        assert all(np.isfinite(save[f'{s}_{k}']).all() for k in ('z', 'ms', 'bg', 'bg2', 'bg3', 'fc', 'news')), (fold, s)
    path = f'{FD.EXP_DATA}/feat_{fold}.npz'
    if os.path.exists(path):                 # a rebuild adds arrays; what jobs have already used stays byte for byte
        old = np.load(path)                  # (a recomputation differs in the last float digits with the BLAS threads)
        for k in old.files:
            assert old[k].shape == save[k].shape and np.allclose(old[k], save[k], rtol=1e-3, atol=1e-4), (fold, k)
            save[k] = old[k]
    np.savez_compressed(path + '.tmp.npz', **save)
    os.replace(path + '.tmp.npz', path)                       # atomic: running jobs never see a partial file
    print(fold, {k: v.shape for k, v in save.items() if k.startswith('val_')}, file=sys.stderr)


if __name__ == '__main__':
    for f in sys.argv[1:] or FD.ALL_FOLDS:
        build(f)
