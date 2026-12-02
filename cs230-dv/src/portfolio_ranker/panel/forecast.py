"""Deep risk and return forecasters on the panel, refit every year so every forecast is out of sample.

For each forecast year Y (2012 on): train on the weeks whose holding period ends before Y-1, early-stop on year
Y-1, forecast every week of Y. 3 seeds, averaged. The ranker, its walk-forward selection and the evaluation all
read these forecasts, so no stage ever sees an in-sample forecast (the main repo's forecast_train_weeks.py fed
the ranker in-sample sigmas for its training weeks).

Model (pooled over stocks and weeks; capacity lives here, where there are ~350k-700k samples):
  sequence  last 60 days: return (clipped +-0.3), return minus SPY, log high/low range, log dollar volume minus
            its 60-day mean, SPY return, valid flag, [+ FinBERT mean sentiment, log(1+count), has news]
  static    the week's stock features (panel/features.py: price, news, earnings), z-scored across stocks
  network   2-layer GRU (d=64, dropout 0.1) on the sequence, concatenated with a 32-unit MLP of the static
            features, then a linear head. About 40k parameters.
  risk      target RV = sum of squared daily log returns until the next decision, scaled to 5 days; loss QLIKE
            log s2 + RV / s2 (minimized at s2 = E[RV]); output weekly volatility sqrt(s2)
  return    two targets, one head each: the residual return until the next decision (about 1 week) and over the
            next 20 trading days (4 weeks). Residual = log return minus beta x SPY's, divided by the stock's
            60-day volatility, minus the mean of its industry (2-digit SIC, industries with 5+ stocks; else the
            universe mean), z-scored and clipped to +-4. Most of a raw weekly return is market and industry
            noise that no stock ranking can use; the 4-week label is less noisy and changes slowly, which
            lowers turnover. Loss: minus the mean within-week Pearson correlation, averaged over the two heads.
            A label is used only if its window ends by the first decision of the next block (fit -> early
            stopping year -> forecast year), so no 4-week label reaches into the year being forecast.
            Forecast = average of the two heads' cross-sectional z-scores.

The HAR model (ridge of log RV on log 5/20/60-day realized variance and market variance), refit the same way, is
the classical reference. Diagnostics per year: QLIKE and volatility rank IC (deep / HAR / trailing 20-day vol),
return rank IC.

  python -m portfolio_ranker.panel.forecast --panel ../data/processed/panel/panel_1000.npz \
      --news ../data/processed/panel/news.npz --earnings ../data/processed/earnings --out ../data/processed/forecasts
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn

from .data import H, Panel, load_panel, synthetic_panel
from .features import load_earnings, load_industry, load_news, stock_columns, week_features

log = logging.getLogger(__name__)
WINDOW = 60
FIRST_YEAR = 2012
LONG = 20                # trading days of the second return target


# ---------------------------------------------------------------- targets

def targets(P: Panel, w: int):
    """(N,) realized variance scaled to H days and (N,) demeaned log return over week w's holding period."""
    r, _ = P.fwd(w)
    lr = np.log1p(np.clip(r, -0.95, None))
    n = max(len(r), 1)
    rv = (lr ** 2).sum(0) * H / n
    ret = lr.sum(0)
    return rv.astype(np.float32), np.clip(ret - ret.mean(), -0.3, 0.3).astype(np.float32)


def _neutralize(y: np.ndarray, groups: np.ndarray | None, min_size: int = 5) -> np.ndarray:
    """y minus its industry mean (industries with at least min_size stocks; the others: the universe mean)."""
    out = y - y.mean()
    if groups is None:
        return out
    for g in np.unique(groups[groups >= 0]):
        m = groups == g
        if m.sum() >= min_size:
            out[m] = y[m] - y[m].mean()
    return out


def return_targets(P: Panel, w: int):
    """(2, N) residual-return targets of week w (holding period; next LONG days) and (2,) the day index where each
    label's window ends (-1: the window runs past the panel, target NaN)."""
    t, idx = int(P.dec_idx[w]), P.univ[w]
    r60, spy60 = P.ret[t - 59:t + 1][:, idx], P.spy_ret[t - 59:t + 1]
    beta = ((r60 - r60.mean(0)) * (spy60 - spy60.mean())[:, None]).mean(0) / (spy60.var() + 1e-12)
    vol = np.maximum(r60.std(0), 1e-3)
    sic = P.extra.get("sic2")
    groups = None if sic is None else sic[idx]
    out, ends = np.full((2, len(idx)), np.nan, np.float32), np.full(2, -1, np.int64)
    for k, n in enumerate((P.hold_len(w), LONG)):
        if n < 1 or t + n > len(P.days) - 1:
            continue
        lr = np.log1p(np.clip(P.ret[t + 1:t + 1 + n][:, idx], -0.95, None)).sum(0)
        spy = np.log1p(P.spy_ret[t + 1:t + 1 + n]).sum()
        y = _neutralize((lr - beta * spy) / (vol * np.sqrt(n)), groups)
        out[k] = np.clip(y / (y.std() + 1e-8), -4, 4)
        ends[k] = t + n
    return out, ends


# ---------------------------------------------------------------- HAR

def har_inputs(P: Panel, w: int) -> np.ndarray:
    t, idx = P.dec_idx[w], P.univ[w]
    lr2 = np.log1p(np.clip(P.ret[t - 59:t + 1][:, idx], -0.95, None)) ** 2
    spy2 = np.log1p(P.spy_ret[t - 19:t + 1]) ** 2
    feats = [np.log(lr2[-k:].mean(0) * H + 1e-8) for k in (5, 20, 60)]
    feats.append(np.full(len(idx), np.log(spy2.mean() * H + 1e-8)))
    return np.stack(feats, 1)


def har_forecasts(P: Panel, first_year: int = FIRST_YEAR) -> np.ndarray:
    """(W, T) weekly volatility from the HAR ridge, refit each year on weeks ending before it."""
    X = {w: har_inputs(P, w) for w in range(P.n_weeks)}
    Y = {w: np.log(targets(P, w)[0] + 1e-8) for w in range(P.n_weeks)}
    out = np.full((P.n_weeks, len(P.tickers)), np.nan, np.float32)
    last_year = P.date(P.n_weeks - 1).year
    for y in range(first_year, last_year + 1):
        fit = P.weeks_between(P.date(0), f"{y - 1}-12-31")
        pred = [w for w in range(P.n_weeks) if P.date(w).year == y]
        if len(fit) < 52 or not pred:
            continue
        Xf, Yf = np.concatenate([X[w] for w in fit]), np.concatenate([Y[w] for w in fit])
        m = Ridge(alpha=1.0).fit(Xf, Yf)
        s2 = float(np.var(Yf - m.predict(Xf)))
        for w in pred:
            out[w, P.univ[w]] = np.sqrt(np.exp(m.predict(X[w]) + s2 / 2))
    return out


def trailing_vol(P: Panel, w: int) -> np.ndarray:
    t, idx = P.dec_idx[w], P.univ[w]
    return P.ret[t - 19:t + 1][:, idx].std(0) * np.sqrt(H)


# ---------------------------------------------------------------- deep model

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


def train_one(data: WeekTensors, fit, dev, target: str, seed: int, max_epochs: int = 30, patience: int = 4,
              weeks_per_batch: int = 4, lr: float = 1e-3, fit_limit: int | None = None,
              dev_limit: int | None = None):
    """fit_limit / dev_limit: last day index a return label of the fit / dev weeks may reach (default: the first
    dev decision day / no limit beyond the panel)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_limit = int(data.P.dec_idx[dev[0]]) if fit_limit is None else fit_limit
    dev_limit = len(data.P.days) - 1 if dev_limit is None else dev_limit
    model = Forecaster(data.n_seq, data.static.shape[-1], n_out=1 if target == "risk" else 2).to(data.device)
    if target == "risk":                                   # start at the average weekly variance
        nn.init.constant_(model.head.bias, float(np.log(data.rv[fit].mean().item() + 1e-8)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def loss_of(weeks, limit):
        seq, static, rv, ret = data.batch(weeks)
        out = model(seq, static)
        if target == "risk":
            return qlike(out, rv.reshape(-1))
        ok = data.label_ok(weeks, limit)
        out = out.view(len(weeks), -1, 2)
        return 0.5 * (neg_ic(out[..., 0], ret[:, 0], ok[:, 0]) + neg_ic(out[..., 1], ret[:, 1], ok[:, 1]))

    @torch.no_grad()
    def dev_loss():
        model.eval()
        return float(np.mean([loss_of(dev[i:i + weeks_per_batch], dev_limit).item()
                              for i in range(0, len(dev), weeks_per_batch)]))

    best, best_state, bad, epochs_run = dev_loss(), {k: v.clone() for k, v in model.state_dict().items()}, 0, 0
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        order = rng.permutation(fit)
        for i in range(0, len(order), weeks_per_batch):
            loss = loss_of(order[i:i + weeks_per_batch], fit_limit)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        cur = dev_loss()
        if cur < best - 1e-5:
            best, bad, best_state = cur, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best, epochs_run


@torch.no_grad()
def predict(model, data: WeekTensors, weeks) -> list[np.ndarray]:
    """Per week (N,): the log variance, or for the return model the mean of its heads' cross-sectional z-scores."""
    outs = []
    for w in weeks:
        o = model(*data.batch([w])[:2]).float().cpu().numpy()
        if o.ndim == 2:
            o = ((o - o.mean(0)) / (o.std(0) + 1e-8)).mean(1)
        outs.append(o)
    return outs


def run_annual(P: Panel, use_news: bool, use_earnings: bool, seeds: int, device, first_year: int = FIRST_YEAR,
               last_year: int | None = None, max_epochs: int = 30):
    """(W, T) sigma and alpha forecasts, each year from models fit on earlier years; diagnostics rows."""
    data = WeekTensors(P, use_news, use_earnings, device)
    sigma = np.full((P.n_weeks, len(P.tickers)), np.nan, np.float32)
    alpha = np.full_like(sigma, np.nan)
    last_year = last_year or P.date(P.n_weeks - 1).year
    diag = []
    for y in range(first_year, last_year + 1):
        fit = P.weeks_between(P.date(0), f"{y - 2}-12-31")
        dev = P.weeks_between(f"{y - 1}-01-01", f"{y - 1}-12-31")
        pred = np.array([w for w in range(P.n_weeks) if P.date(w).year == y])
        if len(fit) < 40 or len(dev) < 20 or not len(pred):
            continue
        data.fit_scaler(fit)
        t0 = time.time()
        for target, store in (("risk", sigma), ("return", alpha)):
            outs = []
            for s in range(seeds):
                model, best, epochs = train_one(data, fit, dev, target, seed=s, max_epochs=max_epochs,
                                                fit_limit=int(P.dec_idx[dev[0]]), dev_limit=int(P.dec_idx[pred[0]]))
                outs.append(predict(model, data, pred))
                diag.append(dict(year=y, target=target, seed=s, epochs=epochs, dev_loss=best,
                                 train_weeks=len(fit), dev_weeks=len(dev)))
            for k, w in enumerate(pred):
                v = np.mean([o[k] for o in outs], axis=0)
                store[w, P.univ[w]] = np.sqrt(np.exp(v)) if target == "risk" else v
        log.info("[forecast] %d: fit %d weeks, dev %d, forecast %d (%.0fs)", y, len(fit), len(dev), len(pred),
                 time.time() - t0)
    return sigma, alpha, pd.DataFrame(diag)


def evaluate(P: Panel, sigma: np.ndarray, alpha: np.ndarray | None, har: np.ndarray,
             until: int = 2020) -> pd.DataFrame:
    """Per year up to `until` (the test years are not scored before the test run): QLIKE and volatility rank IC
    of deep / HAR / trailing vol, and the return rank IC."""
    rows = []
    for w in range(P.n_weeks):
        idx = P.univ[w]
        if P.date(w).year > until:
            continue
        if not np.isfinite(sigma[w, idx]).all():
            continue
        rv, ret = targets(P, w)
        row = dict(year=P.date(w).year, week=w)
        for name, s in (("deep", sigma[w, idx]), ("har", har[w, idx]), ("trailing", trailing_vol(P, w))):
            s2 = np.maximum(s, 1e-4) ** 2
            row[f"qlike_{name}"] = float(np.mean(np.log(s2) + rv / s2))
            row[f"vol_ic_{name}"] = float(spearmanr(s, np.sqrt(rv)).statistic)
        if alpha is not None and np.isfinite(alpha[w, idx]).all():
            row["return_ic"] = float(spearmanr(alpha[w, idx], ret).statistic)       # against the raw return
            resid = return_targets(P, w)[0][0]
            if np.isfinite(resid).all():
                row["residual_ic"] = float(spearmanr(alpha[w, idx], resid).statistic)
        rows.append(row)
    df = pd.DataFrame(rows)
    g = df.groupby("year").mean(numeric_only=True).drop(columns="week")
    if "return_ic" in df:
        g["return_ic_t"] = df.groupby("year")["return_ic"].apply(lambda x: x.mean() / (x.std() + 1e-12)
                                                                  * np.sqrt(len(x)))
    return g.reset_index()


def save(path: Path, P: Panel, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dates=P.days[P.dec_idx].to_numpy(), tickers=P.tickers, **arrays)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, default=Path("../data/processed/panel/panel_1000.npz"))
    ap.add_argument("--news", type=Path, default=None, help="news.npz (FinBERT features); omit for price only")
    ap.add_argument("--earnings", type=Path, default=None, help="directory with announcements.csv / sue.csv")
    ap.add_argument("--industry", type=Path, default=None,
                    help="industry.csv for the return targets (default: the one in --earnings, if given)")
    ap.add_argument("--out", type=Path, default=Path("../data/processed/forecasts"))
    ap.add_argument("--tag", default=None, help="file name tag (default: from the inputs used)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--first-year", type=int, default=FIRST_YEAR)
    ap.add_argument("--last-year", type=int, default=None, help="default: the panel's last year (includes test)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--har-only", action="store_true", help="only the HAR reference (CPU, minutes)")
    ap.add_argument("--score-until", type=int, default=2020,
                    help="last year scored in <tag>_scores.csv (2023 only after the test run)")
    ap.add_argument("--synthetic", action="store_true", help="fake panel, to check the code runs")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = a.device if a.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    P = synthetic_panel() if a.synthetic else load_panel(a.panel)
    if a.news:
        load_news(P, a.news)
    if a.earnings:
        load_earnings(P, a.earnings)
    industry = a.industry or (a.earnings / "industry.csv" if a.earnings else None)
    if industry is not None and industry.exists():
        share = load_industry(P, industry)
        log.info("[forecast] industry codes for %.0f%% of the universe: return targets are industry-neutral",
                 100 * share)
    else:
        log.warning("[forecast] no industry codes (--industry): return targets are market-neutral only")
    a.out.mkdir(parents=True, exist_ok=True)
    har = har_forecasts(P, a.first_year)
    save(a.out / "har.npz", P, sigma=har)
    log.info("[forecast] HAR saved to %s", a.out / "har.npz")
    if a.har_only:
        return
    tag = a.tag or "deep_" + "_".join(["price"] + (["news"] if a.news else []) + (["earn"] if a.earnings else []))
    log.info("[forecast] %s on %s: %d stock features %s", tag, device, len(stock_columns(bool(a.news),
             bool(a.earnings), False)), stock_columns(bool(a.news), bool(a.earnings), False))
    sigma, alpha, diag = run_annual(P, bool(a.news), bool(a.earnings), a.seeds, device, a.first_year, a.last_year,
                                    a.max_epochs)
    save(a.out / f"{tag}.npz", P, sigma=sigma, alpha=alpha)
    diag.to_csv(a.out / f"{tag}_training.csv", index=False)
    scores = evaluate(P, sigma, alpha, har, a.score_until)
    scores.to_csv(a.out / f"{tag}_scores.csv", index=False)
    log.info("[forecast] saved %s\n%s", a.out / f"{tag}.npz", scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
