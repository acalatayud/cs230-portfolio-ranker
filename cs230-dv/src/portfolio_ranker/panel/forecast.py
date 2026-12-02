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

Network and inputs: panel/forecasters.py; targets: panel/targets.py. Run through build_forecasts.py:

  python build_forecasts.py --model_dir experiments/forecasters/deep_price_news_earn --device mps
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn

from ..utils import save_net
from .config import FIRST_FORECAST_YEAR, resolve
from .data import H, Panel, load_panel, synthetic_panel
from .features import load_earnings, load_industry, load_news, stock_columns
from .forecasters import WINDOW, Forecaster, WeekTensors, neg_ic, qlike
from .params import PanelForecastParams
from .targets import LONG, return_targets, targets

log = logging.getLogger(__name__)
FIRST_YEAR = FIRST_FORECAST_YEAR

__all__ = ["FIRST_YEAR", "LONG", "WINDOW", "Forecaster", "WeekTensors", "build", "evaluate", "har_forecasts",
           "neg_ic", "predict", "qlike", "return_targets", "run_annual", "targets", "train_one", "trailing_vol"]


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


# ---------------------------------------------------------------- deep forecasters (network: panel/forecasters.py)

def train_one(data: WeekTensors, fit, dev, target: str, seed: int, max_epochs: int = 30, patience: int = 4,
              weeks_per_batch: int = 4, lr: float = 1e-3, fit_limit: int | None = None,
              dev_limit: int | None = None, hidden: int = 64, dropout: float = 0.1):
    """fit_limit / dev_limit: last day index a return label of the fit / dev weeks may reach (default: the first
    dev decision day / no limit beyond the panel)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_limit = int(data.P.dec_idx[dev[0]]) if fit_limit is None else fit_limit
    dev_limit = len(data.P.days) - 1 if dev_limit is None else dev_limit
    model = Forecaster(data.n_seq, data.static.shape[-1], d=hidden, dropout=dropout,
                       n_out=1 if target == "risk" else 2).to(data.device)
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
               last_year: int | None = None, max_epochs: int = 30, *, seed: int = 0, patience: int = 4,
               weeks_per_batch: int = 4, lr: float = 1e-3, hidden: int = 64, dropout: float = 0.1,
               save_dir: Path | None = None, return_forecast: bool = True):
    """(W, T) sigma and alpha forecasts (alpha None without return_forecast), each year from models fit on earlier
    years; diagnostics rows. Model k of a year uses seed + k; with save_dir, each is saved as
    <save_dir>/<year>/<target>_s<seed>.pt."""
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
        for target, store in (("risk", sigma), ("return", alpha))[:2 if return_forecast else 1]:
            outs = []
            for s in range(seed, seed + seeds):
                model, best, epochs = train_one(data, fit, dev, target, seed=s, max_epochs=max_epochs,
                                                fit_limit=int(P.dec_idx[dev[0]]), dev_limit=int(P.dec_idx[pred[0]]),
                                                patience=patience, weeks_per_batch=weeks_per_batch, lr=lr,
                                                hidden=hidden, dropout=dropout)
                if save_dir is not None:
                    save_net(model, Path(save_dir) / str(y), f"{target}_s{s}.pt", year=y, target=target, seed=s,
                             dev_loss=best, epochs=epochs)
                outs.append(predict(model, data, pred))
                diag.append(dict(year=y, target=target, seed=s, epochs=epochs, dev_loss=best,
                                 train_weeks=len(fit), dev_weeks=len(dev)))
            for k, w in enumerate(pred):
                v = np.mean([o[k] for o in outs], axis=0)
                store[w, P.univ[w]] = np.sqrt(np.exp(v)) if target == "risk" else v
        log.info("[forecast] %d: fit %d weeks, dev %d, forecast %d (%.0fs)", y, len(fit), len(dev), len(pred),
                 time.time() - t0)
    return sigma, (alpha if return_forecast else None), pd.DataFrame(diag)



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


def build(params: PanelForecastParams, model_dir: Path, root: Path, device: str) -> pd.DataFrame | None:
    """Fit the HAR reference and (unless params.har_only) the deep forecasters; write the forecast files under the
    data root and the training table, scores and checkpoints in model_dir. Returns the per-year scores."""
    P = synthetic_panel() if params.synthetic else load_panel(resolve(params.panel, root))
    news, earnings = resolve(params.news, root), resolve(params.earnings, root)
    if news:
        load_news(P, news)
    if earnings:
        load_earnings(P, earnings)
    industry = resolve(params.industry, root) or (earnings / "industry.csv" if earnings else None)
    if industry is not None and industry.exists():
        share = load_industry(P, industry)
        log.info("[forecast] industry codes for %.0f%% of the universe: return targets are industry-neutral",
                 100 * share)
    else:
        log.warning("[forecast] no industry codes (industry): return targets are market-neutral only")
    har_path = resolve(params.har_output, root)
    har = har_forecasts(P, params.first_year)
    save(har_path, P, sigma=har)
    log.info("[forecast] HAR saved to %s", har_path)
    if params.har_only:
        return None
    out = resolve(params.output_path(), root)
    cols = stock_columns(bool(news), bool(earnings), False)
    log.info("[forecast] %s on %s: %d stock features %s", params.tag(), device, len(cols), cols)
    sigma, alpha, diag = run_annual(P, bool(news), bool(earnings), params.seeds, device, params.first_year,
                                    params.last_year, params.max_epochs, seed=params.seed, patience=params.patience,
                                    weeks_per_batch=params.weeks_per_batch, lr=params.lr, hidden=params.hidden,
                                    dropout=params.dropout, save_dir=Path(model_dir) / "checkpoints",
                                    return_forecast=params.return_forecast)
    save(out, P, sigma=sigma, **({"alpha": alpha} if alpha is not None else {}))
    diag.to_csv(Path(model_dir) / "forecast_training.csv", index=False)
    scores = evaluate(P, sigma, alpha, har, params.score_until)
    scores.to_csv(Path(model_dir) / "forecast_scores.csv", index=False)
    log.info("[forecast] saved %s\n%s", out, scores.round(4).to_string(index=False))
    return scores
