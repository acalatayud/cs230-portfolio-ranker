"""Turn raw data into one row per (decision date, stock) with features,
labels and a split, plus the daily windows used by the sequence model.

Leakage rules followed here:
  * features at date t only use data up to the close of t;
  * labels are the return/volatility over the next HORIZON trading days;
  * a week is kept in a split only if its label window ends inside that split;
    a random 10% of training weeks is set aside as 'train_dev' (diagnostics only);
  * time-series normalization statistics come from the training split only;
    cross-sectional ranks use only the stocks on the same date.

Targets:
  * fwd_alpha : next-week log return minus that week's average over the universe.
                The return models predict this. Strategies only use forecasts to
                choose between stocks, and the market move common to all stocks
                is mostly noise that a 37-stock model cannot time.
  * fwd_rv    : next-week realized variance (sum of squared daily log returns),
                the target of the risk model.
"""
import numpy as np
import pandas as pd

from .config import HORIZON, MARKET, SEED, SPLITS, TAGS, TRAIN_DEV_FRACTION, UNIVERSE, WINDOW

# Stock-level signals, ranked within each week (classic short-term reversal, momentum,
# low-volatility, beta, lottery and 52-week-high effects).
TAB_FEATURES = ["mom5", "mom20", "mom60", "mom12_1", "vol20", "vol60", "beta60", "max20",
                "dist_high", "sec_mom20", "volume_z"]
# Same value for every stock on a date; z-scored over time so trees can learn regime interactions.
MARKET_FEATURES = ["mkt_mom20", "mkt_vol20", "vix", "t10y"]
# Risk model inputs (HAR-style: short, medium and long realized volatility plus market risk).
RISK_FEATURES = ["lrv5", "lrv20", "lrv60", "lmkt_rv20", "lvix", "beta60"]
NEWS_FEATURES = ["sent5", "news5", "has_news"]
SEQ_FEATURES = ["ret", "excess", "volume_z", "mkt_ret"]


def _decision_dates(index):
    """Last trading day of every week."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("W-FRI")).last().to_numpy())


def _stack(wide, dates, stocks, name):
    out = wide.loc[dates, stocks].stack()
    out.index.names = ["date", "ticker"]
    return out.rename(name)


def build_dataset(close, volume, fred, sentiment=None):
    """Returns (rows, daily) where rows has one line per (date, ticker)."""
    close = close.sort_index().ffill(limit=5)
    stocks = [t for t in UNIVERSE if t in close.columns and close[t].notna().any()]
    logp = np.log(close)
    ret = logp.diff()
    mkt = ret[MARKET]
    fred = fred.reindex(close.index).ffill()

    lv = np.log(volume.reindex(close.index).replace(0, np.nan))
    volume_z = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    r2 = ret ** 2
    rv = {n: r2.rolling(n).mean() * HORIZON for n in (5, 20, 60)}      # weekly-scaled realized variance
    cov60 = ret.mul(mkt, axis=0).rolling(60).mean() - ret.rolling(60).mean().mul(mkt.rolling(60).mean(), axis=0)

    wide = {
        "mom5": logp - logp.shift(5),
        "mom20": logp - logp.shift(20),
        "mom60": logp - logp.shift(60),
        "mom12_1": logp.shift(21) - logp.shift(252),                   # 12-month momentum, skipping the last month
        "vol20": ret.rolling(20).std() * np.sqrt(HORIZON),              # trailing weekly volatility
        "vol60": ret.rolling(60).std() * np.sqrt(HORIZON),
        "beta60": cov60.div(mkt.rolling(60).var(ddof=0), axis=0),
        "max20": ret.rolling(20).max(),
        "dist_high": logp - logp.rolling(252).max(),                    # distance from the 52-week high
        "volume_z": volume_z,
        "lrv5": 0.5 * np.log(rv[5].clip(lower=1e-8)),
        "lrv20": 0.5 * np.log(rv[20].clip(lower=1e-8)),
        "lrv60": 0.5 * np.log(rv[60].clip(lower=1e-8)),
        # labels: next HORIZON trading days
        "fwd_log": logp.shift(-HORIZON) - logp,
        "fwd_vol": ret.rolling(HORIZON).std().shift(-HORIZON) * np.sqrt(HORIZON),
        "fwd_rv": r2.rolling(HORIZON).sum().shift(-HORIZON),
    }

    dates = _decision_dates(close.index)
    first = min(pd.Timestamp(start) for start, _ in SPLITS.values())
    dates = dates[(dates >= first) & (dates <= pd.Timestamp(SPLITS["test"][1]))]
    rows = pd.concat([_stack(w, dates, stocks, k) for k, w in wide.items()], axis=1).reset_index()

    market = pd.DataFrame({
        "mkt_mom20": wide["mom20"][MARKET], "mkt_vol20": wide["vol20"][MARKET],
        "lmkt_rv20": wide["lrv20"][MARKET],
        "vix": fred["vix"], "lvix": np.log(fred["vix"].clip(lower=1.0)), "t10y": fred["t10y"],
        "cash_ret": cash_rate(fred, close.index) * HORIZON,   # this week's return on cash (known in advance)
    }).loc[dates]
    rows = rows.merge(market, left_on="date", right_index=True, how="left")

    if sentiment is not None:
        rows = rows.merge(_news_features(sentiment, close.index, dates, stocks), on=["date", "ticker"], how="left")
        rows[NEWS_FEATURES] = rows[NEWS_FEATURES].fillna(0.0)

    rows["fwd_ret"] = np.expm1(rows["fwd_log"])        # simple return for the backtest
    rows["sector"] = rows["ticker"].map(UNIVERSE)
    rows["tags"] = rows["ticker"].map(lambda t: ",".join(TAGS.get(t, [])))
    rows["sec_mom20"] = rows["mom20"] - rows.groupby(["date", "sector"])["mom20"].transform("mean")
    rows["split"] = _assign_splits(rows["date"], close.index)
    rows = rows[rows["split"].notna()].dropna(
        subset=["fwd_log", "fwd_vol", "fwd_rv", "mom60", "mom12_1", "dist_high"]).reset_index(drop=True)
    rows["fwd_alpha"] = rows["fwd_log"] - rows.groupby("date")["fwd_log"].transform("mean")

    daily = pd.DataFrame({
        "ret": ret[stocks].stack(),
        "excess": ret[stocks].sub(mkt, axis=0).stack(),
        "volume_z": volume_z[stocks].stack(),
    })
    daily.index.names = ["date", "ticker"]
    daily = daily.reset_index().merge(mkt.rename("mkt_ret"), left_on="date", right_index=True)
    return rows, daily


def cash_rate(fred, trading_days):
    """Daily return on cash: the federal funds rate, lagged one day (it is published the next morning)."""
    return (fred["fedfunds"].reindex(trading_days).ffill().shift(1) / 100 / 252).fillna(0.0)


def _assign_splits(dates, trading_days):
    """Split label per row. train/dev/val/test are chronological and drop weeks whose
    label window crosses a split end (purge gap). A random TRAIN_DEV_FRACTION of the
    training weeks becomes 'train_dev' (CS230 train-dev set, diagnostics only)."""
    pos = pd.Series(np.arange(len(trading_days)), index=trading_days)
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (start, end) in SPLITS.items():
        last = pos[trading_days[trading_days <= pd.Timestamp(end)][-1]]
        ok = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)) & (dates.map(pos) + HORIZON <= last)
        out[ok] = name
    train_weeks = np.array(sorted(dates[out == "train"].unique()))
    rng = np.random.default_rng(SEED)
    held = rng.choice(train_weeks, size=int(round(TRAIN_DEV_FRACTION * len(train_weeks))), replace=False)
    out[dates.isin(held)] = "train_dev"
    return out


def _news_features(sent, trading_days, dates, stocks):
    """Sentiment over the last 5 trading days (weighted by article count)."""
    score = sent["score"].reindex(index=trading_days, columns=stocks).fillna(0.0)
    count = sent["count"].reindex(index=trading_days, columns=stocks).fillna(0.0)
    s5, c5 = (score * count).rolling(5).sum(), count.rolling(5).sum()
    feats = pd.concat([
        _stack(s5 / c5.replace(0, np.nan), dates, stocks, "sent5"),
        _stack(c5, dates, stocks, "news5"),
        _stack((c5 > 0).astype(float), dates, stocks, "has_news"),
    ], axis=1).reset_index()
    return feats


def normalize(rows, cols):
    """Z-score columns using training-split statistics only. Adds '<col>_z'."""
    train = rows[rows["split"] == "train"]
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1.0)
    z = ((rows[cols] - mu) / sd).fillna(0.0).clip(-5, 5)
    z.columns = [f"{c}_z" for c in cols]
    return pd.concat([rows, z], axis=1)


def cross_sectional_rank(rows, cols):
    """Rank each column among the stocks of the same date, scaled to [-0.5, 0.5].
    Removes market-wide level shifts and outliers, so the models learn which stocks
    beat the others rather than how the whole market moves. Adds '<col>_cs'."""
    g = rows.groupby("date")[cols]
    n = g.transform("count")
    cs = ((g.rank() - 1) / (n - 1).where(n > 1) - 0.5).fillna(0.0)
    cs.columns = [f"{c}_cs" for c in cols]
    return pd.concat([rows, cs], axis=1)


def sequence_stats(daily, train_end):
    """Mean and std of the daily sequence features over the training period."""
    tr = daily[daily["date"] <= pd.Timestamp(train_end)]
    return tr[SEQ_FEATURES].mean(), tr[SEQ_FEATURES].std().replace(0, 1.0)


def make_sequences(rows, daily, stats):
    """(N, WINDOW, len(SEQ_FEATURES)) array: the last WINDOW trading days of
    daily features up to and including each row's decision date.
    `stats` = sequence_stats(daily, train_end): the same training statistics must be
    used for every split (computing them from `rows` broke when rows held no
    training weeks, which turned every dev/val/test input into zeros)."""
    mu, sd = stats
    out = np.zeros((len(rows), WINDOW, len(SEQ_FEATURES)), dtype=np.float32)
    for ticker, idx in rows.groupby("ticker").groups.items():
        d = daily[daily["ticker"] == ticker].set_index("date").sort_index()
        mat = ((d[SEQ_FEATURES] - mu) / sd).fillna(0.0).clip(-5, 5).to_numpy(np.float32)
        pos = d.index.get_indexer(rows.loc[idx, "date"])
        for k, p in zip(idx, pos, strict=True):
            if p >= WINDOW - 1:
                out[k] = mat[p - WINDOW + 1: p + 1]
    return out
