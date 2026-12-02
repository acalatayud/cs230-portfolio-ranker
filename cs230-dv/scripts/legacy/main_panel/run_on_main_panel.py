"""Certified ranker on the main repo's 500-stock FNSPID panel, head-to-head with ranker_v0.

Same data, backtest (common.backtest), base portfolio (equal-returns plug-in Markowitz) and
block bootstrap as the main repo; the model, bands and controller come unchanged from portfolio_ranker
(model/certified.py, model/controller.py). The universe changes every week: the shared mix is carried to the
next week's stocks and positions that leave the universe are sold.

Run from the main repo root with its environment:
  PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/legacy/main_panel/run_on_main_panel.py OUT_DIR [--seeds 3]
"""
import argparse
import logging
import time
from pathlib import Path

import baselines as B
import common as C
import numpy as np
import pandas as pd
import ranker as R
import torch

from portfolio_ranker.goals import Goal, more_cautious
from portfolio_ranker.model.certified import CertifiedPolicy, family_step
from portfolio_ranker.model.controller import LossLimitController
from portfolio_ranker.model.loss import week_utility
from portfolio_ranker.model.published import DeepPPPNet
from portfolio_ranker.params import CertifiedConfig
from portfolio_ranker.training.early_stopping import train_with_early_stopping

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("panel")
GOALS = [Goal(f"gamma={g}", risk_aversion=float(g), max_drawdown=0.2, weekly_loss_limit=L)
         for g, L in zip(C.GAMMAS, (0.06, 0.04, 0.03, 0.02), strict=True)]
REF_GAMMA = 9


def build_weeks(P, weeks, mstats, M, qp, hold):
    """Per-week arrays; covariance kept in Ledoit-Wolf factor form (A, b): Sigma = A'A + diag(b^2).
    The base mix is the cost-aware plug-in Markowitz (gamma = 9) along its own holdings path; `hold`
    ({ticker index: weight}) carries that path across splits. Returns (arrays, hold)."""
    out = {k: [] for k in ["z", "m", "A", "b", "x", "r", "rf", "mu", "nxt"]}
    for k, w in enumerate(weeks):
        z = R.stock_features(P, w)
        A, b = B.lw_factor(B.trailing(P, w))
        r, rf = P.fwd(w)
        out["z"].append(z)
        out["m"].append(((R.market_features(P, w) - mstats[0]) / mstats[1]).astype(np.float32))
        out["A"].append(A.astype(np.float32))
        out["b"].append(b.astype(np.float32))
        h = np.array([hold.get(int(i), 0.0) for i in P.univ[w]])
        x = qp.solve(np.full(len(b), M["mu_stock"]), A, b, h, rf.sum())
        _, end = C.hold_week(x, r, rf)
        hold = {int(i): float(e) for i, e in zip(P.univ[w], end, strict=True) if e > 1e-8}
        out["x"].append(x.astype(np.float32))
        out["r"].append(r.astype(np.float32))
        out["rf"].append(rf.astype(np.float32))
        out["mu"].append(np.float32(M["mu_stock"] - rf.sum()))
        if k + 1 < len(weeks):                      # position of next week's stocks in this week's universe
            pos = {t: i for i, t in enumerate(P.univ[w])}
            out["nxt"].append(np.array([pos.get(t, -1) for t in P.univ[weeks[k + 1]]]))
        else:
            out["nxt"].append(np.full(P.univ.shape[1], -1))
    return {k: torch.from_numpy(np.stack(v)) for k, v in out.items()}, hold


def step(model, T, t, p, x, gam, kap, use_band=True):
    """family_step on week indices t; Sigma = A'A + diag(b^2) from the Ledoit-Wolf factors."""
    A, b = T["A"][t], T["b"][t]

    def cov(q):                                   # q' (A'A + diag b^2) q without forming the N x N matrix
        return (torch.einsum("btn,bn->bt", A, q) ** 2).sum(1) + ((b * q) ** 2).sum(1)
    allowed = torch.ones_like(T["x"][t], dtype=torch.bool)
    xm = T["x"][t] / T["x"][t].sum(1, keepdim=True).clamp(min=1e-12)
    return family_step(model, T["z"][t], T["m"][t], xm, allowed, cov, T["mu"][t], p, x, gam, kap, use_band), xm


def carry(p, x, r, rf, nxt):
    """Drift a week, then move to next week's universe (stocks that leave are sold into cash)."""
    growth = torch.prod(1 + r, 1)
    vp = (p * growth).sum(1, keepdim=True)
    cash = torch.prod(1 + rf, 1)[:, None]
    pd_ = p * growth / vp.clamp(min=1e-12)
    xd = x * vp / (x * vp + (1 - x) * cash)
    keep = torch.where(nxt >= 0, torch.gather(pd_, 1, nxt.clamp(min=0)), torch.zeros_like(pd_))
    s = keep.sum(1, keepdim=True)
    return keep / s.clamp(min=1e-12), xd * s, xd * (1 - s)          # mix, exposure, share sold


def rollout(model, T, starts, K, cfg, invested=None):
    Bn, G = len(starts), len(C.GAMMAS)
    gam = torch.tensor(C.GAMMAS, dtype=torch.float32).expand(Bn, G)
    kap = torch.zeros(Bn, G)
    N = T["x"].shape[1]
    p, x = torch.zeros(Bn, N), torch.zeros(Bn, G)
    if invested is not None:
        xm0 = T["x"][starts] / T["x"][starts].sum(1, keepdim=True).clamp(min=1e-12)
        p = xm0 * invested[:, None]
        x = T["x"][starts].sum(1, keepdim=True).expand(Bn, G) * invested[:, None]
    sold = torch.zeros(Bn, G)
    U_all, dev_all = [], []
    for k in range(K):
        t = starts + k
        (pn, xn, pt, _), xm = step(model, T, t, p, x, gam, kap, cfg.use_band)
        h = (x[:, :, None] * p[:, None, :]).reshape(Bn * G, -1)
        w = (xn[:, :, None] * pn[:, None, :]).reshape(Bn * G, -1)
        U, _, _, _ = week_utility(w, h, T["r"][t].repeat_interleave(G, 0), T["rf"][t].repeat_interleave(G, 0),
                                  gam.reshape(-1), kap.reshape(-1), C.COST)
        U_all.append(U - C.COST * sold.reshape(-1))
        dev_all.append((pt - xm).abs().sum(1))
        p, x, sold = carry(pn, xn, T["r"][t], T["rf"][t], T["nxt"][t])
    return torch.stack(U_all), torch.stack(dev_all)


def train(T, D, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CertifiedPolicy(T["z"].shape[2], T["m"].shape[1], d=cfg.hidden, dropout=cfg.dropout)
    pol = [p for n, p in model.named_parameters() if n.split(".")[0] in ("expo", "band")]
    rest = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("expo", "band")]
    opt = torch.optim.Adam([{"params": rest}, {"params": pol, "lr": cfg.lr * cfg.policy_lr_mult}],
                           lr=cfg.lr, weight_decay=cfg.weight_decay)

    @torch.no_grad()
    def dev_loss():
        model.eval()
        U, dv = rollout(model, D, torch.zeros(1, dtype=torch.long), D["x"].shape[0] - 1, cfg)
        return float(-52 * U.mean() + cfg.deviation_weight * dv.mean()), (52 * U.mean(0)).tolist()

    best, ce0 = dev_loss()
    best_state, bad, W = {k: v.clone() for k, v in model.state_dict().items()}, 0, T["x"].shape[0]
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0 = time.time()
        for _ in range(cfg.steps_per_epoch):
            starts = torch.from_numpy(rng.integers(0, W - cfg.rollout_weeks, cfg.batch_starts))
            invested = torch.from_numpy((rng.random(cfg.batch_starts) < 0.5).astype(np.float32))
            U, dv = rollout(model, T, starts, cfg.rollout_weeks, cfg, invested)
            loss = -52 * U.mean() + cfg.deviation_weight * dv.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        cur, ce = dev_loss()
        log.info("seed %d epoch %d: dev loss %.4f, dev CE %s (%.0fs)", seed, epoch, cur,
                 " ".join(f"{100 * c:.1f}" for c in ce), time.time() - t0)
        if cur < best - 1e-4:
            best, bad, best_state = cur, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def _carried(w, nxt):
    """Previous week's weights in this week's universe (h for the turnover of week t)."""
    prev = torch.where(nxt[:-1] >= 0, torch.gather(w[:-1], 1, nxt[:-1].clamp(min=0)), torch.zeros_like(w[1:]))
    return torch.cat([torch.zeros_like(w[:1]), prev], 0)


def train_deep_ppp(T, D, gamma, seed, epochs=400):
    """DeepPPP (Simon, Weibels & Zimmermann 2025) for one investor on the panel: equal weight + network tilt on
    the stock characteristics, trained on the investor's utility; early stopping on the dev year."""
    torch.manual_seed(seed)
    net = DeepPPPNet(T["z"].shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def utility(A):
        allowed = torch.ones_like(A["x"], dtype=torch.bool)
        w = net(A["z"], allowed)
        W = len(w)
        U, _, _, _ = week_utility(w, _carried(w, A["nxt"]).detach(), A["r"], A["rf"], torch.full((W,), float(gamma)),
                                  torch.zeros(W), C.COST)
        return U

    def step():
        loss = -52 * utility(T).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        return float(52 * utility(D).mean())

    net, best, n = train_with_early_stopping(net, step, score, epochs, every=5, patience=10)
    log.info("[DeepPPP] gamma=%d seed %d: %d epochs, dev CE %.1f%%", gamma, seed, n, 100 * best)
    return net


@torch.no_grad()
def decide_val(P, models, V, val_weeks, cfg):
    """Family decisions for the 4 investors, week by week, with the loss-limit controller."""
    ctrl = LossLimitController(GOALS, cfg.controller_eta)
    G, N = len(GOALS), V["x"].shape[1]
    gam = torch.tensor(C.GAMMAS, dtype=torch.float32)[None]
    kap = torch.zeros(1, G)
    p, x = torch.zeros(1, N), torch.zeros(1, G)
    out = {}
    for k, w in enumerate(val_weeks):
        ps, xs = [], []
        for m in models:
            (pn, xn, _, _), _ = step(m, V, torch.tensor([k]), p, x, gam, kap, cfg.use_band)
            ps.append(pn)
            xs.append(xn)
        pn, xn = torch.stack(ps).mean(0), torch.stack(xs).mean(0)
        if cfg.use_controller:
            caps = ctrl.caps()
            xn = torch.minimum(xn, torch.tensor([[caps[g.name] for g in GOALS]]))
        for i, g in enumerate(C.GAMMAS):
            out[(w, g)] = (xn[0, i] * pn[0]).numpy().astype(np.float64)
        growth = torch.prod(1 + V["r"][k], 0)
        vp = float((pn[0] * growth).sum())
        c = float(torch.prod(1 + V["rf"][k]))
        for i, goal in enumerate(GOALS):
            xi = float(xn[0, i])
            ctrl.update(goal, xi * (vp - 1) + (1 - xi) * (c - 1))
        p, x, _ = carry(pn, xn, V["r"][k][None], V["rf"][k][None], V["nxt"][k][None])
    return out


def consistency_rate(P, weights_by_gamma, weeks):
    """Share of (week, investor) pairs where a more cautious investor holds more of any stock or more variance."""
    bad, total = 0, 0
    for w in weeks:
        A, b = B.lw_factor(B.trailing(P, w))
        var = {g: float(((A @ weights_by_gamma[(w, g)]) ** 2).sum() + ((b * weights_by_gamma[(w, g)]) ** 2).sum())
               for g in C.GAMMAS}
        for a in GOALS:
            for c in GOALS:
                if more_cautious(a, c):
                    total += 1
                    ga, gc = int(a.risk_aversion), int(c.risk_aversion)
                    bad += var[ga] > var[gc] * (1 + 1e-6) + 1e-10
    return bad / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--panel", default=C.PANEL, help="panel file (default: the main repo's 500-stock panel)")
    ap.add_argument("--top-n", type=int, default=None, help="keep the top N stocks by dollar volume each week")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    C.PANEL = a.panel
    P = C.load_panel()
    if a.top_n:                                   # univ is sorted by 60-day dollar volume, largest first
        P.univ = np.ascontiguousarray(P.univ[:, :a.top_n])
    log.info("universe: %d stocks per week", P.univ.shape[1])
    M = B.train_moments(P)
    tw, dw, vw = P.weeks("train"), P.weeks("dev"), P.weeks("val")
    mk = np.stack([R.market_features(P, w) for w in tw])
    mstats = (mk.mean(0), mk.std(0) + 1e-8)
    qp = B.PluginQP(P.univ.shape[1], 252, REF_GAMMA, C.COST)
    t0 = time.time()
    T, hold = build_weeks(P, tw, mstats, M, qp, {})
    D, hold = build_weeks(P, dw, mstats, M, qp, hold)
    V, _ = build_weeks(P, vw, mstats, M, qp, hold)
    log.info("arrays for %d / %d / %d weeks built in %.0fs", len(tw), len(dw), len(vw), time.time() - t0)
    cfg = CertifiedConfig(max_epochs=a.max_epochs, batch_starts=16, steps_per_epoch=30)
    models = [train(T, D, cfg, s) for s in range(a.seeds)]
    W = decide_val(P, models, V, vw, cfg)

    dfs, rec_const = [], {}
    for g in C.GAMMAS:
        dfs.append(C.backtest(P, vw, lambda w, h, gg, c, g=g: W[(w, g)], g, name="certified"))
    for g in C.GAMMAS:                                  # equal-returns plug-in Markowitz, recorded for consistency
        q = B.PluginQP(P.univ.shape[1], 252, g, C.COST)
        rec = {}

        def pol(w, h, gg, c, q=q):
            A_, b_ = B.lw_factor(B.trailing(P, w))
            return q.solve(np.full(len(b_), M["mu_stock"]), A_, b_, h, P.fwd(w)[1].sum())
        dfs.append(C.backtest(P, vw, pol, g, name="plugin_const", record=rec))
        rec_const.update({(w, g): v[1] for w, v in rec.items()})
    ppp = {g: [train_deep_ppp(T, D, g, s) for s in range(a.seeds)] for g in C.GAMMAS}
    pos, rec_ppp = {w: k for k, w in enumerate(vw)}, {}
    for g in C.GAMMAS:
        def pol_ppp(w, h, gg, c, g=g):
            k = pos[w]
            allowed = torch.ones(1, V["x"].shape[1], dtype=torch.bool)
            with torch.no_grad():
                return np.mean([m(V["z"][k][None], allowed)[0].numpy() for m in ppp[g]], axis=0).astype(np.float64)
        rec = {}
        dfs.append(C.backtest(P, vw, pol_ppp, g, name="deep_ppp", record=rec))
        rec_ppp.update({(w, g): v[1] for w, v in rec.items()})
    df = pd.concat(dfs, ignore_index=True)
    v0_path = a.out.parent / "main_ranker" / "ranker_v0_val.parquet"
    if v0_path.exists() and P.univ.shape[1] == 500:   # ranker_v0 was rerun on the 500-stock panel only
        v0 = pd.read_parquet(v0_path)
        v0 = v0.groupby(["gamma", "week", "date"], as_index=False)[["R", "U", "rf", "turnover", "invested",
                                                                     "n_pos"]].mean()
        v0["strategy"] = "ranker_v0"
        df = pd.concat([df, v0], ignore_index=True)
    df.to_parquet(a.out / "panel_val.parquet", index=False)

    rows = []
    for (s, g), d in df.groupby(["strategy", "gamma"]):
        ref = df[(df.strategy == "plugin_const") & (df.gamma == g)].sort_values("week").U.to_numpy()
        dce, lo, hi = C.block_bootstrap_diff(d.sort_values("week").U.to_numpy(), ref)
        rows.append(dict(strategy=s, gamma=g, CE=100 * 52 * d.U.mean(), dCE_vs_plugin_const=100 * dce,
                         lo95=100 * lo, hi95=100 * hi, turnover=d.turnover.mean(), invested=d.invested.mean()))
    summ = pd.DataFrame(rows)
    summ["consistency_violations"] = summ.strategy.map({
        "certified": consistency_rate(P, W, vw), "plugin_const": consistency_rate(P, rec_const, vw),
        "deep_ppp": consistency_rate(P, rec_ppp, vw)})
    vs = []
    for s in sorted(set(df.strategy) - {"certified"}):
        for g in C.GAMMAS:
            ours = df[(df.strategy == "certified") & (df.gamma == g)].sort_values("week").U.to_numpy()
            other = df[(df.strategy == s) & (df.gamma == g)].sort_values("week").U.to_numpy()
            d, lo, hi = C.block_bootstrap_diff(ours, other)
            vs.append(dict(other=s, gamma=g, dCE=100 * d, lo95=100 * lo, hi95=100 * hi, significant=lo > 0 or hi < 0))
    vs = pd.DataFrame(vs)
    vs.to_csv(a.out / "panel_vs_ours.csv", index=False)
    print(vs.round(2).to_string(index=False))
    summ.to_csv(a.out / "panel_val_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
