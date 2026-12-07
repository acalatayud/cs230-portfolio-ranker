"""Training the certified ranker: 13-week rollouts of whole investor families on their own holdings
(gradients flow through the holdings), loss -52 mean(U) + deviation_weight |target mix - base mix|_1,
and walk-forward selection of the candidate and the number of epochs."""
from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from ..config import COST
from ..data.weeks import STOCK_COLS, TRAIN_GAMMAS, WeekData, excluded_mask, slice_weeks
from ..goals import GOALS, LOSS_AVERSION
from ..model.certified import REF_GAMMA_INDEX, CertifiedPolicy, drift, family_step, target_base_mix
from ..model.loss import week_utility
from ..params import CertifiedConfig, WalkForwardParams

log = logging.getLogger(__name__)


def _tensors(d: WeekData) -> dict[str, torch.Tensor]:
    t = {k: torch.from_numpy(np.ascontiguousarray(getattr(d, k))) for k in ["z", "m", "cov", "r", "rf", "base"]}
    t["valid"] = torch.from_numpy(d.valid)
    t["esg"] = torch.from_numpy(excluded_mask(next(g for g in GOALS if g.excluded), d.tickers))
    t["mu_excess"] = torch.from_numpy(d.mu_excess.astype(np.float32))
    t["miss"] = torch.from_numpy(np.asarray(d.miss, dtype=np.float32))
    t["base_ca"] = torch.from_numpy(np.ascontiguousarray(d.base_ca))
    return t


def family_rollout(model, T, starts, K, excl, kappa, invested, cfg: CertifiedConfig):
    """Returns utility (K, B*G) and target-to-base mix distance (K, B)."""
    B, G = len(starts), len(TRAIN_GAMMAS)
    gam = torch.tensor(TRAIN_GAMMAS, dtype=torch.float32).expand(B, G)
    kap = kappa[:, None].expand(B, G)
    allowed0 = T["valid"][starts] & ~(excl[:, None] & T["esg"][None])
    inv = invested[:, None]
    ref = (lambda t: T["base_ca"][t]) if cfg.cost_aware_mix else (lambda t: T["base"][t, REF_GAMMA_INDEX])
    p = target_base_mix(ref(starts), allowed0) * inv
    x = T["base"][starts].sum(-1) * inv
    U_all, dev_all = [], []
    for k in range(K):
        t = starts + k
        allowed = T["valid"][t] & ~(excl[:, None] & T["esg"][None])
        x_mix = target_base_mix(ref(t), allowed)
        p_new, x_new, p_t, _ = family_step(model, T["z"][t], T["m"][t], x_mix, allowed, T["cov"][t],
                                           T["mu_excess"][t], p, x, gam, kap, cfg.use_band, miss=T["miss"][t],
                                           miss_input=cfg.use_miss, miss_rule=cfg.miss_rule)
        h = (x[:, :, None] * p[:, None, :]).reshape(B * G, -1)
        w = (x_new[:, :, None] * p_new[:, None, :]).reshape(B * G, -1)
        r = T["r"][t].repeat_interleave(G, 0)
        rf = T["rf"][t].repeat_interleave(G, 0)
        U, _, _, _ = week_utility(w, h, r, rf, gam.reshape(-1), kap.reshape(-1), COST)
        U_all.append(U)
        dev_all.append((p_t - x_mix).abs().sum(1))
        p, x = drift(p_new, x_new, T["r"][t], T["rf"][t])
    return torch.stack(U_all), torch.stack(dev_all)


def _loss(U, dev, cfg):
    return -52 * U.mean() + cfg.deviation_weight * dev.mean()


@torch.no_grad()
def evaluate_dev(model, T, cfg) -> dict:
    W = T["z"].shape[0]
    configs = [(False, 0.0), (True, 0.0), (False, LOSS_AVERSION)]
    U, dev = family_rollout(model.eval(), T, torch.zeros(len(configs), dtype=torch.long), W,
                            torch.tensor([c[0] for c in configs]),
                            torch.tensor([c[1] for c in configs], dtype=torch.float32),
                            torch.zeros(len(configs)), cfg)
    ce = (52 * U.mean(0)).view(len(configs), -1)[0]
    return {"loss": float(_loss(U, dev, cfg)), "deviation": float(dev.mean()),
            **{f"dev_CE_gamma{int(g)}": float(c) for g, c in zip(TRAIN_GAMMAS, ce, strict=True)}}


def train_certified(train: WeekData, dev: WeekData, cfg: CertifiedConfig, seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, D = _tensors(train), _tensors(dev)
    model = CertifiedPolicy(len(STOCK_COLS) + 1, T["m"].shape[1], d=cfg.hidden, dropout=cfg.dropout,
                            mix_arch=cfg.mix_arch)
    policy = [p for n, p in model.named_parameters() if n.split(".")[0] in ("expo", "band")]
    rest = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("expo", "band")]
    opt = torch.optim.Adam([{"params": rest}, {"params": policy, "lr": cfg.lr * cfg.policy_lr_mult}],
                           lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = evaluate_dev(model, D, cfg)
    best, bad, history = start["loss"], 0, [{"epoch": 0, **start}]
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    W = T["z"].shape[0]
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        losses = []
        for _ in range(cfg.steps_per_epoch):
            B = cfg.batch_starts
            starts = torch.from_numpy(rng.integers(0, W - cfg.rollout_weeks + 1, B))
            excl = torch.from_numpy(rng.random(B) < cfg.p_exclusion)
            kappa = torch.from_numpy(np.where(rng.random(B) < cfg.p_loss_averse, LOSS_AVERSION, 0.0).astype(np.float32))
            invested = torch.from_numpy((rng.random(B) < cfg.p_start_invested).astype(np.float32))
            U, dev = family_rollout(model, T, starts, cfg.rollout_weeks, excl, kappa, invested, cfg)
            loss = _loss(U, dev, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        ev = evaluate_dev(model, D, cfg)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **ev})
        if ev["loss"] < best - 1e-4:
            best, bad = ev["loss"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience and not cfg.keep_last:
                break
    if not cfg.keep_last:
        model.load_state_dict(best_state)
    log.info("[certified] seed %d: %d epochs, best dev loss %.4f (untrained %.4f)", seed, epoch, best, start["loss"])
    return model.eval(), history


def walk_forward_select(all_w: WeekData, cfg: CertifiedConfig, seeds: int, wf: WalkForwardParams,
                        epochs: int, folds=None) -> tuple[str, int, pd.DataFrame]:
    """For each candidate and year: train on all weeks before the year (expanding window), score every epoch on
    that year simulated from cash. folds(year) -> (fit weeks, held weeks) built from earlier data only (strict);
    without it the full arrays are sliced, whose inputs use statistics of later years.
    Returns (best candidate, best epoch count, per-fold scores)."""
    rows = []
    years = wf.years
    data = {}
    for year in years:
        if folds is not None and wf.strict:
            data[year] = folds(year)
        else:
            data[year] = (slice_weeks(all_w, end=f"{year - 1}-12-31"), slice_weeks(all_w, f"{year}-01-01",
                                                                                     f"{year}-12-31"))
    for name, overrides in wf.candidates.items():
        c = replace(cfg, **overrides, max_epochs=epochs, keep_last=True)
        for year in years:
            fit, held = data[year]
            for seed in range(seeds):
                _, hist = train_certified(fit, held, c, seed)
                rows += [{"candidate": name, "year": year, "seed": seed, "epoch": h["epoch"], "loss": h["loss"]}
                         for h in hist]
            log.info("[walk-forward] %s, %d: loss by epoch %s", name, year,
                     " ".join(f"{v:.3f}" for v in pd.DataFrame(rows[-len(hist) * seeds:])
                              .groupby("epoch").loss.mean()))
    table = pd.DataFrame(rows)
    score = table.groupby(["candidate", "epoch"]).loss.mean()
    best, epoch = score.idxmin()
    log.info("[walk-forward] mean loss over %d years, by candidate and epoch:\n%s", len(years),
             score.unstack("epoch").round(4).to_string())
    return best, int(epoch), table
