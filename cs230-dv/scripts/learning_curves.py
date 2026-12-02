"""Learning curves of the stage 2 forecasters for one forecast year.

Retrains the risk and the return GRU exactly as panel/forecast.py does for that year (same data, network,
optimizer and batches), but for a fixed number of epochs with no early stopping, and records after every
epoch the loss on:
  train     a sample of the weeks it trains on (up to year - 2)
  dev       the year used for early stopping (year - 1)
  forecast  the year being forecast, which the model never sees in training
It also marks the epoch that early stopping (patience 4) would have kept. It overwrites no forecast file.

Run from the main repo root (15-30 minutes):

  PYTHONPATH=cs230-dv/src PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python cs230-dv/scripts/learning_curves.py \
      --year 2018 --device mps
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio_ranker.panel.data import load_panel
from portfolio_ranker.panel.features import load_earnings, load_industry, load_news
from portfolio_ranker.panel.forecast import Forecaster, WeekTensors, neg_ic, qlike

PANEL = Path("data/processed/panel/panel_1000.npz")
NEWS = Path("data/processed/panel/news.npz")
EARNINGS = Path("data/processed/earnings")
OUT_CSV = Path("cs230-dv/experiments/forecasters/learning_curves.csv")
OUT_FIG = Path("cs230-dv/figures/fig6_learning_curves.png")
PATIENCE, WEEKS_PER_BATCH = 4, 4


def curves(data: WeekTensors, fit, dev, pred, target: str, epochs: int, seed: int) -> list[dict]:
    P = data.P
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    limits = {"train": int(P.dec_idx[dev[0]]), "dev": int(P.dec_idx[pred[0]]), "forecast": len(P.days) - 1}
    model = Forecaster(data.n_seq, data.static.shape[-1], n_out=1 if target == "risk" else 2).to(data.device)
    if target == "risk":
        nn.init.constant_(model.head.bias, float(np.log(data.rv[fit].mean().item() + 1e-8)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def loss_of(weeks, limit):
        seq, static, rv, ret = data.batch(weeks)
        out = model(seq, static)
        if target == "risk":
            return qlike(out, rv.reshape(-1))
        ok = data.label_ok(weeks, limit)
        out = out.view(len(weeks), -1, 2)
        return 0.5 * (neg_ic(out[..., 0], ret[:, 0], ok[:, 0]) + neg_ic(out[..., 1], ret[:, 1], ok[:, 1]))

    @torch.no_grad()
    def measure(weeks, limit) -> float:
        model.eval()
        return float(np.mean([loss_of(weeks[i:i + WEEKS_PER_BATCH], limit).item()
                              for i in range(0, len(weeks), WEEKS_PER_BATCH)]))

    sample = fit[:: max(len(fit) // 60, 1)]                  # about 60 training weeks, spread over the years
    sets = {"train": sample, "dev": dev, "forecast": pred}
    rows, best, bad, kept, stopped = [], np.inf, 0, 0, False
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            order = rng.permutation(fit)
            for i in range(0, len(order), WEEKS_PER_BATCH):
                loss = loss_of(order[i:i + WEEKS_PER_BATCH], limits["train"])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        row = dict(target=target, epoch=epoch, **{k: measure(w, limits[k]) for k, w in sets.items()})
        if not stopped:                                      # the rule in panel/forecast.py: train_one
            if row["dev"] < best - 1e-5:
                best, bad, kept = row["dev"], 0, epoch
            elif epoch:
                bad += 1
                stopped = bad >= PATIENCE
        rows.append(row)
        print(f"{target:6s} epoch {epoch:2d}  train {row['train']:+.4f}  dev {row['dev']:+.4f}  "
              f"forecast year {row['forecast']:+.4f}", flush=True)
    for r in rows:
        r["kept_by_early_stopping"] = kept
    return rows


def figure(df: pd.DataFrame, year: int) -> None:
    ink, muted, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "axes.edgecolor": axis, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "axes.axisbelow": True, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                         "figure.dpi": 200, "savefig.bbox": "tight"})
    lines = [("train", f"Training weeks (to {year - 2})", "#257de0"), ("dev", f"Early-stopping year ({year - 1})",
             "#f47230"), ("forecast", f"Forecast year ({year})", "#00b894")]
    titles = {"risk": "Risk forecaster: QLIKE loss", "return": "Return forecaster: minus the weekly correlation"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, target in zip(axes, ("risk", "return")):
        d = df[df["target"] == target]
        for col, label, color in lines:
            ax.plot(d["epoch"], d[col], color=color, lw=2, marker="o", ms=4, mec="white", mew=1, label=label)
        ax.axvline(int(d["kept_by_early_stopping"].iloc[0]), color=muted, lw=1, ls=":")
        ax.set_title(titles[target])
        ax.set_xlabel("Epoch (dotted line: the epoch early stopping keeps)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Loss (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    OUT_FIG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_FIG)
    print("wrote", OUT_FIG)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2018, help="forecast year")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="mps | cuda | cpu")
    a = ap.parse_args()

    t0 = time.time()
    P = load_panel(PANEL)
    load_news(P, NEWS)
    load_earnings(P, EARNINGS)
    load_industry(P, EARNINGS / "industry.csv")
    data = WeekTensors(P, True, True, a.device)
    fit = P.weeks_between(P.date(0), f"{a.year - 2}-12-31")
    dev = P.weeks_between(f"{a.year - 1}-01-01", f"{a.year - 1}-12-31")
    pred = P.weeks_between(f"{a.year}-01-01", f"{a.year}-12-31")
    data.fit_scaler(fit)
    print(f"year {a.year}: {len(fit)} training weeks, {len(dev)} early-stopping weeks, {len(pred)} forecast weeks "
          f"(data ready in {time.time() - t0:.0f}s)", flush=True)

    rows = []
    for target in ("risk", "return"):
        rows += curves(data, fit, dev, pred, target, a.epochs, a.seed)
    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print("wrote", OUT_CSV)
    figure(df, a.year)
    print(f"done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
