"""Write the results tables to disk and print the headline numbers.

Files in <results_dir>/<split>/ (prefixed 'synthetic_' for fake-data runs):
  forecasters.csv       R^2_oos, rank IC (+ t-stat) and hit rate of each return forecaster (target: alpha)
  risk_forecasters.csv  volatility rank IC, QLIKE and bias of the HAR risk model vs. trailing volatility
  diagnostics.csv       train / train-dev / dev / eval metrics of every model (bias, variance, mismatch)
  per_goal.csv          every strategy x goal metric
  ce_by_goal.csv        CE return (%/yr) per strategy and investor (the milestone's Table 3 layout)
  deltas.csv            CE difference vs. the main baseline per investor, with 95% block-bootstrap intervals
  vs_ours.csv           (--ranker) certified ranker minus every other strategy, same intervals
  weekly.csv            weekly return, score U, turnover, risk of every strategy and investor
  summary.csv           averages over goals
  results_table.tex     rows to paste into the LaTeX results table
  ranker_training.csv   (--ranker) per variant, seed and epoch: train / dev loss, dev turnover and CE
  ranker/*.pt           (--ranker) trained networks with their configuration
  run.json              manifest: command, config, data fingerprint, git commit, package versions
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .pipeline import Comparison

log = logging.getLogger(__name__)


def output_dir(results_dir: Path, split: str, synthetic: bool) -> Path:
    out = results_dir / (("synthetic_" if synthetic else "") + split)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_tables(out: Path, tables: dict[str, pd.DataFrame], comparison: Comparison) -> None:
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    comparison.ce.to_csv(out / "ce_by_goal.csv")
    comparison.deltas.to_csv(out / "deltas.csv", index=False)
    comparison.summary.to_csv(out / "summary.csv", index=False)
    if comparison.vs_ours is not None:
        comparison.vs_ours.to_csv(out / "vs_ours.csv", index=False)
    if comparison.weekly is not None:
        comparison.weekly.to_csv(out / "weekly.csv", index=False)
    write_latex(out / "results_table.tex", comparison)


def save_ranker(out: Path, ranker) -> None:
    import re

    import torch
    folder = out / "ranker"
    folder.mkdir(exist_ok=True)
    for name, nets in ranker.models.items():
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        for seed, net in enumerate(nets):
            torch.save({"state_dict": net.state_dict(), "config": ranker.config[name], "variant": name},
                       folder / f"{slug}_s{seed}.pt")


def write_latex(path: Path, comparison: Comparison) -> None:
    """One row per strategy (CE per goal) and, under it, its difference vs. the main baseline."""
    ce, deltas, ref = comparison.ce, comparison.deltas, comparison.reference
    goal_names = list(ce.columns)
    with open(path, "w") as f:
        f.write("% Strategy & " + " & ".join(goal_names) + " (CE, %/yr)\n")
        for s, row in ce.iterrows():
            f.write(f"{s} & " + " & ".join(f"{v:.1f}" for v in row) + " \\\\\n")
            if ref and s != ref:
                dd = deltas[deltas["strategy"] == s].set_index("goal").reindex(goal_names)
                f.write("\\quad vs main baseline & " + " & ".join(
                    f"{r.dCE_pct:.1f} [{r.lo95_pct:.0f}, {r.hi95_pct:.0f}]" for r in dd.itertuples()) + " \\\\\n")


def log_headline(comparison: Comparison) -> None:
    pd.set_option("display.width", 250)
    ce, deltas, ref = comparison.ce, comparison.deltas, comparison.reference
    log.info("\nCE return (%%/yr) per investor:\n%s", ce.round(1).to_string())
    if ref:
        cells = deltas.assign(cell=[f"{d:+.1f} [{lo:.0f}, {hi:.0f}]" for d, lo, hi in
                                    zip(deltas.dCE_pct, deltas.lo95_pct, deltas.hi95_pct, strict=True)])
        log.info("\nCE difference vs '%s' (%%/yr, 95%% block-bootstrap interval):\n%s", ref,
                 cells.pivot(index="strategy", columns="goal", values="cell")
                 .reindex(index=ce.index, columns=ce.columns).to_string())
    log.info("\n%s", comparison.summary.drop(columns=["forecaster"]).round(4).to_string(index=False))
