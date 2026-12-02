"""Result tables of a rolling-origin evaluation, written to <model_dir>/<split>/:

  summary.md            start here: CE per investor, ours minus each strategy, consistency, skill gate
  ce_by_goal.csv        CE (%/yr as a fraction: 52 x mean weekly U) per strategy and investor, and the average
  ce_by_year.csv        CE per strategy and calendar year (average over investors)
  per_goal.csv          every strategy x investor metric (CE, return, volatility, Sharpe, turnover, breaches, ...)
  deltas.csv            each strategy minus the reference, per investor and on average (block bootstrap, Holm)
  vs_ours.csv           ours minus each strategy, same layout
  consistency.csv       share of ordered investor pairs x weeks where the more cautious one holds more
  skill_gate.csv        the return forecast's skill gate week by week (with a deep return forecast)
  weekly.csv.gz         one row per strategy, investor and week (not committed)
and <model_dir>/metrics_<split>.json, the headline scalars synthesize_results.py collects.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import block_bootstrap_diff, consistency_violations, holm, summarize


@dataclass
class Tables:
    weekly: pd.DataFrame
    per_goal: pd.DataFrame
    ce: pd.DataFrame
    by_year: pd.DataFrame
    deltas: pd.DataFrame
    vs_ours: pd.DataFrame
    consistency: pd.DataFrame
    order: list[str]
    reference: str
    ours: str


def paired_differences(weekly: pd.DataFrame, a_name: str, b_name: str, goal_names: list[str]) -> pd.DataFrame:
    """CE of a minus CE of b per investor (Holm-adjusted p across investors) and on the investor average."""
    rows = []
    for g in goal_names:
        ua = weekly[(weekly.strategy == a_name) & (weekly.goal == g)].sort_values("week")["U"].to_numpy()
        ub = weekly[(weekly.strategy == b_name) & (weekly.goal == g)].sort_values("week")["U"].to_numpy()
        d, lo, hi, p = block_bootstrap_diff(ua, ub)
        rows.append(dict(strategy=a_name, versus=b_name, goal=g, dCE=d, lo=lo, hi=hi, p=p))
    avg_a = weekly[weekly.strategy == a_name].groupby("week")["U"].mean().sort_index().to_numpy()
    avg_b = weekly[weekly.strategy == b_name].groupby("week")["U"].mean().sort_index().to_numpy()
    d, lo, hi, p = block_bootstrap_diff(avg_a, avg_b)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].tolist())
    return pd.concat([out, pd.DataFrame([dict(strategy=a_name, versus=b_name, goal="average", dCE=d, lo=lo, hi=hi,
                                              p=p, p_holm=np.nan)])], ignore_index=True)


def build_tables(weekly: pd.DataFrame, records: dict, goals, reference: str, ours: str, var_fn) -> Tables:
    """weekly: backtest rows of every strategy; records[strategy][(goal, week)] = weights (consistency);
    var_fn(week, x) = x' Sigma x with the reference risk model."""
    weekly = weekly.copy()
    weekly["year"] = pd.to_datetime(weekly["date"]).dt.year
    per_goal = pd.DataFrame([dict(strategy=s, goal=g, **summarize(df)) for (s, g), df in
                             weekly.groupby(["strategy", "goal"], sort=False)])
    order = list(dict.fromkeys(weekly["strategy"]))
    goal_names = [g.name for g in goals]
    ce = per_goal.pivot(index="strategy", columns="goal", values="CE").reindex(index=order, columns=goal_names)
    ce["average"] = ce.mean(axis=1)
    by_year = weekly.groupby(["strategy", "year"])["U"].mean().mul(52).unstack().reindex(order)
    deltas = pd.concat([paired_differences(weekly, s, reference, goal_names) for s in order if s != reference],
                       ignore_index=True)
    vs_ours = pd.concat([paired_differences(weekly, ours, s, goal_names) for s in order if s != ours],
                        ignore_index=True)
    cons = pd.DataFrame([dict(strategy=s, **consistency_violations(records[s], goals, var_fn))
                         for s in order if s in records])
    return Tables(weekly, per_goal, ce, by_year, deltas, vs_ours, cons, order, reference, ours)


def summary_lines(t: Tables, title: str, gate_table: pd.DataFrame | None, gate_level: float | None,
                  first_date) -> list[str]:
    goal_names = [c for c in t.ce.columns if c != "average"]
    pct = lambda v: f"{100 * v:+.1f}"                                          # noqa: E731
    lines = [title, "", "CE in %/yr (52 x mean weekly U); reference: " + t.reference, "",
             "| Strategy | " + " | ".join(goal_names) + " | Average |", "|---" * (len(goal_names) + 2) + "|"]
    for s in t.order:
        lines.append(f"| {s} | " + " | ".join(pct(v) for v in t.ce.loc[s]) + " |")
    lines += ["", "Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):", ""]
    for s in t.order:
        if s == t.ours:
            continue
        r = t.vs_ours[(t.vs_ours.versus == s) & (t.vs_ours.goal == "average")].iloc[0]
        lines.append(f"- vs {s}: {pct(r.dCE)} [{pct(r.lo)}, {pct(r.hi)}] on average")
    lines += ["", "Consistency violations (share of ordered investor pairs x weeks):", ""]
    lines += [f"- {r.strategy}: stock {100 * r.stock:.1f}%, variance {100 * r.variance:.1f}%"
              for r in t.consistency.itertuples()]
    if gate_table is not None:
        ev = gate_table[gate_table["date"] >= first_date]
        by_year = ev.groupby(ev["date"].dt.year)["open"].mean()
        lines += ["", f"Skill gate on the return forecast (open when the test rejects 'no skill' at "
                      f"{gate_level:.0%}): share of weeks open by year: "
                  + ", ".join(f"{y} {100 * v:.0f}%" for y, v in by_year.items())]
    return lines


def headline_metrics(t: Tables, gate_table: pd.DataFrame | None = None, first_date=None) -> dict[str, float]:
    """Flat scalars for metrics_<split>.json (read by synthesize_results.py), in %/yr like stage 1."""
    out: dict[str, float] = {f"avg_CE_pct/{s}": float(100 * v) for s, v in t.ce["average"].items()}
    avg = t.vs_ours[t.vs_ours.goal == "average"].set_index("versus")
    for s, r in avg.iterrows():
        out[f"ours_minus_pct/{s}"] = float(100 * r.dCE)
        out[f"ours_minus_lo95_pct/{s}"] = float(100 * r.lo)
        out[f"ours_minus_hi95_pct/{s}"] = float(100 * r.hi)
    for r in t.consistency.itertuples():
        out[f"consistency_violations_pct/{r.strategy}"] = float(100 * r.any)
    if gate_table is not None and first_date is not None:
        out["skill_gate_open_pct"] = float(100 * gate_table[gate_table["date"] >= first_date]["open"].mean())
    return out


def write_tables(out: Path, t: Tables, gate_table: pd.DataFrame | None = None, lines: list[str] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t.weekly.to_csv(out / "weekly.csv.gz", index=False)
    t.per_goal.to_csv(out / "per_goal.csv", index=False)
    t.ce.to_csv(out / "ce_by_goal.csv")
    t.by_year.to_csv(out / "ce_by_year.csv")
    t.deltas.to_csv(out / "deltas.csv", index=False)
    t.vs_ours.to_csv(out / "vs_ours.csv", index=False)
    t.consistency.to_csv(out / "consistency.csv", index=False)
    if gate_table is not None:
        gate_table.to_csv(out / "skill_gate.csv", index=False)
    if lines is not None:
        (out / "summary.md").write_text("\n".join(lines) + "\n")
