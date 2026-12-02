"""Figures for the report, drawn from the committed result tables. Reads CSVs only.

  .venv/bin/python cs230-dv/scripts/make_figures.py      # writes cs230-dv/figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = ROOT / "experiments", ROOT / "figures"

MARKOWITZ = "Markowitz + deep risk"
STRUCTURE = "Certified, untrained (structure only)"
TRAINED = "Certified ranker v2 (ours)"
PPP_CASH = "DeepPPP + cash"
PPP = "DeepPPP (Simon et al. 2025), as published"
CASH = "All cash"

# one colour per strategy, the same in every figure
COLOR = {MARKOWITZ: "#257de0", STRUCTURE: "#f47230", TRAINED: "#00b894", PPP_CASH: "#f2a600", CASH: "#666666"}
LABEL = {MARKOWITZ: "Markowitz + deep risk", STRUCTURE: "Ours, structure only", TRAINED: "Ours, trained",
         PPP_CASH: "DeepPPP + cash", PPP: "DeepPPP as published", CASH: "All cash"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOALS = ["gamma=3", "gamma=5 (unseen)", "gamma=9", "gamma=18", "gamma=26 (unseen)", "gamma=35",
         "gamma=9, loss-averse"]
GOAL_TICKS = ["3", "5*", "9", "18", "26*", "35", "9, loss-\naverse"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
})


def table(run: str, name: str) -> pd.DataFrame:
    return pd.read_csv(EXP / run / name)


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_differences() -> None:
    """Ours minus Markowitz + deep risk, average over investors, with 95% intervals, in all four runs."""
    runs = [("v2_dev_500", "Development, 500"), ("v2_dev_1000", "Development, 1000"),
            ("v2_test_500", "Test, 500 (primary)"), ("v2_test_1000", "Test, 1000")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (run, _) in enumerate(runs):
        d = table(run, "deltas.csv")
        d = d[d["goal"] == "average"].set_index("strategy")
        for off, s in ((0.16, STRUCTURE), (-0.16, TRAINED)):
            r = d.loc[s]
            y = len(runs) - 1 - i + off
            ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=COLOR[s], lw=2, solid_capstyle="round")
            ax.plot(100 * r["dCE"], y, "o", color=COLOR[s], ms=7, mec="white", mew=1.5,
                    label=LABEL[s] if i == 0 else None)
            ax.annotate(f"{100 * r['dCE']:+.1f}", (100 * r["hi"], y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1.2)
    ax.set_yticks(range(len(runs)), [name for _, name in runs][::-1])
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in average CE against Markowitz + deep risk, % per year (95% interval)")
    ax.set_title("Our policy against the strongest Markowitz baseline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig1_differences.png")


def fig_by_investor() -> None:
    panels = [("v2_dev_1000", "Development 2015-2020, 1000 stocks"), ("v2_test_500", "Test 2021-2023, 500 stocks")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, (run, title) in zip(axes, panels):
        ce = table(run, "per_goal.csv").pivot(index="goal", columns="strategy", values="CE").loc[GOALS] * 100
        x = list(range(len(GOALS)))
        ax.axhline(ce[CASH].iloc[0], color=COLOR[CASH], lw=1.5, ls="--", label=LABEL[CASH])
        for s in (MARKOWITZ, STRUCTURE, TRAINED, PPP_CASH):
            _by_gamma(ax, x, ce[s], s)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(x, GOAL_TICKS)
        ax.set_xlabel("Risk aversion gamma (* never trained on)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("CE, % per year")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "fig2_by_investor.png")


def _by_gamma(ax, x, y, s) -> None:
    """Line over the six risk aversions; the loss-averse investor is a separate point, not part of the line."""
    ax.plot(x[:-1], y.iloc[:-1], color=COLOR[s], lw=2, marker="o", ms=5, mec="white", mew=1, label=LABEL[s])
    ax.plot(x[-1:], y.iloc[-1:], color=COLOR[s], lw=0, marker="o", ms=6, mec="white", mew=1)


def fig_by_year() -> None:
    dev = table("v2_dev_1000", "ce_by_year.csv").set_index("strategy")
    test = table("v2_test_1000", "ce_by_year.csv").set_index("strategy")
    ce = pd.concat([dev, test], axis=1) * 100
    years = [int(c) for c in ce.columns]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(years, ce.loc[CASH], color=COLOR[CASH], lw=1.5, ls="--", label=LABEL[CASH])
    for s in (MARKOWITZ, STRUCTURE, TRAINED, PPP_CASH):
        ax.plot(years, ce.loc[s], color=COLOR[s], lw=2, marker="o", ms=5, mec="white", mew=1, label=LABEL[s])
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(2020.5, color=MUTED, lw=1, ls=":")
    top = ax.get_ylim()[1]
    ax.text(2020.4, top, "development", ha="right", va="top", color=MUTED, fontsize=9)
    ax.text(2020.6, top, "test", ha="left", va="top", color=MUTED, fontsize=9)
    ax.set_xticks(years, [str(y) if y != 2020 else "2020\n(to June)" for y in years])
    ax.set_ylabel("Average CE over seven investors, % per year")
    ax.set_title("By year, 1000 stocks")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    save(fig, "fig3_by_year.png")


def fig_consistency() -> None:
    """Both measures: the more cautious investor holds more of a stock, or has the riskier portfolio."""
    c = table("v2_test_500", "consistency.csv").set_index("strategy") * 100
    rows = [PPP, PPP_CASH, MARKOWITZ, STRUCTURE, TRAINED]
    measures = [("stock", "Holds more of some stock (strict)", "#257de0", 0.19),
                ("variance", "Has the riskier portfolio", "#f2a600", -0.19)]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for col, label, color, off in measures:
        ax.barh([i + off for i in range(len(rows))], [c.loc[s, col] for s in rows], height=0.34, color=color,
                label=label)
        for i, s in enumerate(rows):
            ax.annotate(f"{c.loc[s, col]:.1f}%", (c.loc[s, col], i + off), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [LABEL[s] for s in rows])
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of investor pairs x weeks where the more cautious investor...")
    ax.set_title("Consistency violations, test years, 500 stocks")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig4_consistency.png")


def fig_invested() -> None:
    inv = table("v2_test_1000", "per_goal.csv").pivot(index="goal", columns="strategy", values="invested")
    inv = inv.loc[GOALS] * 100
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = list(range(len(GOALS)))
    for s in (MARKOWITZ, STRUCTURE, TRAINED):
        _by_gamma(ax, x, inv[s], s)
        ax.annotate(f"{inv[s].iloc[5]:.0f}%", (5, inv[s].iloc[5]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.set_xticks(x, GOAL_TICKS)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Risk aversion gamma (* never trained on)")
    ax.set_ylabel("Average share invested in stocks, %")
    ax.set_title("How much each policy invests, test years, 1000 stocks")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig5_invested.png")


if __name__ == "__main__":
    fig_differences()
    fig_by_investor()
    fig_by_year()
    fig_consistency()
    fig_invested()
