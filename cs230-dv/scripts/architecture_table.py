"""Architecture comparison of the forecasters, from the runs already logged in the main repo.

Reads data/processed/results/runs.jsonl (written by the main repo's forecaster.py) and trains nothing.
It covers GRU / LSTM / Transformer / 1D CNN, with and without news, for the risk and the return target,
3 seeds each, under the baseline-stage protocol (500 stocks, train 2010-2017, dev 2018, validation
2019-01 to 2020-06). It also prints the learning-rate check on the GRU.

Run from the main repo root:

  .venv/bin/python cs230-dv/scripts/architecture_table.py
"""
import json
from pathlib import Path

import pandas as pd

RUNS = Path("data/processed/results/runs.jsonl")
OUT = Path("cs230-dv/experiments/forecasters")
ORDER = ["gru", "lstm", "transformer", "cnn"]


def numbers(prefix: str, value, out: dict) -> None:
    """Flatten nested dicts of numbers into out, with dotted names."""
    if isinstance(value, dict):
        for k, v in value.items():
            numbers(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = float(value)


def load() -> pd.DataFrame:
    rows = []
    for i, line in enumerate(RUNS.open()):
        r = json.loads(line)
        c, res = r["config"], r.get("results")
        if c.get("script") != "forecaster.py" or not isinstance(res, dict):
            continue
        row = dict(line=i, encoder=c["encoder"], seed=c["seed"], lr=c["lr"], max_epochs=c["epochs"],
                   steps=c["steps"], target=c.get("target", "vol"), news=bool(c.get("news", False)),
                   loss=c.get("mu_loss", ""), sweep="opt" in c, params=res.get("params"),
                   epochs_run=res.get("epochs"))
        hist = res.get("dev_nll_hist") or res.get("dev_ic_hist") or []
        row["dev_history"] = " ".join(f"{x:.4f}" for x in hist)
        for split in ("train", "dev", "val"):
            numbers(split, res.get(split), row)
        numbers("val_trailing_vol_ref", res.get("val_trailing_vol_ref"), row)
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main() -> None:
    df = load()
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = [c for c in df.columns if c.split(".")[0] in ("train", "dev", "val", "val_trailing_vol_ref")]

    sweep = df[df["sweep"] & (df["max_epochs"] > 1)]
    for target in ("vol", "alpha"):
        part = sweep[sweep["target"] == target]
        cols = [m for m in metrics if part[m].notna().any()]
        rows = []
        for (news, enc), g in part.groupby(["news", "encoder"]):
            row = {"news": "yes" if news else "no", "encoder": enc, "seeds": len(g),
                   "parameters": g["params"].iloc[0], "epochs run": f"{g['epochs_run'].mean():.1f}"}
            for m in cols:
                row[m] = f"{g[m].mean():.4f} ± {g[m].std():.4f}"
            rows.append(row)
        table = pd.DataFrame(rows)
        table["_o"] = table["encoder"].map({e: i for i, e in enumerate(ORDER)})
        table = table.sort_values(["news", "_o"]).drop(columns="_o")
        table.to_csv(OUT / f"architecture_comparison_{target}.csv", index=False)
        print(f"\n## Target: {'risk (volatility)' if target == 'vol' else 'return'}; mean ± sd over seeds\n")
        print(markdown(table))

    lr = df[~df["sweep"] & (df["target"] == "vol") & (df["encoder"] == "gru") & (df["seed"] == 0)]
    cols = ["line", "lr", "max_epochs", "steps", "epochs_run"] + [m for m in metrics if lr[m].notna().any()]
    lr[cols].to_csv(OUT / "learning_rate_check.csv", index=False)
    print("\n## Learning-rate check (GRU, risk target, seed 0)\n")
    print(markdown(lr[cols].round(4)))

    print("\n## Dev loss by epoch, seed 0 of each architecture (sweep runs)\n")
    for r in sweep[sweep["seed"] == 0].sort_values(["target", "news", "encoder"]).itertuples():
        print(f"{r.target:5s} news={str(r.news):5s} {r.encoder:11s} {r.dev_history}")
    print(f"\nwrote tables to {OUT}")


if __name__ == "__main__":
    main()
