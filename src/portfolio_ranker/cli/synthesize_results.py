"""Collect metrics_<split>.json of every experiment under a directory into one markdown table (CS230).

  python synthesize_results.py --parent_dir experiments [--split dev] [--match "avg_CE_pct/"]

Rows are metrics, columns are experiments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect(parent_dir: Path, split: str) -> pd.DataFrame:
    cols = {}
    for path in sorted(parent_dir.rglob(f"metrics_{split}.json")):
        cols[str(path.parent.relative_to(parent_dir)) or "."] = json.loads(path.read_text())
    return pd.DataFrame(cols)


def to_markdown(table: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.2f}" if isinstance(v, int | float) and not isinstance(v, bool) else ("" if v is None else str(v))
    lines = ["| metric | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(cell(v) for v in row) + " |" for name, row in table.iterrows()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(prog="synthesize_results", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent_dir", "--parent-dir", type=Path, default=Path("experiments"))
    ap.add_argument("--split", default="val", choices=["dev", "val", "test"])
    ap.add_argument("--match", default="", help="keep only metrics whose name contains this text")
    ap.add_argument("--out", type=Path, default=None, help="also write the table to this markdown file")
    args = ap.parse_args(argv)

    table = collect(args.parent_dir, args.split)
    if table.empty:
        print(f"no metrics_{args.split}.json under {args.parent_dir}")
        return table
    table = table[table.index.str.contains(args.match, regex=False)]
    text = to_markdown(table.astype(object).where(table.notna(), None))
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return table


if __name__ == "__main__":
    main()
