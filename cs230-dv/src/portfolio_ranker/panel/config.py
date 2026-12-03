"""Fixed settings of the stage-2 (panel) protocol: evaluation years, trading cost, investors, data location.

Tunable hyperparameters live in experiments/<name>/params.json (see panel/params.py), not here.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..goals import EXTRA_GOALS, GOALS

# Rolling-origin evaluation: each year is decided by models trained on earlier years only. Each entry is
# (year, last day whose holding period may be evaluated or None for the whole year).
VAL_YEARS: list[tuple[int, str | None]] = [(2015, None), (2016, None), (2017, None), (2018, None), (2019, None),
                                           (2020, "2020-06-30")]
TEST_YEARS: list[tuple[int, str | None]] = [(2021, None), (2022, None), (2023, None)]    # once, at the end
SPLITS = {"val": VAL_YEARS, "test": TEST_YEARS}

COST = 0.001                    # trading cost per unit of turnover (10 basis points)
FIRST_FORECAST_YEAR = 2012      # first year the deep and HAR forecasters predict

# Our policy, as named in the result tables: the simple policy (panel/simple.py, the default) or, for the v2
# experiments and as an ablation, the learned certified ranker v2.
OURS_SIMPLE = "Shared mix + Merton share (ours)"
OURS_LEARNED = "Certified ranker v2 (ours)"
EVAL_GOALS = [g for g in GOALS if not g.excluded] + EXTRA_GOALS   # no sector tags on the panel: no ESG investor

# Paths. REPO_ROOT is the main repository (it holds data/raw and data/processed); cs230-dv sits inside it.
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT_ENV = "PR_DATA_ROOT"


def data_root(override: str | Path | None = None) -> Path:
    """Directory that relative data paths in params.json are read from: the --data_root flag, else the
    PR_DATA_ROOT environment variable, else <main repo>/data/processed."""
    if override is not None:
        return Path(override)
    if os.environ.get(DATA_ROOT_ENV):
        return Path(os.environ[DATA_ROOT_ENV])
    return REPO_ROOT / "data" / "processed"


def resolve(path: str | Path | None, root: Path) -> Path | None:
    """A params.json path: absolute as is, relative under the data root, None stays None."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else root / p
