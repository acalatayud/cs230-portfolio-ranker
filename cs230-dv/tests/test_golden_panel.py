"""Regression for stage 2 (panel): the restructured code reproduces the v2 code's outputs on the synthetic panel.

tests/golden_panel/ holds the outputs of the code in SOURCE_COMMIT (the v2 code, before the CS230 restructuring and
the simple policy), made by regenerate_from_commit.sh:
  forecasts/   the deep forecasters (1 seed, 2 epochs) and HAR: forecast files, training table, yearly scores
  val/         the rolling-origin evaluation with the certified ranker v2 as ours, every v2 ablation and DeepPPP
Checks:
  1. build_forecasts reproduces forecasts/;
  2. a panel experiment with ranker.ours = "learned" reproduces every table in val/ (train -> checkpoints ->
     evaluate, so saving and reloading the models changes nothing);
  3. the simple policy (ours by default) reproduces the v2 "untrained structure" rows: it is that structure in
     closed form.
To regenerate after a deliberate change: python tests/test_golden_panel.py --regenerate (then update SOURCE_COMMIT).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GOLDEN = Path(__file__).parent / "golden_panel"
UNTRAINED_V2 = "Certified, untrained (structure only)"
TOL = dict(rtol=1e-9, atol=1e-12)


def _forecast_params():
    from portfolio_ranker.panel.params import PanelForecastParams
    return PanelForecastParams(synthetic=True, seeds=1, max_epochs=2, return_forecast=True)


def _learned_params(forecasts: Path):
    from portfolio_ranker.panel.params import (
        PanelDataParams,
        PanelExperimentParams,
        PanelPublishedParams,
        PanelRankerParams,
    )
    return PanelExperimentParams(
        data=PanelDataParams(synthetic=True, forecasts=str(forecasts / "deep_price.npz"),
                             har=str(forecasts / "har.npz"), use_return_forecast=True),
        ranker=PanelRankerParams(ours="learned", ablations=True, seeds=1, wf_folds=1, wf_epochs=1, wf_seeds=1),
        published=PanelPublishedParams(enabled=True, seeds=1))


def _simple_params(forecasts: Path):
    from portfolio_ranker.panel.params import PanelDataParams, PanelExperimentParams, PanelPublishedParams
    return PanelExperimentParams(
        data=PanelDataParams(synthetic=True, forecasts=str(forecasts / "deep_price.npz"),
                             har=str(forecasts / "har.npz")),
        published=PanelPublishedParams(enabled=False))


def build_forecasts(out: Path) -> Path:
    """Forecasts into out/data/forecasts/, tables into out/forecasters/; returns the data folder's forecasts/."""
    import torch

    from portfolio_ranker.panel.forecast import build
    torch.set_num_threads(1)
    model_dir = out / "forecasters"
    model_dir.mkdir(parents=True, exist_ok=True)
    build(_forecast_params(), model_dir, out / "data", "cpu")
    return out / "data" / "forecasts"


def run_experiment(model_dir: Path, params) -> Path:
    from portfolio_ranker.panel.run import main
    model_dir.mkdir(parents=True, exist_ok=True)
    params.save(model_dir / "params.json")
    main(["--model_dir", str(model_dir), "--threads", "1", "--workers", "1", "--device", "cpu"])
    return model_dir / "val"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def forecast_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("golden_panel_forecasts")
    return out, build_forecasts(out)


@pytest.fixture(scope="module")
def learned_dir(tmp_path_factory):
    return run_experiment(tmp_path_factory.mktemp("golden_panel_learned"), _learned_params(GOLDEN / "forecasts"))


@pytest.fixture(scope="module")
def simple_dir(tmp_path_factory):
    return run_experiment(tmp_path_factory.mktemp("golden_panel_simple"), _simple_params(GOLDEN / "forecasts"))


def _golden(sub: str, pattern: str = "*") -> list[str]:
    return sorted(p.name for p in (GOLDEN / sub).glob(pattern) if p.is_file())


@pytest.mark.slow
@pytest.mark.parametrize("name", _golden("forecasts", "*.npz"))
def test_forecast_arrays_match_reference(forecast_dir, name):
    _, produced = forecast_dir
    a, b = np.load(produced / name, allow_pickle=True), np.load(GOLDEN / "forecasts" / name, allow_pickle=True)
    assert sorted(a.files) == sorted(b.files)
    for k in b.files:
        if np.issubdtype(b[k].dtype, np.floating):
            np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=f"{name}:{k}")
        else:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{name}:{k}")


@pytest.mark.slow
@pytest.mark.parametrize("name", _golden("forecasts", "*.csv"))
def test_forecast_tables_match_reference(forecast_dir, name):
    out, _ = forecast_dir
    pd.testing.assert_frame_equal(_read(out / "forecasters" / name), _read(GOLDEN / "forecasts" / name),
                                  check_exact=False, **TOL)


@pytest.mark.slow
@pytest.mark.parametrize("name", _golden("val"))
def test_learned_experiment_matches_reference(learned_dir, name):
    if name.endswith(".md"):
        assert (learned_dir / name).read_text() == (GOLDEN / "val" / name).read_text()
    else:
        pd.testing.assert_frame_equal(_read(learned_dir / name), _read(GOLDEN / "val" / name), check_exact=False,
                                      **TOL)


@pytest.mark.slow
@pytest.mark.parametrize("table", ["weekly.csv.gz", "per_goal.csv"])
def test_simple_policy_is_the_untrained_v2_structure(simple_dir, table):
    from portfolio_ranker.panel.config import OURS_SIMPLE
    new = _read(simple_dir / table)
    old = _read(GOLDEN / "val" / table)
    new = new[new.strategy == OURS_SIMPLE].drop(columns="strategy").reset_index(drop=True)
    old = old[old.strategy == UNTRAINED_V2].drop(columns="strategy").reset_index(drop=True)
    assert len(new) and len(new) == len(old)
    pd.testing.assert_frame_equal(new, old, check_exact=False, **TOL)


def regenerate() -> None:
    """Rewrite tests/golden_panel/{forecasts,val} from the current code."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    produced = build_forecasts(tmp)
    shutil.rmtree(GOLDEN / "forecasts", ignore_errors=True)
    (GOLDEN / "forecasts").mkdir(parents=True)
    for f in ("har.npz", "deep_price.npz"):
        shutil.copy(produced / f, GOLDEN / "forecasts" / f)
    for f in ("forecast_training.csv", "forecast_scores.csv"):
        shutil.copy(tmp / "forecasters" / f, GOLDEN / "forecasts" / f)
    val = run_experiment(tmp / "learned", _learned_params(GOLDEN / "forecasts"))
    shutil.rmtree(GOLDEN / "val", ignore_errors=True)
    (GOLDEN / "val").mkdir()
    for f in val.iterdir():
        if f.name not in ("run.json", "train_run.json"):
            shutil.copy(f, GOLDEN / "val" / f.name)
    print(f"rewrote {GOLDEN}/forecasts and {GOLDEN}/val; update {GOLDEN}/SOURCE_COMMIT")


if __name__ == "__main__":
    if "--regenerate" not in sys.argv:
        raise SystemExit("usage: python tests/test_golden_panel.py --regenerate")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    regenerate()
