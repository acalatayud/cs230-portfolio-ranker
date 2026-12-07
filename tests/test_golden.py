"""Regression: the train -> save -> load -> evaluate pipeline reproduces the reference results on synthetic data.

tests/golden/ holds the outputs for `--synthetic --ranker --ranker-ablations --published --ranker-seeds 1
--ranker-epochs 2`, last regenerated for the corrected protocol (fair published baselines, strict walk-forward;
SOURCE_COMMIT says what changed). Any change to these numbers must be deliberate: regenerate the files and say why
in SOURCE_COMMIT and the commit message.
"""
from pathlib import Path

import pandas as pd
import pytest

from portfolio_ranker.cli.run import main

GOLDEN = Path(__file__).parent / "golden"
TRAINING_FILES = {"ranker_training.csv", "ranker_selection.csv"}     # written by train.py, next to params.json


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("golden_run")
    main(["--synthetic", "--ranker", "--ranker-ablations", "--published", "--ranker-seeds", "1",
          "--ranker-epochs", "2", "--model-dir", str(out)])
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(p.name for p in GOLDEN.glob("*.csv*")))
def test_matches_reference(run_dir, name):
    produced = run_dir / name.removesuffix(".gz") if name.removesuffix(".gz") in TRAINING_FILES \
        else run_dir / "val" / name.removesuffix(".gz")
    pd.testing.assert_frame_equal(pd.read_csv(produced), pd.read_csv(GOLDEN / name), check_exact=False, rtol=1e-9,
                                  atol=1e-12)
