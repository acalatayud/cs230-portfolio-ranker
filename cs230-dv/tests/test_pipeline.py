"""End-to-end smoke test on synthetic data: train.py and evaluate.py through `python -m portfolio_ranker`."""
import json

import pytest

from portfolio_ranker.cli import evaluate
from portfolio_ranker.cli.run import main


@pytest.mark.slow
def test_pipeline_runs_and_writes_every_output(tmp_path):
    comparison = main(["--synthetic", "--no-lstm", "--no-mv", "--model-dir", str(tmp_path)])
    for f in ["params.json", "train.log", "fitted.joblib", "checkpoints/index.json", "metrics_dev.json",
              "metrics_val.json", "val/forecasters.csv", "val/risk_forecasters.csv", "val/diagnostics.csv",
              "val/per_goal.csv", "val/ce_by_goal.csv", "val/summary.csv", "val/results_table.tex", "val/run.json"]:
        assert (tmp_path / f).exists(), f
    manifest = json.loads((tmp_path / "val" / "run.json").read_text())
    assert manifest["args"]["params"]["data"]["synthetic"] is True and manifest["data_fingerprint"]
    assert comparison.ce.notna().all().all()


@pytest.mark.slow
def test_test_split_runs_only_once(tmp_path):
    main(["--synthetic", "--no-lstm", "--no-mv", "--model-dir", str(tmp_path), "--split", "test"])
    with pytest.raises(SystemExit, match="already evaluated"):
        evaluate.main(["--model_dir", str(tmp_path), "--split", "test"])
