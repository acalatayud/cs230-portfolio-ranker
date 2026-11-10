"""End-to-end smoke test on synthetic data."""
import json

import pytest

from cs230_baselines.cli import main


@pytest.mark.slow
def test_pipeline_runs_and_writes_every_output(tmp_path):
    comparison = main(["--synthetic", "--no-lstm", "--no-mv", "--results-dir", str(tmp_path)])
    out = tmp_path / "synthetic_val"
    for f in ["forecasters.csv", "risk_forecasters.csv", "diagnostics.csv", "per_goal.csv", "ce_by_goal.csv",
              "summary.csv", "results_table.tex", "run.json"]:
        assert (out / f).exists(), f
    manifest = json.loads((out / "run.json").read_text())
    assert manifest["args"]["synthetic"] is True and manifest["data_fingerprint"]
    assert comparison.ce.notna().all().all()
