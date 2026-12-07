"""train.py / evaluate.py on a 500 or 1000-stock experiment folder (params.json with "pipeline": "panel")."""
import json
from pathlib import Path

import pytest

from portfolio_ranker.cli import evaluate, panel

EXPERIMENTS = Path(__file__).parents[1] / "experiments"
REPORTED = ["v2_dev_500", "v2_dev_1000", "v2_dev_1000_cost25", "v2_test_500", "v2_test_1000",
            "prices_only_dev_500", "prices_only_test_500"]


def write(tmp_path, **params):
    (tmp_path / "params.json").write_text(json.dumps({"pipeline": "panel", **params}))
    return tmp_path


def test_options_become_command_line_arguments():
    assert panel.to_argv({"top_n": 500, "ablations": True, "news": None, "no_published": False,
                          "illiquid_cost": 0.0025}) == ["--top-n", "500", "--ablations", "--illiquid-cost", "0.0025"]


def test_forecast_file_follows_the_inputs():
    assert panel.forecast_file({"news": "n.npz", "earnings": "e", "out": "f"}) == Path("f/deep_price_news_earn.npz")
    assert panel.forecast_file({"out": "f"}) == Path("f/deep_price.npz")


def test_only_panel_folders_are_dispatched(tmp_path):
    assert panel.panel_params(tmp_path) is None                              # no params.json
    (tmp_path / "params.json").write_text("{}")
    assert panel.panel_params(tmp_path) is None                              # the 37-stock pipeline
    assert panel.panel_params(EXPERIMENTS / "base_model") is None
    assert panel.panel_params(write(tmp_path, split="val"))["split"] == "val"


def test_the_split_must_match_the_folder(tmp_path):
    with pytest.raises(SystemExit, match="--split test"):
        evaluate.main(["--model_dir", str(write(tmp_path, split="test")), "--split", "val"])


def test_existing_results_are_not_overwritten(tmp_path):
    (write(tmp_path, split="val") / "per_goal.csv").write_text("x\n")
    with pytest.raises(SystemExit, match="already holds results"):
        evaluate.main(["--model_dir", str(tmp_path), "--split", "val"])


@pytest.mark.parametrize("name", REPORTED)
def test_reported_folders_carry_their_settings(name):
    params = panel.panel_params(EXPERIMENTS / name)
    assert params is not None and params["split"] == ("test" if "_test_" in name else "val")
    recorded = json.loads((EXPERIMENTS / name / "run.json").read_text())["args"]
    for key in ("panel", "forecasts", "har"):
        assert params["evaluate"][key] == recorded[key]
    assert str(params["evaluate"].get("top_n")) == recorded["top_n"]
