"""Stage-2 params.json: round trip, dispatch on "pipeline", validation, data paths."""
import json

import pytest

from portfolio_ranker.panel.config import DATA_ROOT_ENV, REPO_ROOT, data_root, resolve
from portfolio_ranker.panel.params import (
    PANEL_CERTIFIED,
    PanelExperimentParams,
    PanelForecastParams,
    PanelRankerParams,
)
from portfolio_ranker.params import ExperimentParams, load_params


def test_round_trip_and_dispatch(tmp_path):
    p = PanelExperimentParams().updated({"ranker.seeds": 1, "data.top_n": 500})
    p.save(tmp_path / "params.json")
    q = load_params(tmp_path / "params.json")
    assert isinstance(q, PanelExperimentParams) and q == p and q.ranker.ours == "simple"
    PanelForecastParams(news="panel/news.npz").save(tmp_path / "f.json")
    assert isinstance(load_params(tmp_path / "f.json"), PanelForecastParams)


def test_stage1_files_have_no_pipeline_key(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps({"seed": 1}))
    assert isinstance(load_params(tmp_path / "params.json"), ExperimentParams)
    (tmp_path / "params.json").write_text(json.dumps({"pipeline": "stage1", "seed": 1}))
    assert load_params(tmp_path / "params.json").seed == 1


def test_unknown_keys_and_pipelines_are_errors(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"pipeline": "panel", "ranker": {"sedes": 3}}))
    with pytest.raises(KeyError, match="sedes"):
        load_params(tmp_path / "a.json")
    (tmp_path / "b.json").write_text(json.dumps({"pipeline": "nope"}))
    with pytest.raises(KeyError, match="unknown pipeline"):
        load_params(tmp_path / "b.json")
    with pytest.raises(ValueError, match="ours"):
        PanelRankerParams(ours="fancy")


def test_certified_config_defaults_and_ignored_fields():
    cfg = PanelRankerParams().certified_config()
    assert all(getattr(cfg, k) == v for k, v in PANEL_CERTIFIED.items())
    assert PanelRankerParams(certified={"lr": 1e-3}).certified_config().batch_starts == 16    # merged, not replaced
    with pytest.raises(ValueError, match="patience"):
        PanelRankerParams(certified={"patience": 3}).certified_config()


def test_forecast_output_names_follow_the_inputs():
    assert PanelForecastParams().output_path() == "forecasts/deep_risk_price.npz"
    assert PanelForecastParams(news="n", earnings="e", return_forecast=True).output_path() == \
        "forecasts/deep_price_news_earn.npz"
    assert PanelForecastParams(output="forecasts/x.npz").output_path() == "forecasts/x.npz"


def test_data_root_order(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert data_root() == REPO_ROOT / "data" / "processed"
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path))
    assert data_root() == tmp_path
    assert data_root(tmp_path / "x") == tmp_path / "x"
    assert resolve("panel/p.npz", tmp_path) == tmp_path / "panel/p.npz"
    assert resolve("/abs/p.npz", tmp_path).as_posix() == "/abs/p.npz" and resolve(None, tmp_path) is None
