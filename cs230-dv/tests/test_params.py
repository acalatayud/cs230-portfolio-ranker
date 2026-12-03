"""params.json handling: round trip, dotted updates, defaults and unknown keys."""
import json

import pytest

from portfolio_ranker.params import CertifiedConfig, ExperimentParams


def test_round_trip(tmp_path):
    p = ExperimentParams().updated({"ranker.enabled": True, "ranker.certified.lr": 1e-3, "seed": 7})
    p.save(tmp_path / "params.json")
    assert ExperimentParams.load(tmp_path / "params.json") == p


def test_empty_file_gives_defaults(tmp_path):
    (tmp_path / "params.json").write_text("{}")
    assert ExperimentParams.load(tmp_path / "params.json") == ExperimentParams()


def test_certified_overrides_and_epochs():
    p = ExperimentParams().updated({"ranker.max_epochs": 5, "ranker.certified.deviation_weight": 0.1})
    cfg = p.ranker.certified_config()
    assert cfg == CertifiedConfig(max_epochs=5, deviation_weight=0.1)


def test_unknown_key_is_an_error(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps({"ranker": {"epochs": 3}}))
    with pytest.raises(KeyError, match="epochs"):
        ExperimentParams.load(tmp_path / "params.json")


def test_base_model_params_load():
    from pathlib import Path
    path = Path(__file__).parents[1] / "experiments" / "base_model" / "params.json"
    p = ExperimentParams.load(path)
    assert p.ranker.enabled and p.published
