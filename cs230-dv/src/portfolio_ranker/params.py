"""Hyperparameters. Each experiment directory holds a params.json (CS230 convention). Its "pipeline" key says
which experiment it describes:

  (absent)          stage 1, 37 stocks: ExperimentParams below; model configs (CertifiedConfig, RankerConfig) are
                    built from it. Defaults reproduce the original command line defaults, so {} is valid.
  "panel"           stage 2, 500/1000-stock panel, rolling-origin evaluation: panel/params.py
  "panel_forecast"  stage 2 deep risk and return forecasters (build_forecasts.py): panel/params.py

load_params() reads any of them."""
from __future__ import annotations

import dataclasses
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CertifiedConfig:
    """Certified ranker (ours): network, training and evaluation-time switches."""
    rollout_weeks: int = 13
    batch_starts: int = 32
    steps_per_epoch: int = 50
    max_epochs: int = 40
    patience: int = 6
    lr: float = 3e-4
    policy_lr_mult: float = 3.0
    weight_decay: float = 1e-4
    hidden: int = 32
    dropout: float = 0.2
    deviation_weight: float = 0.5
    use_band: bool = True
    p_exclusion: float = 0.25
    p_loss_averse: float = 0.25
    p_start_invested: float = 0.5
    controller_eta: float = 1.0
    use_controller: bool = True
    mix_arch: str = "linear"
    use_miss: bool = True                   # risk-miss signal as an input to exposure and bands
    miss_rule: float = 0.0                  # fixed exposure scaling (realized / predicted variance)^-miss_rule
    cost_aware_mix: bool = True             # shared mix from the cost-aware Markowitz path (else cost-free)
    keep_last: bool = False                 # keep the final epoch (no early stopping), for fixed-length training


@dataclass
class RankerConfig:
    """Goal-conditioned ranker with consistency by penalty (v1, kept as a baseline)."""
    rollout_weeks: int = 13
    batch_starts: int = 32
    steps_per_epoch: int = 50
    max_epochs: int = 40
    patience: int = 6
    lr: float = 3e-4
    weight_decay: float = 1e-4
    hidden: int = 32
    dropout: float = 0.2
    consistency_weight: float = 10.0
    drawdown_weight: float = 1.0
    deviation_weight: float = 0.5
    policy_lr_mult: float = 10.0     # band, cash and FiLM heads
    band: float = 0.02               # initial no-trade band
    max_turnover: float | None = 0.25
    use_gate: bool = True               # no-trade band on/off
    own_holdings: bool = True           # False: milestone ranker (base holdings)
    p_exclusion: float = 0.25
    p_loss_averse: float = 0.25
    p_start_invested: float = 0.5


@dataclass
class DataParams:
    synthetic: bool = False             # fake market, to test the code offline; never report its numbers
    use_news: bool = False              # FinBERT news features from <data_dir>/news_sentiment.pkl
    data_dir: str = "data"


@dataclass
class ForecastParams:
    use_lstm: bool = True
    include_markowitz: bool = True      # the Markowitz baselines (slowest part of the backtest)


@dataclass
class WalkForwardParams:
    """Selection of the certified ranker: train before each year, score every epoch on that year."""
    years: list[int] = field(default_factory=lambda: [2014, 2015, 2016, 2017, 2018])
    epochs: int = 12                    # epochs scored per fold (0 = the untrained structure)
    strict: bool = True                 # rebuild each fold from earlier years only (mean return, HAR, cross-fitting)
    candidates: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"learned": {}, "learned + risk-miss rule": {"miss_rule": 0.5}})


@dataclass
class RankerParams:
    enabled: bool = False               # train the rankers; also adds the unseen and loss-averse investors
    ablations: bool = False             # one ablation per ranker component
    seeds: int = 3
    max_epochs: int = 40
    certified: dict[str, Any] = field(default_factory=dict)   # overrides of CertifiedConfig
    walk_forward: WalkForwardParams = field(default_factory=WalkForwardParams)

    def certified_config(self) -> CertifiedConfig:
        return CertifiedConfig(**{"max_epochs": self.max_epochs, **self.certified})


class ParamsIO:
    """params.json reading and writing, shared by every experiment kind (stage 1 and the panel)."""

    @classmethod
    def load(cls, path: Path):
        return from_dict(cls, json.loads(Path(path).read_text()))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    def updated(self, dotted: dict[str, Any]):
        """A copy with values set by dotted keys, e.g. {"ranker.certified.lr": 1e-3}."""
        d = dataclasses.asdict(self)
        for key, value in dotted.items():
            *parents, leaf = key.split(".")
            node = d
            for k in parents:
                node = node.setdefault(k, {})
            node[leaf] = value
        return from_dict(type(self), d)


@dataclass
class ExperimentParams(ParamsIO):
    seed: int = 0
    published: bool = False             # DeepPPP and Zhang et al.'s LSTM portfolio (needs the ranker's weeks)
    data: DataParams = field(default_factory=DataParams)
    forecast: ForecastParams = field(default_factory=ForecastParams)
    ranker: RankerParams = field(default_factory=RankerParams)


def load_params(path: Path):
    """Any experiment's params.json, as the dataclass its "pipeline" key names (absent: stage 1)."""
    data = json.loads(Path(path).read_text())
    kind = data.get("pipeline", "stage1")
    if kind == "stage1":
        data.pop("pipeline", None)
        return from_dict(ExperimentParams, data)
    # imported here, not at the top: panel/params.py imports this module
    from .panel.params import PIPELINES
    if kind not in PIPELINES:
        raise KeyError(f"{path}: unknown pipeline {kind!r} (expected stage1, {', '.join(PIPELINES)})")
    return from_dict(PIPELINES[kind], data)


def from_dict(cls: type, data: dict[str, Any]):
    """Build a (nested) dataclass from a dict; unknown keys are an error, missing keys take defaults."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown {cls.__name__} parameters: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        kind = hints[name]
        if dataclasses.is_dataclass(kind) and isinstance(value, dict):
            value = from_dict(kind, value)
        elif typing.get_origin(kind) is list and isinstance(value, tuple | list):
            value = list(value)
        kwargs[name] = value
    return cls(**kwargs)


__all__ = ["CertifiedConfig", "DataParams", "ExperimentParams", "ForecastParams", "ParamsIO", "RankerConfig",
           "RankerParams", "WalkForwardParams", "from_dict", "load_params"]
