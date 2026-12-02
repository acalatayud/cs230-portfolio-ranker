"""Hyperparameters of the stage-2 (panel) experiments, read from experiments/<name>/params.json.

  "pipeline": "panel"           PanelExperimentParams: the certified ranker v2, its ablations and every baseline,
                                rolling-origin (train.py / evaluate.py --split val|test)
  "pipeline": "panel_forecast"  PanelForecastParams: the deep risk and return forecasters (build_forecasts.py)

Data paths are relative to the data root (panel/config.py: --data_root, $PR_DATA_ROOT or <main repo>/data/processed).
Defaults reproduce the command-line defaults the v2 results were produced with. Runtime choices that do not
change the results (device, threads, worker processes) are command-line flags, not parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..params import CertifiedConfig, ParamsIO
from .config import FIRST_FORECAST_YEAR

# CertifiedConfig values the panel ranker is trained with unless params.json overrides them.
PANEL_CERTIFIED: dict[str, Any] = {"batch_starts": 16, "steps_per_epoch": 30, "rollout_weeks": 13, "keep_last": True}
# CertifiedConfig fields the panel trainer does not read (policy.train_policy always trains a fixed number of
# epochs, chosen by walk-forward; no exclusion goals on the panel; the shared mix is always the cost-aware one).
# Setting one in params.json would silently do nothing, so it is an error.
IGNORED_CERTIFIED = {"patience", "p_exclusion", "cost_aware_mix", "max_epochs", "keep_last"}


@dataclass
class PanelDataParams:
    synthetic: bool = False                     # fake panel: checks the code runs; never report its numbers
    panel: str = "panel/panel_1000.npz"
    top_n: int | None = None                    # keep the N most traded stocks each week (e.g. 500)
    news: str | None = None                     # FinBERT features (panel/news_build.py), e.g. "panel/news.npz"
    earnings: str | None = None                 # directory from panel/earnings.py, e.g. "earnings"
    forecasts: str | None = None                # deep forecasts (build_forecasts.py), e.g. "forecasts/deep_price.npz"
    use_return_forecast: bool = False           # also the deep return forecast in that file: Markowitz + deep
                                                # returns baselines, the skill gate, the learned ranker's tilt input
    har: str | None = None                      # HAR forecasts; computed on the fly when None
    illiquid_cost: float | None = None          # cost beyond the 500 most traded stocks (robustness check)


@dataclass
class PanelRankerParams:
    """Our policy and its ablations. ours = "simple": the closed-form policy (panel/simple.py; nothing to train);
    its ablations swap the risk forecast, drop the bands or the controller, and add the learned ranker v2.
    ours = "learned": the certified ranker v2 (learned tilt, exposure and band heads; the v2 experiments); its
    ablations are the v2 ones. The training settings below apply to the learned variants only."""
    ours: str = "simple"                        # "simple" | "learned"
    ablations: bool = False                     # one variant per removed or swapped component
    seeds: int = 3                              # final models per year, averaged
    wf_folds: int = 3                           # years before each evaluation year used for walk-forward selection
    wf_epochs: int = 8                          # epochs scored per fold (0 = the untrained structure)
    wf_seeds: int = 1
    certified: dict[str, Any] = field(default_factory=dict)      # overrides of PANEL_CERTIFIED / CertifiedConfig
    candidates: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"learned": {}, "learned + risk-miss rule": {"miss_rule": 0.5}})

    def __post_init__(self):
        if self.ours not in ("simple", "learned"):
            raise ValueError(f"ranker.ours must be 'simple' or 'learned', not {self.ours!r}")

    def certified_config(self) -> CertifiedConfig:
        ignored = IGNORED_CERTIFIED & set(self.certified)
        if ignored:
            raise ValueError(f"ranker.certified sets {sorted(ignored)}, which the panel trainer does not use "
                             "(epochs come from walk-forward selection: see ranker.wf_epochs)")
        return CertifiedConfig(**{**PANEL_CERTIFIED, **self.certified})


@dataclass
class PanelPublishedParams:
    enabled: bool = True                        # DeepPPP as published and DeepPPP + cash, one network per investor
    seeds: int = 3
    epochs: int = 400                           # with early stopping on the year before the evaluation year


@dataclass
class PanelExperimentParams(ParamsIO):
    pipeline: str = "panel"
    seed: int = 0                               # model k of a group uses seed + k
    data: PanelDataParams = field(default_factory=PanelDataParams)
    ranker: PanelRankerParams = field(default_factory=PanelRankerParams)
    published: PanelPublishedParams = field(default_factory=PanelPublishedParams)

    def __post_init__(self):
        if self.pipeline != "panel":
            raise ValueError(f"PanelExperimentParams needs pipeline 'panel', not {self.pipeline!r}")


@dataclass
class PanelForecastParams(ParamsIO):
    """Deep risk and return forecasters, refit every year (panel/forecast.py), and the HAR reference."""
    pipeline: str = "panel_forecast"
    seed: int = 0                               # model k of a year uses seed + k
    synthetic: bool = False
    panel: str = "panel/panel_1000.npz"
    news: str | None = None                     # omit for price-only forecasters
    earnings: str | None = None
    industry: str | None = None                 # industry.csv for the return targets; default: <earnings>/industry.csv
    output: str | None = None                   # default: forecasts/deep[_risk]_price[_news][_earn].npz
    har_output: str = "forecasts/har.npz"
    har_only: bool = False                      # only the HAR reference (CPU, minutes)
    return_forecast: bool = False               # also train the return forecaster (the simple policy needs only
                                                # risk; the return model is for the v2 ablations and baselines)
    seeds: int = 3
    first_year: int = FIRST_FORECAST_YEAR
    last_year: int | None = None                # default: the panel's last year (includes the test years)
    score_until: int = 2020                     # last year scored in forecast_scores.csv (2023 only after the test)
    max_epochs: int = 30
    patience: int = 4
    weeks_per_batch: int = 4
    lr: float = 1e-3
    hidden: int = 64                            # GRU units
    dropout: float = 0.1

    def __post_init__(self):
        if self.pipeline != "panel_forecast":
            raise ValueError(f"PanelForecastParams needs pipeline 'panel_forecast', not {self.pipeline!r}")

    def tag(self) -> str:
        inputs = ["price"] + (["news"] if self.news else []) + (["earn"] if self.earnings else [])
        return ("deep_" if self.return_forecast else "deep_risk_") + "_".join(inputs)

    def output_path(self) -> str:
        return self.output or f"forecasts/{self.tag()}.npz"


PIPELINES: dict[str, type] = {"panel": PanelExperimentParams, "panel_forecast": PanelForecastParams}

__all__ = ["IGNORED_CERTIFIED", "PANEL_CERTIFIED", "PIPELINES", "PanelDataParams", "PanelExperimentParams",
           "PanelForecastParams", "PanelPublishedParams", "PanelRankerParams"]
