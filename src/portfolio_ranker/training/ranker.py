"""Train the certified ranker (ours), its ablations and the penalty-based ranker variants.

The certified ranker's candidate and number of epochs are chosen by walk-forward over 2014-2018, then it is
trained once on 2005-2018 for that many epochs; validation is never used to choose.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, replace

import pandas as pd
from torch import nn

from ..config import OURS
from ..data.weeks import concat_weeks
from ..params import RankerConfig, RankerParams
from .certified import train_certified, walk_forward_select
from .penalty import train_ranker
from .weeks import PolicyWeeks

log = logging.getLogger(__name__)

CERTIFIED = OURS
PENALTY = "Goal-conditioned ranker, consistency by penalty"
PENALTY_ABLATIONS = {
    "Ranker, trained on base holdings (milestone ranker)": {"own_holdings": False},
    "Ranker, no consistency loss": {"consistency_weight": 0.0},
    "Ranker, no trade band or cap": {"use_gate": False, "max_turnover": None},
}


@dataclass
class TrainedVariant:
    name: str
    kind: str                           # "certified" or "penalty"
    nets: list[nn.Module]               # one per seed
    config: dict                        # CertifiedConfig or RankerConfig as a dict


@dataclass
class TrainedRankers:
    variants: list[TrainedVariant]      # in report order
    history: pd.DataFrame               # per variant, seed and epoch: train / dev loss and dev CE
    selection: pd.DataFrame | None = None   # walk-forward scores of the certified candidates
    choice: dict = field(default_factory=dict)


def fit_rankers(weeks: PolicyWeeks, params: RankerParams) -> TrainedRankers:
    seeds = params.seeds
    train_w, dev_w = weeks.train, weeks.dev
    variants: list[TrainedVariant] = []
    history: list[dict] = []

    all_w = concat_weeks(train_w, dev_w)
    cfg = params.certified_config()
    wf = params.walk_forward
    best, epochs, selection = walk_forward_select(all_w, cfg, seeds, wf, epochs=min(wf.epochs, params.max_epochs),
                                                  folds=weeks.folds)
    final = replace(cfg, **wf.candidates[best], max_epochs=epochs, keep_last=True)
    log.info("[ranker] walk-forward choice: %s, %d epochs; training %s on 2005-2018", best, epochs, CERTIFIED)

    def certified(name, c, fit_weeks=None, nets=None):
        if nets is None:
            nets = []
            for seed in range(seeds):
                net, hist = train_certified(fit_weeks, dev_w, c, seed)
                nets.append(net)
                in_sample = fit_weeks is all_w                  # 2018 is part of the fit: not a dev score
                history.extend({"variant": name, "seed": seed, "dev_in_sample": in_sample, **h} for h in hist)
        variants.append(TrainedVariant(name, "certified", nets, asdict(c)))
        return nets

    nets = certified(CERTIFIED, final, all_w)
    if params.ablations:
        certified("Certified ranker, no loss-limit controller", replace(final, use_controller=False), nets=nets)
        certified("Certified ranker, no trade bands", replace(final, use_band=False), all_w)
        certified("Certified ranker, cost-free stock mix (previous)", replace(final, cost_aware_mix=False), all_w)
        certified("Certified ranker, early-stopped on 2018 (previous protocol)", cfg, train_w)
        certified("Certified ranker, untrained", replace(cfg, max_epochs=0), train_w)
        certified("Certified ranker, untrained + risk-miss rule", replace(cfg, max_epochs=0, miss_rule=0.5), train_w)

    penalty = {PENALTY: {}, **(PENALTY_ABLATIONS if params.ablations else {})}
    for name, overrides in penalty.items():
        rcfg = RankerConfig(max_epochs=params.max_epochs, **overrides)
        log.info("[ranker] training: %s", name)
        nets = []
        for seed in range(seeds):
            net, hist = train_ranker(train_w, dev_w, rcfg, seed)
            nets.append(net)
            history += [{"variant": name, "seed": seed, "dev_in_sample": False, **h} for h in hist]
        variants.append(TrainedVariant(name, "penalty", nets, asdict(rcfg)))
    return TrainedRankers(variants, pd.DataFrame(history), selection, {"candidate": best, "epochs": epochs})
