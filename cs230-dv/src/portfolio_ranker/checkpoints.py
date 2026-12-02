"""Save and restore a trained experiment in its directory (CS230: weights live next to params.json).

  <model_dir>/fitted.joblib            forecasters, risk model, SPY ratio, ranker evaluation context
  <model_dir>/checkpoints/index.json   which network file belongs to which strategy, in report order
  <model_dir>/checkpoints/*.pt         one file per network and seed (state dict + constructor arguments)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from torch import nn

from .model.certified import CertifiedPolicy
from .model.penalty import GoalRanker
from .model.published import DeepPPPNet, DLPONet
from .training.forecasters import FittedReturns, FittedRisk
from .training.published import PublishedModels
from .training.ranker import TrainedRankers, TrainedVariant
from .utils import load_net, save_net

ARCHITECTURES: dict[str, type[nn.Module]] = {c.__name__: c for c in (CertifiedPolicy, GoalRanker, DeepPPPNet, DLPONet)}


@dataclass
class PolicyContext:
    """What the ranker strategies carry over from the training weeks into evaluation."""
    tickers: list[str]
    miss_pv: np.ndarray                 # predicted variance of the base mix, dev weeks (risk-miss history)
    miss_rv: np.ndarray                 # its realized variance
    ca_start: np.ndarray                # cost-aware base holdings at the end of dev


@dataclass
class TrainedExperiment:
    risk: FittedRisk
    returns: FittedReturns
    spy_ratio: float
    rankers: TrainedRankers | None = None
    published: PublishedModels | None = None
    policy: PolicyContext | None = None


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _load(folder: Path, filename: str) -> nn.Module:
    return load_net(folder, filename, ARCHITECTURES)


def save_trained(model_dir: Path, trained: TrainedExperiment) -> None:
    folder = Path(model_dir) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    index: dict = {"variants": [], "deep_ppp": {}, "dlpo": []}
    if trained.rankers is not None:
        for v in trained.rankers.variants:
            files = [save_net(n, folder, f"{_slug(v.name)}_s{s}.pt", variant=v.name, kind=v.kind, config=v.config,
                               seed=s) for s, n in enumerate(v.nets)]
            index["variants"].append({"name": v.name, "kind": v.kind, "config": v.config, "files": files})
        index["ranker_choice"] = trained.rankers.choice
    if trained.published is not None:
        for goal, nets in trained.published.deep_ppp.items():
            index["deep_ppp"][goal] = [save_net(n, folder, f"deep_ppp_{_slug(goal)}_s{s}.pt", seed=s)
                                       for s, n in enumerate(nets)]
        index["dlpo"] = [save_net(n, folder, f"dlpo_s{s}.pt", seed=s) for s, n in enumerate(trained.published.dlpo)]
        index["dlpo_scale"] = trained.published.dlpo_scale
        for key, models in (("deep_ppp_cash", trained.published.deep_ppp_cash),
                            ("dlpo_cash", trained.published.dlpo_cash)):
            index[key] = {goal: [save_net(n, folder, f"{key}_{_slug(goal)}_s{s}.pt", seed=s)
                                 for s, n in enumerate(nets)] for goal, nets in models.items()}
    (folder / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    joblib.dump({"risk": trained.risk, "returns": trained.returns, "spy_ratio": trained.spy_ratio,
                 "policy": trained.policy}, Path(model_dir) / "fitted.joblib")


def load_trained(model_dir: Path) -> TrainedExperiment:
    model_dir = Path(model_dir)
    if not (model_dir / "fitted.joblib").exists():
        raise FileNotFoundError(f"{model_dir} has no trained models; run train.py --model_dir {model_dir} first")
    fitted = joblib.load(model_dir / "fitted.joblib")
    folder = model_dir / "checkpoints"
    index = json.loads((folder / "index.json").read_text())
    rankers = published = None
    if index["variants"]:
        variants = [TrainedVariant(v["name"], v["kind"], [_load(folder, f) for f in v["files"]], v["config"])
                    for v in index["variants"]]
        rankers = TrainedRankers(variants, history=None, choice=index.get("ranker_choice", {}))
    if index["dlpo"]:
        deep_ppp = {g: [_load(folder, f) for f in files] for g, files in index["deep_ppp"].items()}
        cash = {key: {g: [_load(folder, f) for f in files] for g, files in index.get(key, {}).items()}
                for key in ("deep_ppp_cash", "dlpo_cash")}
        published = PublishedModels(deep_ppp, [_load(folder, f) for f in index["dlpo"]], index["dlpo_scale"],
                                    **cash)
    return TrainedExperiment(fitted["risk"], fitted["returns"], fitted["spy_ratio"], rankers, published,
                             fitted["policy"])
