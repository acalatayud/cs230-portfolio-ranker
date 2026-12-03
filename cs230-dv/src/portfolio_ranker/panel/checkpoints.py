"""Save and restore the models of a rolling-origin experiment (CS230: weights live next to params.json).

  <model_dir>/checkpoints/<year>/index.json        per variant: chosen candidate, epochs, config overrides, files
  <model_dir>/checkpoints/<year>/<variant>_s<k>.pt  certified ranker (and ablations) trained before <year>
  <model_dir>/checkpoints/<year>/<label>_<goal>_s<k>.pt   DeepPPP, one network per investor

Every evaluation year has its own models (trained on earlier years only), so the val and test splits keep theirs
side by side. Forecaster checkpoints (build_forecasts.py) use the same file format.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from torch import nn

from ..model.certified import CertifiedPolicy
from ..model.published import DeepPPPNet
from ..params import CertifiedConfig
from ..utils import load_net, save_net
from .forecasters import Forecaster

ARCHITECTURES: dict[str, type[nn.Module]] = {c.__name__: c for c in (CertifiedPolicy, DeepPPPNet, Forecaster)}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def year_dir(model_dir: Path, year: int) -> Path:
    return Path(model_dir) / "checkpoints" / str(year)


def _index(folder: Path) -> dict:
    path = folder / "index.json"
    return json.loads(path.read_text()) if path.exists() else {"rankers": {}, "deep_ppp": {}}


def _write_index(folder: Path, index: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def clear_year(model_dir: Path, year: int) -> None:
    """Remove a year's checkpoints before retraining it, so no stale network is ever loaded."""
    folder = year_dir(model_dir, year)
    if folder.exists():
        for f in folder.iterdir():
            f.unlink()


def save_ranker(model_dir: Path, year: int, variant: str, models: list[nn.Module], seeds: list[int],
                candidate: str, epochs: int, overrides: dict[str, Any]) -> None:
    folder = year_dir(model_dir, year)
    files = [save_net(m, folder, f"{_slug(variant)}_s{s}.pt", variant=variant, year=year, seed=s)
             for m, s in zip(models, seeds, strict=True)]
    index = _index(folder)
    index["rankers"][variant] = dict(candidate=candidate, epochs=epochs, overrides=overrides, files=files)
    _write_index(folder, index)


def load_ranker(model_dir: Path, year: int, variant: str, cfg: CertifiedConfig,
                device: str = "cpu") -> tuple[list[nn.Module], CertifiedConfig]:
    """The variant's networks for `year` and the configuration they decide with (candidate overrides, epochs)."""
    folder = year_dir(model_dir, year)
    entry = _index(folder)["rankers"].get(variant)
    if entry is None:
        raise FileNotFoundError(f"no '{variant}' models for {year} in {folder}: run train.py on this split first")
    models = [load_net(folder, f, ARCHITECTURES, device) for f in entry["files"]]
    return models, replace(cfg, **entry["overrides"], max_epochs=entry["epochs"])


def save_deep_ppp(model_dir: Path, year: int, label: str, goal: str, nets: list[nn.Module], seeds: list[int]) -> None:
    folder = year_dir(model_dir, year)
    files = [save_net(n, folder, f"{_slug(label)}_{_slug(goal)}_s{s}.pt", label=label, goal=goal, year=year, seed=s)
             for n, s in zip(nets, seeds, strict=True)]
    index = _index(folder)
    index["deep_ppp"].setdefault(label, {})[goal] = files
    _write_index(folder, index)


def load_deep_ppp(model_dir: Path, year: int, label: str, goal: str, device: str = "cpu") -> list[nn.Module]:
    folder = year_dir(model_dir, year)
    files = _index(folder)["deep_ppp"].get(label, {}).get(goal)
    if files is None:
        raise FileNotFoundError(f"no '{label}' models for {goal}, {year} in {folder}: run train.py on this split first")
    return [load_net(folder, f, ARCHITECTURES, device) for f in files]
