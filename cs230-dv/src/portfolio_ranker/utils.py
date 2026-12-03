"""Experiment helpers (CS230 conventions): seeding, logging to <model_dir>/train.log, JSON metrics,
checkpoints and the run manifest."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, config

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "pyportfolioopt", "cvxpy", "torch", "yfinance"]


def set_seed(seed: int) -> None:
    """Seed every random number generator the experiment can touch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def set_logger(log_path: Path | None = None, verbose: bool = False) -> None:
    """Log to the console and, if log_path is given, append to that file (e.g. <model_dir>/train.log)."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        if getattr(h, "_portfolio_ranker", False):
            root.removeHandler(h)
            h.close()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    for h in handlers:
        h.setFormatter(logging.Formatter("%(message)s"))
        h._portfolio_ranker = True
        root.addHandler(h)
    for noisy in ("cvxpy", "yfinance", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def save_dict_to_json(d: dict, path: Path) -> None:
    """Metrics file (metrics_dev.json, metrics_val.json, ...); numpy scalars become floats."""
    Path(path).write_text(json.dumps(d, indent=2, default=_json_default) + "\n")


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def save_checkpoint(state: dict, path: Path) -> None:
    """torch.save with the parent directory created."""
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: Path, model=None) -> dict:
    """Load a checkpoint saved by save_checkpoint; restores model weights if a model is given."""
    import torch
    if not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    state = torch.load(path, weights_only=False)
    if model is not None:
        model.load_state_dict(state["state_dict"])
    return state


def fingerprint(*frames: pd.DataFrame) -> str:
    """Short hash of the input data, so a result can be matched to the exact data it came from."""
    h = hashlib.sha256()
    for df in frames:
        h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
        h.update(",".join(map(str, df.columns)).encode())
    return h.hexdigest()[:16]


def _git_commit(path: Path) -> str | None:
    """Commit of the repository that tracks this package ('-dirty' if it has local changes);
    None when the package is not under version control (e.g. inside a repo that ignores it)."""
    def git(*cmd: str) -> str:
        return subprocess.run(["git", *cmd], cwd=path, capture_output=True, text=True, check=True).stdout.strip()
    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)
        commit = git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--", ".") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def code_fingerprint() -> str:
    """Short hash of the package's source files: identifies the code even without git."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.rglob("*.py")):
        h.update(f.relative_to(Path(__file__).parent).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def write_manifest(out_dir: Path, args: dict, data_hash: str, started: float, extra: dict | None = None,
                   name: str = "run.json") -> Path:
    """Write a manifest next to the results: what was run, on which data, code and environment."""
    manifest = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_s": round(time.time() - started, 1),
        "command": " ".join(sys.argv),
        "args": args,
        "package_version": __version__,
        "git_commit": _git_commit(Path(__file__).parent),
        "code_fingerprint": code_fingerprint(),
        "data_fingerprint": data_hash,
        "config": {k: getattr(config, k) for k in dir(config) if k.isupper()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _versions(),
        **(extra or {}),
    }
    path = out_dir / name
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return path
