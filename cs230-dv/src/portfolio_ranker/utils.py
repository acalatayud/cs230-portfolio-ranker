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

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "pyportfolioopt", "cvxpy", "clarabel", "torch", "yfinance",
            "transformers", "pyarrow"]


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


def load_checkpoint(path: Path, model=None, map_location=None) -> dict:
    """Load a checkpoint saved by save_checkpoint; restores model weights if a model is given."""
    import torch
    if not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    state = torch.load(path, weights_only=False, map_location=map_location)
    if model is not None:
        model.load_state_dict(state["state_dict"])
    return state


def save_net(net, folder: Path, filename: str, **meta) -> str:
    """One network as <folder>/<filename>: class name, constructor arguments and weights (on the CPU, so it loads
    on any device). Returns filename."""
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    save_checkpoint({"arch": type(net).__name__, "init_kwargs": net.init_kwargs, "state_dict": weights, **meta},
                    folder / filename)
    return filename


def load_net(folder: Path, filename: str, architectures: dict, device: str = "cpu"):
    """A network saved by save_net, rebuilt from `architectures` ({class name: class}), in eval mode."""
    import torch
    state = load_checkpoint(folder / filename, map_location="cpu")
    with torch.random.fork_rng():                       # building a net must not move the global RNG
        net = architectures[state["arch"]](**state["init_kwargs"])
    net.load_state_dict(state["state_dict"])
    return net.to(device).eval()


def fingerprint(*frames: pd.DataFrame) -> str:
    """Short hash of the input data, so a result can be matched to the exact data it came from."""
    h = hashlib.sha256()
    for df in frames:
        h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
        h.update(",".join(map(str, df.columns)).encode())
    return h.hexdigest()[:16]


def file_fingerprint(*paths: Path | None) -> str:
    """Short hash of input files (a directory: every file in it), so a result can be matched to its data."""
    h = hashlib.sha256()
    for p in paths:
        if p is None:
            continue
        p = Path(p)
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file():
                h.update(f.name.encode())
                with open(f, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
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
                   name: str = "run.json", config_module=None) -> Path:
    """Write a manifest next to the results: what was run, on which data, code and environment.
    config_module: the module of fixed settings to record (default: config.py, stage 1)."""
    config_module = config_module or config
    manifest = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_s": round(time.time() - started, 1),
        "command": " ".join(sys.argv),
        "args": args,
        "package_version": __version__,
        "git_commit": _git_commit(Path(__file__).parent),
        "code_fingerprint": code_fingerprint(),
        "data_fingerprint": data_hash,
        "config": {k: getattr(config_module, k) for k in dir(config_module) if k.isupper()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _versions(),
        **(extra or {}),
    }
    path = out_dir / name
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return path
