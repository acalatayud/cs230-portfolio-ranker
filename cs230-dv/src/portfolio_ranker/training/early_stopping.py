"""Full-batch training with early stopping on a dev score (used by the published baselines)."""
from __future__ import annotations

from collections.abc import Callable

from torch import nn


def train_with_early_stopping(model: nn.Module, step: Callable[[], None], score: Callable[[], float], epochs: int,
                              every: int, patience: int) -> tuple[nn.Module, float, int]:
    """Calls step() once per epoch and score() every `every` epochs; keeps the parameters with the best dev
    score (higher is better). Returns (model in eval mode, best score, epochs run)."""
    best, best_state, bad = score(), {k: v.clone() for k, v in model.state_dict().items()}, 0
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        step()
        if epoch % every == 0:
            model.eval()
            s = score()
            if s > best + 1e-6:
                best, bad, best_state = s, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model.eval(), best, epoch
