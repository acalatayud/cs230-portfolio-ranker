"""Investor goals.

Each goal has numeric settings used by the baselines and the metrics, plus
plain-language descriptions (with paraphrases) that the goal-conditioned
ranker will read later through a sentence encoder.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .config import MAX_W, TAGS, UNIVERSE


@dataclass(frozen=True)
class Goal:
    name: str
    risk_aversion: float   # gamma in U = sum_d R_d - gamma/2 sum_d R_d^2 - cost * turnover (backtest.py)
    max_drawdown: float    # largest acceptable loss from the portfolio's peak (0.10 = 10%)
    max_weight: float = MAX_W   # largest share of the portfolio in one stock
    excluded: tuple = ()   # sectors or tags to avoid, e.g. ("tobacco", "oil")
    strictness: int = 0    # higher = more cautious; used for the consistency check


# The milestone's four investors: gamma 3/9/18/35 would put about 100/70/35/18% in the S&P 500
# (mu/sigma^2 of SPY over the training years). Loss limits are ours (satisficing metric), plus one
# goal with exclusions, which the milestone does not have.
GOALS = [
    Goal("gamma=3", risk_aversion=3.0, max_drawdown=0.35, strictness=1),
    Goal("gamma=9", risk_aversion=9.0, max_drawdown=0.25, strictness=2),
    Goal("gamma=18", risk_aversion=18.0, max_drawdown=0.15, strictness=3),
    Goal("gamma=35", risk_aversion=35.0, max_drawdown=0.10, strictness=4),
    Goal("gamma=9, no tobacco/oil", risk_aversion=9.0, max_drawdown=0.25, excluded=("tobacco", "oil"), strictness=2),
]


def is_excluded(ticker: str, goal: Goal) -> bool:
    """True if the goal forbids holding this stock (by sector or tag)."""
    labels = {UNIVERSE.get(ticker, "")} | set(TAGS.get(ticker, []))
    return any(x in labels for x in goal.excluded)


# ---------------------------------------------------------------------------
# Plain-language goal descriptions (for the goal-conditioned ranker, later).
# Keep some phrasings out of training to test generalization to new wording.
# ---------------------------------------------------------------------------
_RISK_PHRASES = {
    4: ["I am retiring soon and cannot afford to lose more than {dd}%.",
        "Safety comes first for me; I don't want to lose more than {dd}%.",
        "Please keep my risk low. A drop of more than {dd}% would really hurt.",
        "I need to protect my savings and keep losses under {dd}%."],
    3: ["I prefer to play it safe but want some growth; I could accept a {dd}% loss.",
        "Mostly low risk please, with losses no bigger than {dd}%.",
        "I am cautious with my money and would not want to lose more than {dd}%.",
        "Keep things fairly conservative; a {dd}% fall is my limit."],
    2: ["I want steady growth and can accept losses of up to {dd}%.",
        "A balance between growth and safety, with at most a {dd}% drop.",
        "Moderate risk is fine, but I would not want to lose more than {dd}%.",
        "I'm investing for the medium term and can live with a {dd}% dip."],
    1: ["I am young and want aggressive growth; losses up to {dd}% are okay.",
        "Maximize long-term returns. I can handle drops of {dd}% or more.",
        "High risk, high reward. I can tolerate a {dd}% fall.",
        "Growth is all that matters to me; a {dd}% loss won't scare me."],
}
_EXCLUSION_PHRASES = {
    "tobacco": ["no tobacco companies", "please avoid tobacco stocks", "nothing related to tobacco"],
    "oil": ["no oil companies", "avoid fossil fuel producers", "nothing in the oil industry"],
}


def goal_texts(goal: Goal, seed: int = 0) -> list[str]:
    """All paraphrases describing this goal in plain language."""
    rng = random.Random(seed)
    base = [p.format(dd=int(round(goal.max_drawdown * 100))) for p in _RISK_PHRASES[goal.strictness]]
    if not goal.excluded:
        return base
    texts = []
    for b in base:
        extras = [rng.choice(_EXCLUSION_PHRASES[x]) for x in goal.excluded]
        texts.append(f"{b} Also, {' and '.join(extras)}.")
    return texts


if __name__ == "__main__":
    for g in GOALS:
        print(f"== {g.name}")
        for t in goal_texts(g):
            print("  ", t)
