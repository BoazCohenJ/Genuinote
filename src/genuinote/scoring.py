"""Pure decision logic (no audio, no model): where to sample a song and how to turn clip logits
into a verdict. Kept separate so it can be unit-tested."""
from __future__ import annotations

import math
from typing import Sequence

LIKELY_AI = "likely_ai"
POSSIBLE_AI = "possible_ai"
LIKELY_HUMAN = "likely_human"
TOO_SHORT = "too_short"
VERDICTS = (LIKELY_AI, POSSIBLE_AI, LIKELY_HUMAN, TOO_SHORT)


def crop_starts(n_samples: int, clip: int, crops: int = 4, span: Sequence[float] = (0.10, 0.90)) -> list[int]:
    """Start offsets of `crops` clips spread evenly over span[0]..span[1] of the song.

    Matches how the model was validated. Songs shorter than one clip return [] ; songs too short to
    fit the span get fewer, overlapping-free clips from the start."""
    if n_samples < clip:
        return []
    lo = int(span[0] * n_samples)
    hi = int(span[1] * n_samples) - clip
    if hi < lo:  # short song: use what fits, from the beginning
        fit = n_samples // clip
        return [i * clip for i in range(min(crops, fit))]
    if crops == 1:
        return [(lo + hi) // 2]
    return [lo + (hi - lo) * k // (crops - 1) for k in range(crops)]


def aggregate(logits: Sequence[float]) -> float:
    """Song logit = mean of clip logits (what validation used)."""
    if not logits:
        raise ValueError("no clips")
    return float(sum(logits) / len(logits))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def verdict(song_logit: float, thresholds: dict) -> str:
    """thresholds: {"likely": t1, "possible": t2} in logit space, t1 >= t2.

    "likely" was set so about 0.5 % of human songs in validation score above it, "possible" ~2 %."""
    if song_logit > thresholds["likely"]:
        return LIKELY_AI
    if song_logit > thresholds["possible"]:
        return POSSIBLE_AI
    return LIKELY_HUMAN


def display_score(song_logit: float, thresholds: dict) -> int:
    """0-100 score for people: 50 sits on the "possible" threshold, 75 on "likely"."""
    lo, hi = thresholds["possible"], thresholds["likely"]
    width = max(hi - lo, 1e-3)
    # map lo -> 0 and hi -> ln(3) so sigmoid gives 0.5 and 0.75
    return int(round(100 * sigmoid((song_logit - lo) * math.log(3) / width)))


def at_least(v: str, floor: str) -> bool:
    """True if verdict v is at least as AI-leaning as floor (likely_ai > possible_ai > likely_human)."""
    order = {LIKELY_AI: 2, POSSIBLE_AI: 1, LIKELY_HUMAN: 0, TOO_SHORT: -1}
    return order.get(v, -1) >= order[floor]
