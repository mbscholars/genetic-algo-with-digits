"""Score a rule's probabilities against what happened.

Every rule outputs p = P(y = 1), the chance that the next batch has no 0. Three scores:

- Log-loss skill (the fitness): 1 - (rule's mean log-loss / base-rate log-loss). The base rate
  is what random digits give, P(y = 1) = 0.9^15 = 0.2059, so 0 means "no better than knowing
  the base rate" and anything above 0 is an edge. Base-rate log-loss on random data is about
  0.508 nats.
- Brier skill score: the same idea with squared error. Tracked, not used for selection.
- Expected calibration error (ECE): how far stated probabilities are from what happened, averaged
  over 10 equal-width bins of p. Tracked, not used for selection.

Probabilities are clipped to [0.01, 0.99] so one confident miss cannot dominate the log-loss.
"""
import math

from .config import BATCH_SIZE

BASE_RATE = 0.9 ** BATCH_SIZE  # P(y = 1) if digits are random: 0.2059
P_MIN, P_MAX = 0.01, 0.99


def clip(p: float) -> float:
    return min(max(p, P_MIN), P_MAX)


def log_loss(ps, ys) -> float:
    """Mean log-loss in nats of probabilities ps (of y = 1) against labels ys."""
    total = 0.0
    for p, y in zip(ps, ys):
        p = clip(p)
        total -= math.log(p) if y == 1 else math.log(1 - p)
    return total / len(ys)


def brier(ps, ys) -> float:
    """Mean squared error of probabilities ps against labels ys."""
    return sum((clip(p) - y) ** 2 for p, y in zip(ps, ys)) / len(ys)


def log_loss_skill(ps, ys, base: float = BASE_RATE) -> float:
    """1 - log-loss / base-rate log-loss on the same labels. Above 0 beats the base rate."""
    return 1 - log_loss(ps, ys) / log_loss([base] * len(ys), ys)


def brier_skill(ps, ys, base: float = BASE_RATE) -> float:
    """1 - Brier / base-rate Brier on the same labels. Above 0 beats the base rate."""
    return 1 - brier(ps, ys) / brier([base] * len(ys), ys)


def ece(ps, ys, bins: int = 10) -> float:
    """Expected calibration error: weighted mean |average p - share of y = 1| over p-bins."""
    groups = {}
    for p, y in zip(ps, ys):
        p = clip(p)
        groups.setdefault(min(int(p * bins), bins - 1), []).append((p, y))
    n = len(ys)
    return sum(len(g) / n * abs(sum(p for p, _ in g) / len(g) - sum(y for _, y in g) / len(g))
               for g in groups.values())


def selective_scores(fires, ys, direction: str, base: float = BASE_RATE):
    """Score a GO/HOLD rule only on the batches where it says GO.

    direction is "no 0" (bets y = 1, chance 0.2059) or "a 0" (bets y = 0, chance 0.7941).
    z is how many standard errors the GO hit rate sits above chance: it weighs the size of the
    edge by the number of calls, so 6 of 6 right counts for less than 30 of 40.
    p_value is the one-sided chance of a z this high if the digits were random.
    """
    chance = base if direction == "no 0" else 1 - base
    target = 1 if direction == "no 0" else 0
    calls = sum(fires)
    hits = sum(1 for f, y in zip(fires, ys) if f and y == target)
    z = (hits - calls * chance) / math.sqrt(calls * chance * (1 - chance)) if calls else 0.0
    return {"coverage": calls / len(ys), "calls": calls, "hits": hits,
            "hit_rate": hits / calls if calls else float("nan"), "chance": chance,
            "lift": hits / calls - chance if calls else 0.0, "z": z,
            "p_value": 0.5 * math.erfc(z / math.sqrt(2))}
