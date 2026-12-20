"""Feature functions for Dataset 1.

Each sample predicts one target batch. Every feature here is built only from raw ticks and
stored digits that arrived before the target batch's first stored digit, so nothing from
the future can leak in.
"""
import math
from itertools import accumulate

BASE_RATE_HAS_ZERO = 1 - 0.9 ** 15  # chance a random 15-digit batch contains a 0


def prefix_counts(values, digit):
    """p[i] = how many of values[:i] equal `digit`. Window counts become p[end] - p[start]."""
    return [0] + list(accumulate(1 if v == digit else 0 for v in values))


def window_share(prefix, start, end):
    """Share of the counted digit in positions start..end-1."""
    n = end - start
    return (prefix[end] - prefix[start]) / n if n > 0 else 0.0


# Level -------------------------------------------------------------------------------

def zero_rate_last_k(batches, t, k):
    """Share of 0s in the k batches just before target batch t."""
    window = batches[t - k:t]
    return sum(b.count(0) for b in window) / sum(len(b) for b in window)


def z_score(share, p, n):
    """How far a share is from its expected value p, in units of normal wobble for n digits."""
    return (share - p) / math.sqrt(p * (1 - p) / n)


# Recency -----------------------------------------------------------------------------

def gaps_since_last_zero(stored):
    """g[s] = stored digits since the last 0 in stored[:s] (all of them if no 0 yet)."""
    gaps, gap = [], 0
    for d in stored:
        gaps.append(gap)
        gap = 0 if d == 0 else gap + 1
    gaps.append(gap)
    return gaps


def dry_streak(has_zero, t):
    """Batches in a row without a 0, counting back from the batch before t."""
    streak = 0
    for i in range(t - 1, -1, -1):
        if has_zero[i]:
            break
        streak += 1
    return streak


def zero_streak(has_zero, t, breaks=0):
    """Batches with a 0 in a row, counting back from the batch before t.

    Up to `breaks` batches without a 0 may interrupt the streak; they are skipped, not counted.
    The streak ends at the next batch without a 0. breaks=0 is a strict streak.
    """
    streak, left = 0, breaks
    for i in range(t - 1, -1, -1):
        if has_zero[i]:
            streak += 1
        elif left:
            left -= 1
        else:
            break
    return streak


# Momentum ----------------------------------------------------------------------------

def ema_before_each_batch(has_zero, alpha, start=BASE_RATE_HAS_ZERO):
    """e[t] = running score before batch t; rises after batches with a 0, fades after those without."""
    scores, score = [], start
    for x in has_zero:
        scores.append(score)
        score = alpha * (1 if x else 0) + (1 - alpha) * score
    scores.append(score)
    return scores


# Barrier -----------------------------------------------------------------------------

def four_runs(stored):
    """r[s] = how many stored 4s in a row end stored[:s]."""
    runs, run = [], 0
    for d in stored:
        runs.append(run)
        run = run + 1 if d == 4 else 0
    runs.append(run)
    return runs
