"""Experiment D: combine weak GO signals into a confidence level.

No single signal has to be right; it only has to differ a little from random. D breeds a pool of
POOL_SIZE GO/HOLD rules (experiment C, one seed each) on the training rows, each picked on the
validation rows. Each pool rule must be selective: GO on MIN_GO_RATE to POOL_MAX_GO_RATE of the
training rows. On every batch, each rule whose conditions hold votes for its bet: +1 for
"no 0", -1 for "a 0". The net vote gives the call:

- strong GO: net vote of STRONG_VOTES or more in one direction (several signals agree)
- weak GO:   net vote of 1 up to STRONG_VOTES - 1
- HOLD:      votes cancel out, or no rule fires

Each level is scored on its own GO calls against chance (20.6% for no 0, 79.4% for a 0). The
question is whether stacked signals (strong GO) stray from chance more clearly than weak ones,
in either direction, compared with the same pipeline on known-random digits.
"""
import math

from .config import POOL_MAX_GO_RATE, POOL_SIZE, STRONG_VOTES
from .evolve import evolve, split_columns
from .genome import Space, feature_menu, threshold_ranges
from .samples import feature_names
from .scoring import BASE_RATE

LEVELS = ("strong", "weak")


def prepare(samples, experiment: str):
    """Space and split columns for samples labelled with a split."""
    columns = feature_names(samples)
    data = split_columns(samples, columns)
    space = Space(feature_menu(columns), threshold_ranges({c: data["train"][c] for c in columns}),
                  experiment)
    return space, data


def build_pool(space, data, seed: int, size: int = POOL_SIZE, go_max: float = POOL_MAX_GO_RATE,
               **evolve_options):
    """size GO/HOLD rules, each from its own GA run (seeds seed*1000+1 to seed*1000+size).

    Each rule must say GO on at most go_max of the training rows, so the rules stay selective and
    a strong GO means several of them agreeing at the same moment.
    """
    space.go_max = go_max
    return [evolve(space, data, seed * 1000 + i, **evolve_options)[0] for i in range(1, size + 1)]


def net_votes(space, pool, rows):
    """Per row: (rules firing for "no 0") - (rules firing for "a 0")."""
    totals = [0] * len(rows["y"])
    for rule in pool:
        vote = 1 if rule["direction"] == "no 0" else -1
        for i, fires in enumerate(space.fires(rule, rows)):
            if fires:
                totals[i] += vote
    return totals


def level_of(vote: int, strong: int = STRONG_VOTES):
    """'strong', 'weak' or None (HOLD) for a net vote."""
    if abs(vote) >= strong:
        return "strong"
    return "weak" if vote else None


def level_scores(votes, ys, strong: int = STRONG_VOTES, base: float = BASE_RATE):
    """GO calls, hits, hit rate, expected hit rate and z-score for each confidence level.

    A GO call bets "no 0" when the net vote is positive (chance 0.2059) and "a 0" when negative
    (chance 0.7941); calls in both directions are pooled within a level.
    """
    out = {}
    for level in LEVELS:
        calls = hits = 0
        expected = variance = 0.0
        for vote, y in zip(votes, ys):
            if level_of(vote, strong) != level:
                continue
            chance = base if vote > 0 else 1 - base
            calls += 1
            hits += (y == 1) if vote > 0 else (y == 0)
            expected += chance
            variance += chance * (1 - chance)
        z = (hits - expected) / math.sqrt(variance) if variance else 0.0
        out[level] = {"calls": calls, "hits": hits,
                      "hit_rate": hits / calls if calls else float("nan"),
                      "expected_rate": expected / calls if calls else float("nan"),
                      "z": z, "expected": expected, "variance": variance}
    return out


def pool_levels(level_results):
    """Pool one level's scores over several windows into calls, hits, rates and a z-score."""
    calls = sum(r["calls"] for r in level_results)
    hits = sum(r["hits"] for r in level_results)
    expected = sum(r["expected"] for r in level_results)
    variance = sum(r["variance"] for r in level_results)
    z = (hits - expected) / math.sqrt(variance) if variance else 0.0
    return {"calls": calls, "hits": hits, "hit_rate": hits / calls if calls else float("nan"),
            "expected_rate": expected / calls if calls else float("nan"), "z": z,
            "expected": expected, "variance": variance}


def run_combined(samples, seed: int, **evolve_options):
    """Experiment D on samples labelled with a split: pool, votes and test scores per level."""
    space, data = prepare(samples, "C")
    pool = build_pool(space, data, seed, **evolve_options)
    test = level_scores(net_votes(space, pool, data["test"]), data["test"]["y"])
    return {"seed": seed, "pool": [space.describe(r) for r in pool], "levels": test}
