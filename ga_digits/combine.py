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

from .config import POOL_MAX_GO_RATE, POOL_SIZE, STREAK_K, STRONG_VOTES
from .evolve import evolve, split_columns
from .genome import Space, feature_menu, threshold_ranges
from .samples import feature_names
from .scoring import BASE_RATE

LEVELS = ("strong", "weak")
STREAKS = ("after_right", "after_wrong")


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
    return {level: score_calls([call(v, y, base) for v, y in zip(votes, ys)
                                if level_of(v, strong) == level])
            for level in LEVELS}


def call(vote: int, y: int, base: float = BASE_RATE):
    """(right, chance) for one GO call: bets "no 0" if the vote is positive, "a 0" if negative."""
    if vote > 0:
        return y == 1, base
    return y == 0, 1 - base


def score_calls(calls):
    """Calls, hits, hit rate, expected hit rate and z-score for a list of (right, chance)."""
    hits = sum(right for right, _ in calls)
    expected = sum(chance for _, chance in calls)
    variance = sum(chance * (1 - chance) for _, chance in calls)
    n = len(calls)
    z = (hits - expected) / math.sqrt(variance) if variance else 0.0
    return {"calls": n, "hits": hits, "hit_rate": hits / n if n else float("nan"),
            "expected_rate": expected / n if n else float("nan"),
            "z": z, "expected": expected, "variance": variance}


def streak_scores(votes, ys, k: int = STREAK_K, strong: int = STRONG_VOTES,
                  base: float = BASE_RATE):
    """Back-to-back check: does a run of strong GOs tell you about the next one?

    Strong GO calls are taken in time order. "after_right" scores every strong GO whose k
    previous strong GOs were all right; "after_wrong" every one whose k previous were all wrong.
    If a run of hits means an edge is "on", after_right should beat chance; if a run of misses
    means it is "off", after_wrong should fall below chance.
    """
    strong_calls = [call(v, y, base) for v, y in zip(votes, ys) if level_of(v, strong) == "strong"]
    groups = {name: [] for name in STREAKS}
    for i in range(k, len(strong_calls)):
        previous = [right for right, _ in strong_calls[i - k:i]]
        if all(previous):
            groups["after_right"].append(strong_calls[i])
        elif not any(previous):
            groups["after_wrong"].append(strong_calls[i])
    return {name: score_calls(group) for name, group in groups.items()}


def streak_calls(votes, ys, ids, k: int = STREAK_K, strong: int = STRONG_VOTES):
    """The batches behind the back-to-back check, so each batch can be counted once.

    Returns {"after_right": [...], "after_wrong": [...]}, each item a dict with the batch id, the
    bet ("no 0" or "a 0"), whether it was right, and the local chance: the share of the other
    batches in the same block where that bet would have been right. The local chance allows for
    blocks that simply had more or fewer 0s than usual.
    """
    n, no0 = len(ys), sum(ys)
    strong_rows = [i for i, v in enumerate(votes) if level_of(v, strong) == "strong"]
    out = {name: [] for name in STREAKS}
    for j in range(k, len(strong_rows)):
        previous = [call(votes[i], ys[i])[0] for i in strong_rows[j - k:j]]
        name = "after_right" if all(previous) else "after_wrong" if not any(previous) else None
        if name is None:
            continue
        i = strong_rows[j]
        others_no0 = (no0 - ys[i]) / (n - 1)
        bet = "no 0" if votes[i] > 0 else "a 0"
        out[name].append({"batch_id": ids[i], "bet": bet, "right": call(votes[i], ys[i])[0],
                          "local_chance": others_no0 if bet == "no 0" else 1 - others_no0})
    return out


def distinct_calls(call_lists):
    """Merge call lists from several runs, keeping each (batch, bet) once.

    Returns (calls, conflicts): calls is a list of (right, chance) using the local chance, and
    conflicts counts batches that different runs bet on in opposite directions.
    """
    seen = {}
    for calls in call_lists:
        for c in calls:
            seen.setdefault((c["batch_id"], c["bet"]), c)
    bets = {}
    for batch_id, bet in seen:
        bets.setdefault(batch_id, set()).add(bet)
    conflicts = sum(len(b) > 1 for b in bets.values())
    return [(c["right"], c["local_chance"]) for c in seen.values()], conflicts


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
    votes = net_votes(space, pool, data["test"])
    ids = [row.get("batch_id", i) for i, row in enumerate(samples) if row["split"] == "test"]
    test = level_scores(votes, data["test"]["y"])
    streaks = streak_scores(votes, data["test"]["y"])
    return {"seed": seed, "pool": [space.describe(r) for r in pool], "levels": test,
            "streaks": streaks, "streak_calls": streak_calls(votes, data["test"]["y"], ids)}
