"""Experiment E: a library of rules that take turns (Sunday's regime view).

From manual trading: an approach works for a while, then stops while a different one takes
over; you keep watching until yours comes back. So rules are not rebuilt and thrown away. E:

1. Library: breed GO/HOLD rules (experiment C, selective) once, on several stretches of the first
   LIBRARY_BATCHES batches, so they suit different periods. Then keep them fixed.
2. Watch: paper-trade every rule on every later batch, none of which it has seen. Each call
   carries the rule's record over its previous RECORD_CALLS calls (a z-score against chance).
3. Switch detector: record z >= Z_ON means the rule is "on" (follow it); z <= -Z_ON means it is
   "reversed" (reliably wrong: bet against it); anything else is "waiting".
4. Decision: on each batch, GO with the firing rule most clearly in charge (largest |record|
   among on / reversed rules), else HOLD.

If regimes exist, a rule's recent record predicts its next calls: "on" calls beat chance and
"reversed" calls fall below it, more than random digits allow.
"""
from .combine import call, score_calls
from .config import (LIBRARY_BATCHES, LIBRARY_SEEDS, LIBRARY_STEP, LIBRARY_TRAIN,
                     LIBRARY_VALIDATION, MIN_RECORD, POOL_MAX_GO_RATE, RECORD_CALLS, Z_ON)
from .evolve import evolve, split_columns
from .genome import Space, feature_menu, threshold_ranges
from .samples import feature_names
from .scoring import BASE_RATE

STATES = ("on", "reversed", "waiting")


def library_windows(n: int = LIBRARY_BATCHES, train: int = LIBRARY_TRAIN,
                    validation: int = LIBRARY_VALIDATION, step: int = LIBRARY_STEP):
    """Start of each breeding stretch inside the first n batches."""
    return list(range(0, n - (train + validation) + 1, step))


def build_library(samples, seed: int, n: int = LIBRARY_BATCHES, train: int = LIBRARY_TRAIN,
                  validation: int = LIBRARY_VALIDATION, step: int = LIBRARY_STEP,
                  seeds_per_window: int = LIBRARY_SEEDS, go_max: float = POOL_MAX_GO_RATE,
                  **evolve_options):
    """[(space, rule, description)]: rules bred on stretches of the first n samples, duplicates dropped."""
    columns = feature_names(samples)
    library, seen = [], set()
    for w, start in enumerate(library_windows(n, train, validation, step)):
        rows = [dict(r, split="train" if i < train else "validation")
                for i, r in enumerate(samples[start:start + train + validation])]
        data = split_columns(rows, columns)
        space = Space(feature_menu(columns), threshold_ranges({c: data["train"][c] for c in columns}),
                      "C")
        space.go_max = go_max
        for k in range(seeds_per_window):
            rule = evolve(space, data, seed * 1000 + w * 10 + k, **evolve_options)[0]
            text = space.describe(rule)
            if text not in seen:
                seen.add(text)
                library.append((space, rule, text))
    return library


def watch(library, samples, start: int, record: int = RECORD_CALLS, min_record: int = MIN_RECORD,
          base: float = BASE_RATE):
    """Paper-trade every rule on samples[start:], in time order.

    One event per call: t (position in the watched stretch), batch_id, rule (library index), bet,
    right, chance, and z_before: the rule's record over its last `record` calls before this one
    (None until it has min_record calls). Only past calls feed z_before.
    """
    watched = samples[start:]
    rows = split_columns([dict(r, split="test") for r in watched], feature_names(samples))["test"]
    events = []
    for index, (space, rule, _) in enumerate(library):
        vote = 1 if rule["direction"] == "no 0" else -1
        history = []
        for t, fires in enumerate(space.fires(rule, rows)):
            if not fires:
                continue
            recent = history[-record:]
            z = score_calls(recent)["z"] if len(recent) >= min_record else None
            right, chance = call(vote, rows["y"][t], base)
            events.append({"t": t, "batch_id": watched[t].get("batch_id", start + t), "rule": index,
                           "bet": rule["direction"], "right": right, "chance": chance,
                           "z_before": z})
            history.append((right, chance))
    events.sort(key=lambda e: (e["t"], e["rule"]))
    return events


def state(z, z_on: float = Z_ON):
    """'on', 'reversed', 'waiting', or None while the record is too short."""
    if z is None:
        return None
    if z >= z_on:
        return "on"
    return "reversed" if z <= -z_on else "waiting"


def flip(bet: str) -> str:
    return "a 0" if bet == "no 0" else "no 0"


def acted(event, z_on: float = Z_ON):
    """(right, chance) of acting as the state says: follow the rule, or bet against it if reversed."""
    if state(event["z_before"], z_on) == "reversed":
        return not event["right"], 1 - event["chance"]
    return event["right"], event["chance"]


def persistence(events, z_on: float = Z_ON):
    """Does the recent record predict the next call? Scores per state, acted on as the state says."""
    return {name: score_calls([acted(e, z_on) for e in events if state(e["z_before"], z_on) == name])
            for name in STATES}


def decide(events, z_on: float = Z_ON):
    """GO with the firing rule most clearly in charge on each batch; batches with none are HOLD."""
    best = {}
    for e in events:
        if state(e["z_before"], z_on) in ("on", "reversed"):
            if e["t"] not in best or abs(e["z_before"]) > abs(best[e["t"]]["z_before"]):
                best[e["t"]] = e
    decisions = []
    for t in sorted(best):
        e = best[t]
        right, chance = acted(e, z_on)
        reversed_ = state(e["z_before"], z_on) == "reversed"
        decisions.append({"t": t, "batch_id": e["batch_id"], "rule": e["rule"],
                          "bet": flip(e["bet"]) if reversed_ else e["bet"],
                          "right": right, "local_chance": chance})
    return decisions


def run_regime(samples, seed: int, n: int = LIBRARY_BATCHES, **evolve_options):
    """Experiment E on time-ordered samples: library from the first n, watched on the rest."""
    library = build_library(samples, seed, n=n, **evolve_options)
    events = watch(library, samples, n)
    decisions = decide(events)
    return {"seed": seed, "library": [text for _, _, text in library], "events": events,
            "persistence": persistence(events), "decisions": decisions,
            "decision_score": score_calls([(d["right"], d["local_chance"]) for d in decisions]),
            "watched": len(samples) - n}
