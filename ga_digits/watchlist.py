"""Watchlist: frozen genomes, tracked only on batches that arrive after the freeze.

A fair test of genomes that looked better than chance. They are frozen once into
data/watchlist.json (kept in git, never overwritten), as concrete rules: column, operator,
threshold, AND/OR, and the bet. After every fetch, `python -m ga_digits.watchlist` scores each one
only on batches that start after the freeze time, and shows its precision next to two baselines:

- chance: the precision of making that bet with no skill (20.6% for "no 0", 79.4% for "a 0")
- always: the precision of making the same bet on every new batch, as it actually turned out

"New" is decided by tick time, not batch number, so a restart of batch numbering cannot leak old
batches in. Research only: no live trading or real-money use of any rule.

Usage:
    python -m ga_digits.watchlist            # report on batches since the freeze
    python -m ga_digits.watchlist --freeze   # one time only: pick and freeze the genomes
"""
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .combine import call, score_calls
from .config import BATCHES_CSV, DATA_DIR, SAMPLES_CSV
from .scoring import BASE_RATE

WATCHLIST_JSON = DATA_DIR / "watchlist.json"
WATCH_SIZE = 10


def concrete(space, genome, reverse: bool = False):
    """A genome as a plain rule that no longer depends on its training ranges."""
    bet = genome["direction"]
    if reverse:
        bet = "a 0" if bet == "no 0" else "no 0"
    return {"bet": bet, "combine": genome["combine"], "reversed": reverse,
            "conditions": [{"column": space.column(c), "op": c["op"],
                            "threshold": space.threshold(c)} for c in space.active(genome)]}


def describe(rule) -> str:
    parts = [f"{c['column']} {c['op']} {c['threshold']:.4g}" for c in rule["conditions"]]
    condition = f" {rule['combine']} ".join(parts)
    if len(parts) > 1:
        condition = f"({condition})"
    against = " (betting against the original rule)" if rule.get("reversed") else ""
    return f"GO (bet: {rule['bet']} in next batch) IF {condition} ELSE HOLD{against}"


def fires(rule, row) -> bool:
    checks = [(float(row[c["column"]]) <= c["threshold"]) if c["op"] == "<="
              else (float(row[c["column"]]) >= c["threshold"]) for c in rule["conditions"]]
    return all(checks) if rule["combine"] == "AND" else any(checks)


def new_rows(samples, starts, after_epoch: int):
    """Samples whose batch starts after the freeze time, in time order."""
    return [r for r in samples if starts[str(r["batch_id"])] > after_epoch]


def track(rule, rows, base: float = BASE_RATE):
    """Precision of the rule's GO calls on rows, with the chance and always-bet baselines."""
    vote = 1 if rule["bet"] == "no 0" else -1
    calls = [call(vote, int(r["y"]), base) for r in rows if fires(rule, r)]
    s = score_calls(calls)
    always = [call(vote, int(r["y"]), base)[0] for r in rows]
    s["always_rate"] = sum(always) / len(always) if always else float("nan")
    s["always_calls"] = len(always)
    # the rule against always making the same bet on the same new batches
    p = s["always_rate"]
    n = s["calls"]
    s["z_vs_always"] = ((s["hits"] - n * p) / math.sqrt(n * p * (1 - p))
                        if n and 0 < p < 1 else 0.0)
    return s


def batch_starts(path: Path = BATCHES_CSV):
    with open(path, newline="") as f:
        return {r["batch_id"]: int(r["start_epoch"]) for r in csv.DictReader(f)}


def pick(samples, seeds=range(1, 11), must=(), size: int = WATCH_SIZE):
    """The genomes to freeze: those named in `must` (by description), then the rules furthest
    from chance (either way) on all batches after the library period, up to `size`.

    A rule reliably below chance is frozen reversed (its bet flipped), as Sunday counts being
    reliably wrong as a signal.
    """
    from .config import LIBRARY_BATCHES
    from .regime import build_library, watch
    found = {}
    for seed in seeds:
        library = build_library(samples, seed)
        events = watch(library, samples, LIBRARY_BATCHES)
        for i, (space, genome, text) in enumerate(library):
            s = score_calls([(e["right"], e["chance"]) for e in events if e["rule"] == i])
            if text not in found:
                found[text] = (space, genome, s, seed, i)
    chosen = [t for t in must if t in found]
    ranked = sorted(found, key=lambda t: -abs(found[t][2]["z"]))
    chosen += [t for t in ranked if t not in chosen][:max(size - len(chosen), 0)]
    first = samples[LIBRARY_BATCHES]["batch_id"]
    last = samples[-1]["batch_id"]
    out = []
    for k, text in enumerate(chosen, 1):
        space, genome, s, seed, i = found[text]
        rule = concrete(space, genome, reverse=s["z"] < 0)
        rule.update({"name": f"W{k}", "source": f"experiment E, seed {seed}, library rule {i}",
                     "found_on": (f"batches {first}-{last}: {s['calls']} calls, right "
                                  f"{s['hit_rate']:.1%} vs {s['expected_rate']:.1%} chance, "
                                  f"z {s['z']:+.2f} (before any reversal)")})
        out.append(rule)
    return out


def freeze(rules, after_epoch: int, path: Path = WATCHLIST_JSON):
    """Write the watchlist once. Refuses to overwrite: a frozen list is never changed."""
    doc = {"frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "track_batches_starting_after_epoch": after_epoch,
           "note": "Frozen genomes. Scored only on batches that start after the epoch above. "
                   "Never edit; freeze a new file to watch other rules.",
           "rules": rules}
    with open(path, "x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def report(samples, starts, doc):
    after = doc["track_batches_starting_after_epoch"]
    rows = new_rows(samples, starts, after)
    since = datetime.fromtimestamp(after, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"Watchlist frozen {doc['frozen_utc']}: scoring only batches that started after {since}.")
    print(f"New batches so far: {len(rows)}\n")
    if not rows:
        print("No new batches yet: fetch, run filter and samples, then run this again.")
        return []
    results = []
    for rule in doc["rules"]:
        s = track(rule, rows)
        results.append((rule, s))
        if s["calls"]:
            line = (f"{s['hits']}/{s['calls']} right = precision {s['hit_rate']:.0%} | chance "
                    f"{s['expected_rate']:.0%} | always-{rule['bet']} {s['always_rate']:.0%} | "
                    f"z vs chance {s['z']:+.2f}, vs always {s['z_vs_always']:+.2f}")
        else:
            line = "no GO calls yet"
        print(f"{rule['name']:>3}: {line}\n     {describe(rule)}")
    print("\nA genome earns trust only if its precision stays above both baselines as calls pile "
          "up\n(z of 2 or more against both, on at least about 50 calls).")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", action="store_true", help="one time only: pick and freeze")
    parser.add_argument("--must", action="append", default=[], help="description of a rule to include")
    parser.add_argument("--watchlist", type=Path, default=WATCHLIST_JSON)
    parser.add_argument("--samples", type=Path, default=SAMPLES_CSV)
    args = parser.parse_args()
    from .ga import read_samples
    samples = read_samples(args.samples)
    starts = batch_starts()
    if args.freeze:
        if args.watchlist.exists():
            raise SystemExit(f"{args.watchlist} already exists; a frozen watchlist is never replaced.")
        newest = max(starts.values())
        with open(BATCHES_CSV, newline="") as f:
            after = max(int(r["end_epoch"]) for r in csv.DictReader(f))
        rules = pick(samples, must=args.must)
        freeze(rules, after, args.watchlist)
        print(f"Froze {len(rules)} genomes to {args.watchlist}; tracking batches that start after "
              f"epoch {after} (newest batch so far started at {newest}).")
        for r in rules:
            print(f"  {r['name']}: {describe(r)}\n      found on {r['found_on']}")
        return
    with open(args.watchlist, encoding="utf-8") as f:
        doc = json.load(f)
    report(samples, starts, doc)


if __name__ == "__main__":
    main()
