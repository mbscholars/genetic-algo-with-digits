"""The locked Differs lead: the digit after a 4 repeats the previous one less often than 1 in 10.

    python -m ga_digits.differs      # after python -m ga_digits.fetch

The rule, the start time, the number of bets and the pass mark are in data/lead_differs.json,
written before any of the new bets was scored and never edited. The verdict uses the first
`bets_needed` new bets and nothing else. Until then the report shows progress only: stopping
early because the numbers happen to look good would make luck look like an edge.

A bet: at each 4, DIGITDIFF against the previous collected digit; it loses on a repeat.
"""
import argparse
import json
from math import exp, lgamma, log
from pathlib import Path

from .config import BARRIER_DIGIT, DATA_DIR, RAW_DIR

DIFFERS_JSON = DATA_DIR / "lead_differs.json"


def chance_of_at_most(repeats: int, bets: int, p: float = 0.10) -> float:
    """Chance of this few repeats or fewer if each bet repeats with probability p (exact binomial)."""
    total = 0.0
    for k in range(repeats + 1):
        total += exp(lgamma(bets + 1) - lgamma(k + 1) - lgamma(bets - k + 1) + k * log(p) + (bets - k) * log(1 - p))
    return min(total, 1.0)


def new_bets(rows, after_epoch: int):
    """[(previous collected digit, collected digit)] for bets settled after after_epoch, oldest first."""
    from .raw import split_stretches
    out = []
    for stretch in split_stretches(rows):
        collected = [(b[0], b[2]) for a, b in zip(stretch, stretch[1:]) if a[2] == BARRIER_DIGIT]
        out += [(p, d) for (_, p), (e, d) in zip(collected, collected[1:]) if e > after_epoch]
    return out


def judge(doc, bets):
    used = bets[:doc["bets_needed"]]
    repeats = sum(p == d for p, d in used)
    out = {"bets": len(used), "repeats": repeats, "verdict": None,
           "rate": repeats / len(used) if used else float("nan")}
    if len(used) >= doc["bets_needed"]:
        out["p"] = chance_of_at_most(repeats, len(used), doc["repeat_rate_if_random"])
        out["verdict"] = "passed" if out["p"] < doc["pass_if_p_below"] else "failed"
    return out


def report(doc, bets):
    r = judge(doc, bets)
    print(f"Locked lead: {doc['claim']}\nLocked {doc['locked_utc']}. New bets: {r['bets']} of {doc['bets_needed']}")
    if r["bets"]:
        print(f"  repeats: {r['repeats']} ({r['rate']:.2%}); random gives 10%")
        for name, even in doc["break_even_repeat_rate"].items():
            won = r["bets"] - r["repeats"]
            pay = float(name.split()[1])
            print(f"  {name}: break-even {even:.2%}; flat $10 bets so far {won * (pay - 10) - r['repeats'] * 10:+,.2f}")
    if r["verdict"] is None:
        print("\nNo verdict yet. These are progress counts; they do not mean anything until the target is reached.")
        return r
    print(f"\nVerdict: {r['verdict'].upper()} (chance of this few repeats by luck: {r['p']:.1%}; "
          f"pass mark below {doc['pass_if_p_below']:.0%})")
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lead", type=Path, default=DIFFERS_JSON)
    args = parser.parse_args()
    from .raw import load_ticks
    doc = json.loads(args.lead.read_text(encoding="utf-8"))
    rows, _ = load_ticks(RAW_DIR)
    report(doc, new_bets(rows, doc["count_bets_after_epoch"]))


if __name__ == "__main__":
    main()
