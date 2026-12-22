"""The locked lead "0s follow 0s", judged once, on new batches only.

    python -m ga_digits.lead        # after fetch, filter and samples

The rule: a batch has a 0 more often when 0s were common in the 4 batches before it. "Common" is
zero_rate_k4 >= 0.105, which means 7 or more 0s among the last 60 stored digits.

The rule, the start time, the number of batches and the pass mark are in data/lead_zeros.json,
written before any of the new batches was scored and never edited. The verdict uses the first
`batches_needed` new batches and nothing else. Until then the report shows progress only: stopping
early because the numbers happen to look good would make luck look like an edge.
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

from .config import BATCH_SIZE, BATCHES_CSV, DATA_DIR, SAMPLES_CSV

LEAD_JSON = DATA_DIR / "lead_zeros.json"


def chance_of_gap(common_hits: int, common: int, scarce_hits: int, scarce: int) -> float:
    """Chance of at least this many hits landing in the common group by luck (Fisher, one-sided)."""
    n, hits = common + scarce, common_hits + scarce_hits
    ways = sum(comb(hits, k) * comb(n - hits, common - k)
               for k in range(common_hits, min(hits, common) + 1))
    return ways / comb(n, common)


def new_batches(samples, batches, after_epoch: int):
    """[(feature row, zero count)] for batches that start after the lock, oldest first."""
    info = {b["batch_id"]: b for b in batches}
    rows = [(r, info[r["batch_id"]]) for r in samples]
    rows = [(int(b["start_epoch"]), r, int(b["zero_count"])) for r, b in rows
            if int(b["start_epoch"]) > after_epoch]
    return [(r, zeros) for _, r, zeros in sorted(rows, key=lambda x: x[0])]


def judge(doc, rows):
    """Counts for the first batches_needed rows, and the verdict (None until there are enough)."""
    used = rows[:doc["batches_needed"]]
    groups = {"common": [], "scarce": []}
    for row, zeros in used:
        groups["common" if float(row[doc["feature"]]) >= doc["threshold"] else "scarce"].append(zeros)
    out = {"batches": len(used), "verdict": None}
    for name, zeros in groups.items():
        out[name] = {"batches": len(zeros), "with_zero": sum(z > 0 for z in zeros),
                     "zero_share": sum(zeros) / (len(zeros) * BATCH_SIZE) if zeros else float("nan")}
    c, s = out["common"], out["scarce"]
    if len(used) >= doc["batches_needed"] and c["batches"] and s["batches"]:
        out["p"] = chance_of_gap(c["with_zero"], c["batches"], s["with_zero"], s["batches"])
        out["verdict"] = "passed" if out["p"] < doc["pass_if_p_below"] else "failed"
    return out


def report(doc, rows):
    r = judge(doc, rows)
    print(f"Locked lead: {doc['claim']}\nLocked {doc['locked_utc']}. New batches: {r['batches']} of "
          f"{doc['batches_needed']}\n")
    for name in ("common", "scarce"):
        g = r[name]
        if g["batches"]:
            print(f"  0s {name}: {g['with_zero']}/{g['batches']} batches had a 0 "
                  f"({g['with_zero'] / g['batches']:.1%}) | 0s are {g['zero_share']:.1%} of digits")
    if r["verdict"] is None:
        print("\nNo verdict yet. These are progress counts; they do not mean anything until the target is reached.")
        return r
    print(f"\nVerdict: {r['verdict'].upper()} (chance of a gap this big by luck: {r['p']:.1%}; "
          f"pass mark below {doc['pass_if_p_below']:.0%})")
    print(f"DIGITMATCH 0 breaks even at {doc['break_even_zero_share']:.1%} 0s; the common group had "
          f"{r['common']['zero_share']:.1%}.")
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lead", type=Path, default=LEAD_JSON)
    parser.add_argument("--samples", type=Path, default=SAMPLES_CSV)
    parser.add_argument("--batches", type=Path, default=BATCHES_CSV)
    args = parser.parse_args()
    doc = json.loads(args.lead.read_text(encoding="utf-8"))
    with args.samples.open(newline="") as f, args.batches.open(newline="") as g:
        rows = new_batches(list(csv.DictReader(f)), list(csv.DictReader(g)), doc["count_batches_starting_after_epoch"])
    report(doc, rows)


if __name__ == "__main__":
    main()
