"""Frozen even/odd genomes with a pause, judged only on digits after they were bred.

    python -m ga_digits.pause          # after python -m ga_digits.fetch

The genomes in data/pause_genomes.json were bred (on paper, overfitting allowed) to avoid 7 right
or 7 wrong predictions in a row. At each 4 a genome looks at the last collected digit, the parity
of the two before it and its own current run, and says even, odd or pause; the digit after the 4
decides right or wrong. A pause does not break a run: the runs are those of the predictions made,
because the losing trades either side of a pause still come one after another in an account.

With random digits a run of 7 right or 7 wrong starts about once in 128 predictions. The genomes
are judged on that, and next to the same genomes on random digits of the same length.
"""
import argparse
import json
import random
from pathlib import Path

from .config import BARRIER_DIGIT, DATA_DIR, RAW_DIR

PAUSE_JSON = DATA_DIR / "pause_genomes.json"
STREAK = 7
CHANCE = 1 / 2 ** STREAK      # a new run of 7 (right or wrong) per prediction: 1/2 that it starts, 1/64 that it lasts


def run_state(run: int) -> int:
    """0 = none yet, 1..6 = right run (6 means 6 or more), 7..12 = wrong run."""
    return 0 if run == 0 else min(run, 6) if run > 0 else 6 + min(-run, 6)


def situation(d1: int, d2: int, d3: int, run: int) -> int:
    """d1 is the last collected digit, d2 and d3 the two before it."""
    return (d1 * 4 + (d2 % 2) * 2 + d3 % 2) * 13 + run_state(run)


def play(genes: str, stretches) -> dict:
    """Score one genome on lists of collected digits (one list per unbroken stretch)."""
    out = {"chances": 0, "predictions": 0, "right": 0, "runs7": 0, "longest": 0}
    for digits in stretches:
        run = 0
        for i in range(3, len(digits)):
            out["chances"] += 1
            action = genes[situation(digits[i - 1], digits[i - 2], digits[i - 3], run)]
            if action == "2":
                continue
            out["predictions"] += 1
            right = digits[i] % 2 == int(action)
            out["right"] += right
            run = (run + 1 if run > 0 else 1) if right else (run - 1 if run < 0 else -1)
            out["runs7"] += abs(run) == STREAK
            out["longest"] = max(out["longest"], abs(run))
    return out


def collected_after(rows, after_epoch: int):
    """Collected digits (the tick after each 4) newer than after_epoch, one list per stretch."""
    from .raw import split_stretches
    out = []
    for stretch in split_stretches(rows):
        digits = [b[2] for a, b in zip(stretch, stretch[1:]) if a[2] == BARRIER_DIGIT and b[0] > after_epoch]
        if len(digits) > 3:
            out.append(digits)
    return out


def text(r: dict) -> str:
    n = r["predictions"]
    rate = f"1 in {n / r['runs7']:.0f}" if r["runs7"] else "none"
    return (f"{n:6d} predictions ({n / max(r['chances'], 1):.0%} of chances), right {r['right'] / max(n, 1):.1%}, "
            f"7-runs {r['runs7']} ({rate}), longest run {r['longest']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--genomes", type=Path, default=PAUSE_JSON)
    args = parser.parse_args()
    from .raw import load_ticks
    doc = json.loads(args.genomes.read_text(encoding="utf-8"))
    rows, _ = load_ticks(RAW_DIR)
    new = collected_after(rows, doc["trained_up_to_epoch"])
    n = sum(map(len, new))
    print(f"Collected digits after the genomes were bred: {n}")
    if n < 100:
        print("Too few to judge yet; fetch again later.")
        return
    rng = random.Random(1)
    noise = [[rng.randrange(10) for _ in s] for s in new]
    total = {"predictions": 0, "runs7": 0}
    for g in doc["genomes"]:
        r = play(g["genes"], new)
        total["predictions"] += r["predictions"]
        total["runs7"] += r["runs7"]
        print(f"seed {g['seed']}: new    {text(r)}\n        random {text(play(g['genes'], noise))}")
    p, k = total["predictions"], total["runs7"]
    print(f"\nAll seeds on new digits: {k} runs of 7 in {p} predictions"
          + (f" (1 in {p / k:.0f})" if k else "") + f"; chance gives about {p * CHANCE:.0f} (1 in 128). "
          f"The goal was 1 in 500 or rarer.")


if __name__ == "__main__":
    main()
