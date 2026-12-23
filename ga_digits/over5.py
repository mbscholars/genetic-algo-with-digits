"""The locked Over 5 lead: after 3 losses in a row, the next Over 5 trade wins more than 40%.

    python -m ga_digits.over5       # after python -m ga_digits.fetch
    python -m ga_digits.over5 --lead data/lead_over5_run5.json   # the second lock: after 5 losses

Collected digit = the digit after each 4. When the last 3 collected digits are all 0-5 (three
Over 5 losses), one DIGITOVER 5 trade is taken on the next collected digit; it wins on 6-9.

The rule, the start time, the trade counts and the pass marks are in data/lead_over5.json,
written before any of the new trades was scored and never edited. Two verdicts, each given once:
"real" (more wins than the 40% random digits give) on the first 3,100 new trades, and
"profitable" (more wins than the 40.82% break-even at 2.45x) on the first 7,700. Before each
target the report shows progress only.

data/lead_over5_run5.json (locked 23 December 09:00 UTC) is the same trade after 5 losses in a
row instead of 3 ("run": 5), judged against 40% on 800 trades and against the 42.02% break-even
of the confirmed 2.38x payout on 2,500. Each file sets its own run length (3 if it does not say).
"""
import argparse
import json
from math import exp, lgamma, log
from pathlib import Path

from .config import BARRIER_DIGIT, DATA_DIR, RAW_DIR

OVER5_JSON = DATA_DIR / "lead_over5.json"
RUN = 3
REAL_PAYOUT = 2.38   # confirmed on Sunday's demo account, 23 Dec 2026 ($1 pays $2.38)


def chance_of_at_least(wins: int, trades: int, p: float) -> float:
    """Chance of this many wins or more if each trade wins with probability p (exact binomial)."""
    total = 0.0
    for k in range(wins, trades + 1):
        total += exp(lgamma(trades + 1) - lgamma(k + 1) - lgamma(trades - k + 1) + k * log(p)
                     + (trades - k) * log(1 - p))
    return min(total, 1.0)


def new_trades(rows, after_epoch: int, run: int = RUN):
    """[won?] for each trade settled after after_epoch, oldest first."""
    from .raw import split_stretches
    out = []
    for stretch in split_stretches(rows):
        collected = [(b[0], b[2]) for a, b in zip(stretch, stretch[1:]) if a[2] == BARRIER_DIGIT]
        for i in range(run, len(collected)):
            epoch, digit = collected[i]
            if epoch > after_epoch and all(d <= 5 for _, d in collected[i - run:i]):
                out.append(digit > 5)
    return out


def judge(doc, trades):
    out = []
    for v in doc["verdicts"]:
        used = trades[:v["trades_needed"]]
        wins = sum(used)
        r = {"name": v["name"], "trades": len(used), "needed": v["trades_needed"], "wins": wins,
             "rate": wins / len(used) if used else float("nan"), "against": v["against"], "verdict": None}
        if len(used) >= v["trades_needed"]:
            r["p"] = chance_of_at_least(wins, len(used), v["against"])
            r["verdict"] = "passed" if r["p"] < v["pass_if_p_below"] else "failed"
        out.append(r)
    return out


def report(doc, trades):
    print(f"Locked lead: {doc['claim']}\nLocked {doc['locked_utc']}. New trades so far: {len(trades)}")
    if trades:
        wins = sum(trades)
        print(f"  won {wins} of {len(trades)} ({wins / len(trades):.2%}); random 40%, break-even "
              f"{doc['break_even_win_rate']:.2%}; flat $1 trades so far {wins * (doc['payout'] - 1) - (len(trades) - wins):+,.2f}")
        print(f"  at the real payout {REAL_PAYOUT}x (break-even {1 / REAL_PAYOUT:.2%}): flat $1 trades so far "
              f"{wins * (REAL_PAYOUT - 1) - (len(trades) - wins):+,.2f}")
    results = judge(doc, trades)
    for r in results:
        if r["verdict"] is None:
            print(f"  '{r['name']}' verdict: not yet ({r['trades']} of {r['needed']} trades)")
        else:
            print(f"  '{r['name']}' verdict on the first {r['needed']}: {r['verdict'].upper()} "
                  f"({r['wins']} wins, {r['rate']:.2%}; chance of this many by luck at {r['against']:.2%}: {r['p']:.1%})")
    if any(r["verdict"] is None for r in results):
        print("Progress counts mean nothing until each target is reached.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lead", type=Path, default=OVER5_JSON)
    args = parser.parse_args()
    from .raw import load_ticks
    doc = json.loads(args.lead.read_text(encoding="utf-8"))
    rows, _ = load_ticks(RAW_DIR)
    report(doc, new_trades(rows, doc["count_trades_after_epoch"], doc.get("run", RUN)))


if __name__ == "__main__":
    main()
