"""Build Dataset 1 from the raw ticks: keep only the digit after each 4, then cut 15-digit batches.

Reads every raw snapshot in data/raw, joins them by epoch into one stream (see raw.py) and
saves that stream to data/processed/r100_ticks_merged.csv for the later stages. Run after fetching:

    python -m ga_digits.filter

Rules (from the experiment design):
- A 4 is a barrier: the very next digit is stored, whatever it is, including another 4.
- A stored 4 is also a barrier, so the digit after it is stored too.
- Stored digits are cut into 15-digit batches in arrival order. Leftover digits that do
  not fill a batch are dropped.
- Where ticks are missing the stream is cut, and storing and batching start fresh after the hole.
- Label of a batch, used when it is the batch being predicted: y = 0 if it contains a 0,
  y = 1 if it does not.

Files keep arrival order (oldest first). The FILO stack view is simply the file read from
the bottom up: the last row is the top of the stack.
"""
import argparse
import csv
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .config import (BARRIER_DIGIT, BATCH_SIZE, BATCHES_CSV, MERGED_TICKS_CSV, RAW_DIR,
                     STORED_DIGITS_CSV)
from .raw import load_ticks, split_stretches, write_stream


def barrier_filter(digits, barrier: int = BARRIER_DIGIT):
    """Return the positions of digits that come straight after a barrier digit."""
    return [i for i in range(1, len(digits)) if digits[i - 1] == barrier]


def make_batches(stored, size: int = BATCH_SIZE):
    """Split stored digits into full batches of `size`. Returns (batches, leftover_count)."""
    full = len(stored) // size
    batches = [stored[i * size:(i + 1) * size] for i in range(full)]
    return batches, len(stored) - full * size


def dataset1(stretches):
    """Filter and cut each unbroken stretch on its own, so nothing reaches across a hole.

    Returns (stored_rows, batches, spans, leftover). stored_rows are (stretch, stored_index,
    tick_index, epoch, digit), with tick_index counted over the whole stream; spans holds each
    batch's (start_epoch, end_epoch). Batch numbers run on from one stretch to the next.
    """
    stored_rows, batches, spans, leftover, offset = [], [], [], 0, 0
    for n, rows in enumerate(stretches):
        digits = [r[2] for r in rows]
        positions = barrier_filter(digits)
        stored_rows += [(n, s, offset + i, rows[i][0], digits[i]) for s, i in enumerate(positions)]
        cut, left = make_batches([digits[i] for i in positions])
        batches += cut
        spans += [(rows[positions[b * BATCH_SIZE]][0], rows[positions[(b + 1) * BATCH_SIZE - 1]][0])
                  for b in range(len(cut))]
        leftover += left
        offset += len(rows)
    return stored_rows, batches, spans, leftover


def clock(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M")


def batch_label(batch) -> int:
    """y = 0 if a 0 appears in the batch, y = 1 if it does not."""
    return 0 if 0 in batch else 1


def chi_square_uniform(digits) -> float:
    """Chi-square statistic against equal digit frequencies (9 degrees of freedom; 16.92 is the 5% cut-off)."""
    counts = Counter(digits)
    expected = len(digits) / 10
    return sum((counts.get(d, 0) - expected) ** 2 / expected for d in range(10))


def write_stored(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stretch", "stored_index", "tick_index", "epoch", "digit"])
        writer.writerows(rows)


def write_batches(batches, spans, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch_id", "start_epoch", "end_epoch", "digits", "zero_count", "y"])
        for b, (batch, (start, end)) in enumerate(zip(batches, spans)):
            writer.writerow([b, start, end, "".join(map(str, batch)), batch.count(0), batch_label(batch)])


def summarise(name: str, digits) -> None:
    counts = Counter(digits)
    total = len(digits)
    shares = "  ".join(f"{d}:{counts.get(d, 0) / total:.3f}" for d in range(10))
    print(f"{name}: {total:,} digits | share of 0 = {counts.get(0, 0) / total:.3%} | "
          f"chi-square = {chi_square_uniform(digits):.2f}")
    print(f"  {shares}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dataset 1 from raw R_100 ticks.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--merged-out", type=Path, default=MERGED_TICKS_CSV)
    parser.add_argument("--stored-out", type=Path, default=STORED_DIGITS_CSV)
    parser.add_argument("--batches-out", type=Path, default=BATCHES_CSV)
    args = parser.parse_args()

    try:
        rows, used = load_ticks(args.raw_dir)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Cannot build the tick stream: {err}")
    stretches = split_stretches(rows)
    print(f"Snapshots used: {len(used)} ({used[0]} to {used[-1]}) | {len(rows):,} ticks in "
          f"{len(stretches)} unbroken stretch(es)")
    for before, after in zip(stretches, stretches[1:]):
        print(f"  hole: {clock(before[-1][0])} to {clock(after[0][0])} UTC "
              f"({(after[0][0] - before[-1][0]) / 3600:.1f} hours); batches start fresh after it")
    write_stream(rows, args.merged_out)
    raw_digits = [r[2] for r in rows]
    stored_rows, batches, spans, leftover = dataset1(stretches)
    stored = [r[4] for r in stored_rows]

    write_stored(stored_rows, args.stored_out)
    write_batches(batches, spans, args.batches_out)

    summarise("Raw ticks", raw_digits)
    summarise("Stored digits", stored)
    no_zero = sum(batch_label(b) for b in batches)
    print(f"Batches: {len(batches):,} ({leftover} leftover digits dropped) | "
          f"y = 1 (no 0) in {no_zero / max(len(batches), 1):.1%}, expected about 20.6%")
    print(f"Saved {args.merged_out}, {args.stored_out} and {args.batches_out}")


if __name__ == "__main__":
    main()
