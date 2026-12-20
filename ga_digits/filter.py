"""Build Dataset 1 from the raw ticks: keep only the digit after each 4, then cut 15-digit batches.

Run after fetching:

    python -m ga_digits.filter

Rules (from the experiment design):
- A 4 is a barrier: the very next digit is stored, whatever it is, including another 4.
- A stored 4 is also a barrier, so the digit after it is stored too.
- Stored digits are cut into 15-digit batches in arrival order. Leftover digits that do
  not fill a batch are dropped.
- Label of a batch, used when it is the batch being predicted: y = 0 if it contains a 0,
  y = 1 if it does not.

Files keep arrival order (oldest first). The FILO stack view is simply the file read from
the bottom up: the last row is the top of the stack.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from .config import BARRIER_DIGIT, BATCH_SIZE, BATCHES_CSV, RAW_TICKS_CSV, STORED_DIGITS_CSV


def barrier_filter(digits, barrier: int = BARRIER_DIGIT):
    """Return the positions of digits that come straight after a barrier digit."""
    return [i for i in range(1, len(digits)) if digits[i - 1] == barrier]


def make_batches(stored, size: int = BATCH_SIZE):
    """Split stored digits into full batches of `size`. Returns (batches, leftover_count)."""
    full = len(stored) // size
    batches = [stored[i * size:(i + 1) * size] for i in range(full)]
    return batches, len(stored) - full * size


def batch_label(batch) -> int:
    """y = 0 if a 0 appears in the batch, y = 1 if it does not."""
    return 0 if 0 in batch else 1


def chi_square_uniform(digits) -> float:
    """Chi-square statistic against equal digit frequencies (9 degrees of freedom; 16.92 is the 5% cut-off)."""
    counts = Counter(digits)
    expected = len(digits) / 10
    return sum((counts.get(d, 0) - expected) ** 2 / expected for d in range(10))


def read_ticks(path: Path):
    with path.open(newline="") as f:
        return [(int(r["epoch"]), int(r["last_digit"])) for r in csv.DictReader(f)]


def write_stored(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stored_index", "tick_index", "epoch", "digit"])
        writer.writerows(rows)


def write_batches(batches, epochs, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch_id", "start_epoch", "end_epoch", "digits", "zero_count", "y"])
        for b, batch in enumerate(batches):
            start, end = epochs[b * BATCH_SIZE], epochs[(b + 1) * BATCH_SIZE - 1]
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
    parser.add_argument("--ticks", type=Path, default=RAW_TICKS_CSV)
    parser.add_argument("--stored-out", type=Path, default=STORED_DIGITS_CSV)
    parser.add_argument("--batches-out", type=Path, default=BATCHES_CSV)
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    raw_digits = [d for _, d in ticks]
    positions = barrier_filter(raw_digits)
    stored = [raw_digits[i] for i in positions]
    stored_rows = [(s, i, ticks[i][0], raw_digits[i]) for s, i in enumerate(positions)]
    batches, leftover = make_batches(stored)
    epochs = [ticks[i][0] for i in positions]

    write_stored(stored_rows, args.stored_out)
    write_batches(batches, epochs, args.batches_out)

    summarise("Raw ticks", raw_digits)
    summarise("Stored digits", stored)
    no_zero = sum(batch_label(b) for b in batches)
    print(f"Batches: {len(batches):,} ({leftover} leftover digits dropped) | "
          f"y = 1 (no 0) in {no_zero / max(len(batches), 1):.1%}, expected about 20.6%")
    print(f"Saved {args.stored_out} and {args.batches_out}")


if __name__ == "__main__":
    main()
