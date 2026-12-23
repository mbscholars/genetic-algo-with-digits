"""Stage 2: build one row of features per prediction from Dataset 1.

Run after Stage 1 (it reads the merged tick stream that filter writes):

    python -m ga_digits.samples

A sample predicts target batch t. Its features use only data from before the first stored
digit of batch t. Samples start once there are MAX_K earlier batches and RAW_WINDOW raw ticks
of history (the warm-up). Rows are split 60/20/20 into training, validation and test in time
order, never shuffled. A correlation report on the training rows flags look-alike features.
"""
import argparse
import csv
import math
import random
from bisect import bisect_left
from pathlib import Path

from .config import (
    BATCH_SIZE, EMA_ALPHAS, EMA_FAST, EMA_SLOW, MAX_K, NOISE_SEED, MERGED_TICKS_CSV, RAW_WINDOW, STREAK_BREAKS,
    SAMPLES_CSV, SPLIT, STORED_DIGITS_CSV,
)
from .features import (
    dry_streak, zero_streak, ema_before_each_batch, four_runs, gaps_since_last_zero, prefix_counts,
    window_share, z_score, zero_rate_last_k,
)
from .filter import batch_label, make_batches
from .raw import split_stretches


def alpha_name(alpha):
    return f"ema_zero_a{str(alpha).replace('0.', '')}"  # 0.05 -> ema_zero_a05


def build_samples(raw_digits, stored_ticks, stored, window=RAW_WINDOW, max_k=MAX_K,
                  batch_size=BATCH_SIZE, seed=NOISE_SEED):
    """Return a list of sample dicts, oldest first.

    raw_digits: last digit of every raw tick, oldest first.
    stored_ticks / stored: raw tick index and digit of each stored digit (digit after a 4).
    """
    batches, _ = make_batches(stored, batch_size)
    has_zero = [0 in b for b in batches]

    raw0, raw4 = prefix_counts(raw_digits, 0), prefix_counts(raw_digits, 4)
    stored0 = prefix_counts(stored, 0)
    gaps, runs = gaps_since_last_zero(stored), four_runs(stored)
    alphas = sorted(set(EMA_ALPHAS) | {EMA_FAST, EMA_SLOW})
    emas = {a: ema_before_each_batch(has_zero, a) for a in alphas}
    rng = random.Random(seed)

    samples = []
    for t in range(max_k, len(batches)):
        first = t * batch_size          # stored index of the target batch's first digit
        boundary = stored_ticks[first]  # raw ticks before this index are the past
        if boundary < window:
            continue                    # warm-up: not enough raw history yet
        lo = bisect_left(stored_ticks, boundary - window)
        raw_zero_share = window_share(raw0, boundary - window, boundary)
        stored_zero_share = window_share(stored0, lo, first)

        row = {"batch_id": t, "y": batch_label(batches[t])}
        for k in range(1, max_k + 1):
            row[f"zero_rate_k{k}"] = zero_rate_last_k(batches, t, k)
        row["zero_z_raw_W"] = z_score(raw_zero_share, 0.1, window)
        row["gap_last0"] = gaps[first]
        row["dry_streak"] = dry_streak(has_zero, t)
        for b in STREAK_BREAKS:
            row[f"zero_streak_b{b}"] = zero_streak(has_zero, t, b)
        for a in EMA_ALPHAS:
            row[alpha_name(a)] = emas[a][t]
        row["ema_spread"] = emas[EMA_FAST][t] - emas[EMA_SLOW][t]
        row["four_rate_raw_W"] = window_share(raw4, boundary - window, boundary)
        row["four_chain"] = runs[first]
        row["after4_vs_raw"] = stored_zero_share - raw_zero_share
        row["noise"] = rng.random()
        samples.append(row)

    assign_splits(samples)
    return samples


def build_all_samples(stretches):
    """Samples of every unbroken stretch, in time order, numbered like the batches file.

    Each stretch has its own warm-up, so no feature looks back across a hole.
    """
    samples, first_batch = [], 0
    for n, (raw_digits, stored_ticks, stored) in enumerate(stretches):
        rows = build_samples(raw_digits, stored_ticks, stored, seed=NOISE_SEED + n)
        for row in rows:
            row["batch_id"] += first_batch
        samples += rows
        first_batch += len(stored) // BATCH_SIZE
    assign_splits(samples)
    return samples


def assign_splits(samples, shares=SPLIT):
    """Label rows train / validation / test in time order."""
    n = len(samples)
    train_end = int(n * shares[0])
    val_end = int(n * (shares[0] + shares[1]))
    for i, row in enumerate(samples):
        row["split"] = "train" if i < train_end else "validation" if i < val_end else "test"


def feature_names(samples):
    return [c for c in samples[0] if c not in ("batch_id", "y", "split")]


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / (sx * sy) if sx and sy else 0.0


def look_alikes(samples, threshold=0.9):
    """Pairs of features whose training-row correlation is above the threshold.

    The ema_zero_a* columns are one feature at different speeds, so pairs among them are skipped.
    """
    train = [r for r in samples if r["split"] == "train"]
    names = feature_names(samples)
    cols = {n: [r[n] for r in train] for n in names}
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.startswith("ema_zero_a") and b.startswith("ema_zero_a"):
                continue
            r = pearson(cols[a], cols[b])
            if abs(r) > threshold:
                pairs.append((a, b, r))
    return pairs


def read_inputs(ticks_path: Path, stored_path: Path):
    """[(raw_digits, stored_ticks, stored)] for each unbroken stretch, tick positions within it."""
    with ticks_path.open(newline="") as f:
        stretches = split_stretches([(int(r["epoch"]), int(r["last_digit"])) for r in csv.DictReader(f)])
    inputs, offsets, offset = [], [], 0
    for rows in stretches:
        inputs.append(([digit for _, digit in rows], [], []))
        offsets.append(offset)
        offset += len(rows)
    with stored_path.open(newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["stretch"])
            inputs[n][1].append(int(r["tick_index"]) - offsets[n])
            inputs[n][2].append(int(r["digit"]))
    return inputs


def write_samples(samples, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader()
        for row in samples:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description="Build Dataset 1 feature samples.")
    parser.add_argument("--ticks", type=Path, default=MERGED_TICKS_CSV)
    parser.add_argument("--stored", type=Path, default=STORED_DIGITS_CSV)
    parser.add_argument("--out", type=Path, default=SAMPLES_CSV)
    args = parser.parse_args()

    samples = build_all_samples(read_inputs(args.ticks, args.stored))
    if not samples:
        raise SystemExit("No samples: not enough data after the warm-up.")
    write_samples(samples, args.out)

    counts = {s: sum(r["split"] == s for r in samples) for s in ("train", "validation", "test")}
    y1 = sum(r["y"] for r in samples) / len(samples)
    print(f"Samples: {len(samples):,} | train {counts['train']:,}, validation {counts['validation']:,}, "
          f"test {counts['test']:,} | y = 1 (no 0) in {y1:.1%}, expected about 20.6%")
    print(f"Features ({len(feature_names(samples))}): {', '.join(feature_names(samples))}")
    pairs = look_alikes(samples)
    if pairs:
        print("Look-alike features (|correlation| > 0.9 on training rows), keep one of each pair:")
        for a, b, r in pairs:
            print(f"  {a} ~ {b}: {r:+.2f}")
    else:
        print("No look-alike feature pairs above 0.9.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
