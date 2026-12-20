"""Stage 3: run the experiments on the real samples and on known-random ticks.

Run after filter and samples:

    python -m ga_digits.ga                  # experiments A, B and C, one fixed split
    python -m ga_digits.ga --walk-forward   # experiment C in sliding time windows

Fixed split: for each experiment it runs RUNS genetic algorithms with different seeds on the
real samples (60/20/20 train / validation / test in time order), then the same runs on fresh
known-random digit streams (Python's secrets module) of the same length, built through the same
filter and features. The random runs give the noise floor: what luck alone produces. A real run
counts only if its test score beats the 95th percentile of the random runs' test scores. The
score is log-loss skill for A and B, and the z-score of the GO calls for C.

Walk-forward (for short-lived edges): a GO rule is bred on WALK_TRAIN samples, picked on the
next WALK_VALIDATION and judged on the WALK_TEST right after; then every window slides forward
by WALK_TEST and a fresh rule is bred. Following each window's GO signal in turn gives pooled
GO calls over all test windows, scored against chance and against the same walk-forward on
known-random digits. If an edge comes and goes, some windows should beat chance more often than
random digits allow.

Results are saved to data/processed/ga_runs.csv or ga_walk_forward.csv. Test rows are scored
once, after a run has picked its winner.
"""
import argparse
import csv
import math
import secrets
from collections import Counter
from pathlib import Path

from .config import (DATA_DIR, GA_RUNS_CSV, MERGED_TICKS_CSV, RUNS, SAMPLES_CSV, WALK_TEST,
                     WALK_TRAIN, WALK_VALIDATION)
from .evolve import SPLITS, evolve, scores, split_columns
from .filter import barrier_filter
from .genome import Space, feature_menu, threshold_ranges
from .samples import build_samples, feature_names

WALK_CSV = DATA_DIR / "processed" / "ga_walk_forward.csv"


def read_samples(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def random_samples(n_ticks: int):
    """Samples built from n_ticks known-random last digits, through the same filter and features."""
    raw = [secrets.randbelow(10) for _ in range(n_ticks)]
    positions = barrier_filter(raw)
    return build_samples(raw, positions, [raw[i] for i in positions])


def count_ticks(path: Path) -> int:
    with path.open() as f:
        return sum(1 for _ in f) - 1


def percentile(values, q: float) -> float:
    """Linear-interpolation percentile (q in [0, 1])."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def run_once(samples, experiment: str, seed: int):
    """One GA run on samples labelled with a split. Returns the winner and its scores per split."""
    columns = feature_names(samples)
    data = split_columns(samples, columns)
    space = Space(feature_menu(columns), threshold_ranges({c: data["train"][c] for c in columns}),
                  experiment)
    winner, generations, _ = evolve(space, data, seed)
    result = {"experiment": experiment, "seed": seed, "generations": generations,
              "conditions": len(space.active(winner)), "features": " ".join(space.features(winner)),
              "rule": space.describe(winner)}
    for split in SPLITS:
        for name, value in scores(space, winner, data[split]).items():
            result[f"{split}_{name}"] = value
    return result


def floor_score(result) -> float:
    """The number compared with the noise floor: log-loss skill (A, B) or GO z-score (C)."""
    return result["test_z"] if result["experiment"] == "C" else result["test_skill"]


def walk_forward_windows(n: int, train: int = WALK_TRAIN, validation: int = WALK_VALIDATION,
                         test: int = WALK_TEST):
    """Start index of every window that fits in n samples, sliding by the test size."""
    return list(range(0, n - (train + validation + test) + 1, test))


def label_window(samples, start: int, train: int = WALK_TRAIN, validation: int = WALK_VALIDATION,
                 test: int = WALK_TEST):
    """Copies of the window's samples, labelled train / validation / test in time order."""
    rows = []
    for i, row in enumerate(samples[start:start + train + validation + test]):
        split = "train" if i < train else "validation" if i < train + validation else "test"
        rows.append(dict(row, split=split))
    return rows


def pooled(results):
    """GO calls pooled over test windows: calls, hits, hit rate, expected hit rate and z-score."""
    calls = sum(r["test_calls"] for r in results)
    hits = sum(r["test_hits"] for r in results)
    expected = sum(r["test_calls"] * r["test_chance"] for r in results)
    variance = sum(r["test_calls"] * r["test_chance"] * (1 - r["test_chance"]) for r in results)
    z = (hits - expected) / math.sqrt(variance) if variance else 0.0
    return {"calls": calls, "hits": hits, "hit_rate": hits / calls if calls else float("nan"),
            "expected_rate": expected / calls if calls else float("nan"), "z": z}


def walk_forward(samples, seed: int):
    """Experiment C in every window of samples; returns one result per window."""
    results = []
    for w, start in enumerate(walk_forward_windows(len(samples))):
        result = {"window": w, "start": start} | run_once(label_window(samples, start), "C", seed)
        results.append(result)
    return results


def write_results(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def describe_run(r) -> str:
    if r["experiment"] == "C":
        return (f"test GO {r['test_calls']:2d}x, right {r['test_hits']:2d} "
                f"({r['test_hit_rate']:.0%} vs chance {r['test_chance']:.0%}), z {r['test_z']:+.2f}")
    return (f"skill train {r['train_skill']:+.3f}  validation {r['validation_skill']:+.3f}  "
            f"test {r['test_skill']:+.3f}")


def fixed_split(args, real, n_ticks):
    rows = []
    for experiment in args.experiments:
        for data_name in ("real", "random"):
            for seed in range(1, args.runs + 1):
                samples = real if data_name == "real" else random_samples(n_ticks)
                result = {"data": data_name} | run_once(samples, experiment, seed)
                rows.append(result)
                print(f"{experiment} {data_name:<6} seed {seed:2d}: {result['generations']:3d} gens | "
                      f"{describe_run(result)} | {result['rule']}", flush=True)
    write_results(rows, args.out)

    print("\nSummary: a real run counts only if its test score beats the noise floor "
          "(95th percentile of the random runs)")
    for experiment in args.experiments:
        real_runs = [r for r in rows if r["experiment"] == experiment and r["data"] == "real"]
        null_runs = [r for r in rows if r["experiment"] == experiment and r["data"] == "random"]
        floor = percentile([floor_score(r) for r in null_runs], 0.95)
        beat = sum(floor_score(r) > floor for r in real_runs)
        unit = "GO z-score" if experiment == "C" else "log-loss skill"
        mean = lambda runs: sum(floor_score(r) for r in runs) / len(runs)
        top = Counter(f for r in real_runs for f in r["features"].split()).most_common(3)
        print(f"Experiment {experiment} ({unit}): mean test real {mean(real_runs):+.3f}, random "
              f"{mean(null_runs):+.3f} | noise floor {floor:+.3f} | real runs above it: "
              f"{beat} of {len(real_runs)}")
        print("  most chosen features (real): " + ", ".join(f"{f} ({n})" for f, n in top))
        if experiment == "C":
            p = pooled(real_runs)
            print(f"  real GO calls on test, all runs together: {p['calls']} calls, {p['hits']} right "
                  f"({p['hit_rate']:.1%} vs {p['expected_rate']:.1%} expected by chance)")
    print(f"\nSaved {len(rows)} runs to {args.out}")


def walk_forward_mode(args, real, n_ticks):
    windows = walk_forward_windows(len(real))
    if not windows:
        raise SystemExit(f"Walk-forward needs at least {WALK_TRAIN + WALK_VALIDATION + WALK_TEST} "
                         f"samples; there are {len(real)}.")
    print(f"Walk-forward, experiment C: {len(windows)} windows (train {WALK_TRAIN}, validation "
          f"{WALK_VALIDATION}, test {WALK_TEST}, sliding by {WALK_TEST})\n")
    rows, summary = [], {"real": [], "random": []}
    for data_name in ("real", "random"):
        for seed in range(1, args.runs + 1):
            samples = real if data_name == "real" else random_samples(n_ticks)
            results = walk_forward(samples, seed)
            for r in results:
                rows.append({"data": data_name} | r)
            p = pooled(results)
            summary[data_name].append(p)
            print(f"{data_name:<6} seed {seed:2d}: GO {p['calls']:3d}x on test windows, right "
                  f"{p['hits']:3d} ({p['hit_rate']:.1%} vs chance {p['expected_rate']:.1%}), "
                  f"pooled z {p['z']:+.2f}", flush=True)
            if data_name == "real" and seed == 1:
                for r in results:
                    print(f"    window {r['window']} (samples {r['start']}-{r['start'] + WALK_TRAIN + WALK_VALIDATION + WALK_TEST - 1}): "
                          f"{describe_run(r)} | {r['rule']}")
    write_results(rows, args.walk_out)

    floor = percentile([p["z"] for p in summary["random"]], 0.95)
    beat = sum(p["z"] > floor for p in summary["real"])
    win_floor = percentile([r["test_z"] for r in rows if r["data"] == "random"], 0.95)
    real_windows = [r for r in rows if r["data"] == "real"]
    win_beat = sum(r["test_z"] > win_floor for r in real_windows)
    print(f"\nPooled over windows: noise floor (95th percentile of random) z {floor:+.2f} | "
          f"real walks above it: {beat} of {len(summary['real'])}")
    print(f"Single windows: noise floor z {win_floor:+.2f} | real windows above it: {win_beat} of "
          f"{len(real_windows)} (about 5% expected by luck)")
    print(f"\nSaved {len(rows)} window results to {args.walk_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the stage 3 genetic algorithm experiments.")
    parser.add_argument("--samples", type=Path, default=SAMPLES_CSV)
    parser.add_argument("--ticks", type=Path, default=MERGED_TICKS_CSV,
                        help="merged tick stream, used to size the random runs")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--experiments", default="ABC", help="any of A, B, C")
    parser.add_argument("--walk-forward", action="store_true", help="experiment C in sliding windows")
    parser.add_argument("--out", type=Path, default=GA_RUNS_CSV)
    parser.add_argument("--walk-out", type=Path, default=WALK_CSV)
    args = parser.parse_args()

    real = read_samples(args.samples)
    n_ticks = count_ticks(args.ticks)
    counts = Counter(r["split"] for r in real)
    print(f"Real samples: {len(real):,} (train {counts['train']}, validation {counts['validation']}, "
          f"test {counts['test']}) | random runs use {n_ticks:,} known-random ticks each\n")
    if args.walk_forward:
        walk_forward_mode(args, real, n_ticks)
    else:
        fixed_split(args, real, n_ticks)


if __name__ == "__main__":
    main()
