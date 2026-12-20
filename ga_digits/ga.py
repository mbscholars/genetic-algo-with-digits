"""Stage 3: run both experiments on the real samples and on known-random ticks.

Run after filter and samples:

    python -m ga_digits.ga

For each experiment (A: one condition, B: up to three) it runs RUNS genetic algorithms with
different seeds on the real samples, then the same runs on fresh known-random digit streams
(Python's secrets module) of the same length, built through the same filter and features.
The random runs give the noise floor: how much test skill pure luck produces. A real result
counts only if its test skill beats the 95th percentile of the random runs' test skills.

Every winning rule is saved to data/processed/ga_runs.csv with its features and its
train / validation / test log-loss skill, Brier skill and ECE. Test rows are scored once,
after the run has picked its winner.
"""
import argparse
import csv
import secrets
from collections import Counter
from pathlib import Path

from .config import GA_RUNS_CSV, MERGED_TICKS_CSV, RUNS, SAMPLES_CSV
from .evolve import SPLITS, evolve, scores, split_columns
from .filter import barrier_filter
from .genome import Space, feature_menu, threshold_ranges
from .samples import build_samples, feature_names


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
    """One GA run. Returns a result dict with the winner and its scores on every split."""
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


def write_results(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the stage 3 genetic algorithm experiments.")
    parser.add_argument("--samples", type=Path, default=SAMPLES_CSV)
    parser.add_argument("--ticks", type=Path, default=MERGED_TICKS_CSV,
                        help="merged tick stream, used to size the random runs")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--experiments", default="AB", help="A, B or AB")
    parser.add_argument("--out", type=Path, default=GA_RUNS_CSV)
    args = parser.parse_args()

    real = read_samples(args.samples)
    n_ticks = count_ticks(args.ticks)
    counts = Counter(r["split"] for r in real)
    print(f"Real samples: {len(real):,} (train {counts['train']}, validation {counts['validation']}, "
          f"test {counts['test']}) | random runs use {n_ticks:,} known-random ticks each\n")

    rows = []
    for experiment in args.experiments:
        for data_name in ("real", "random"):
            for seed in range(1, args.runs + 1):
                samples = real if data_name == "real" else random_samples(n_ticks)
                result = {"data": data_name} | run_once(samples, experiment, seed)
                rows.append(result)
                print(f"{experiment} {data_name:<6} seed {seed:2d}: {result['generations']:3d} generations | "
                      f"skill train {result['train_skill']:+.3f}  validation {result['validation_skill']:+.3f}  "
                      f"test {result['test_skill']:+.3f} | {result['rule']}", flush=True)
    write_results(rows, args.out)

    print("\nSummary (test skill above 0 beats the base rate; it counts only above the noise floor)")
    for experiment in args.experiments:
        real_runs = [r for r in rows if r["experiment"] == experiment and r["data"] == "real"]
        null_runs = [r for r in rows if r["experiment"] == experiment and r["data"] == "random"]
        floor = percentile([r["test_skill"] for r in null_runs], 0.95)
        beat = sum(r["test_skill"] > floor for r in real_runs)
        mean_real = sum(r["test_skill"] for r in real_runs) / len(real_runs)
        mean_null = sum(r["test_skill"] for r in null_runs) / len(null_runs)
        top = Counter(f for r in real_runs for f in r["features"].split()).most_common(3)
        print(f"Experiment {experiment}: mean test skill real {mean_real:+.4f}, random {mean_null:+.4f} | "
              f"noise floor (95th percentile of random) {floor:+.4f} | "
              f"real runs above it: {beat} of {len(real_runs)}")
        print(f"  most chosen features (real): " + ", ".join(f"{f} ({n})" for f, n in top))
        print(f"  mean test Brier skill real {sum(r['test_brier_skill'] for r in real_runs) / len(real_runs):+.4f}, "
              f"mean test ECE real {sum(r['test_ece'] for r in real_runs) / len(real_runs):.4f}")
    print(f"\nSaved {len(rows)} runs to {args.out}")


if __name__ == "__main__":
    main()
