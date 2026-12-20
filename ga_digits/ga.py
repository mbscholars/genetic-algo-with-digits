"""Stage 3: run the experiments on the real samples and on known-random ticks.

Run after filter and samples:

    python -m ga_digits.ga                  # experiments A, B and C, one fixed split
    python -m ga_digits.ga --walk-forward   # experiment C in sliding time windows
    python -m ga_digits.ga --combine        # experiment D: weak signals combined by vote
    python -m ga_digits.ga --combine --walk-forward
    python -m ga_digits.ga --combine --test-after 295   # judge only batches after 295
    python -m ga_digits.ga --regime         # experiment E: rules that take turns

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

For experiment C a signal only has to differ from random, in either direction: a rule whose GO
calls are reliably wrong is as useful as one that is reliably right (bet the other way). So C is
judged two-sided: a run counts if its test z-score is further from 0 than the 95th percentile of
|z| on random digits, and the report says whether it lies above or below chance. Walk-forward
also measures consistency: whether a walk's windows all stray from chance the same way, compared
with how often that happens on random digits.

Experiment D (--combine) stacks a pool of GO/HOLD rules by vote into strong GO, weak GO and HOLD
(see combine.py) and judges each level two-sided against the same pipeline on random digits.

Results are saved to data/processed/ga_runs.csv or ga_walk_forward.csv. Test rows are scored
once, after a run has picked its winner.
"""
import argparse
import csv
import math
import secrets
from collections import Counter
from pathlib import Path

from .config import (LIBRARY_BATCHES, RECORD_CALLS, Z_ON, DATA_DIR, GA_RUNS_CSV, MERGED_TICKS_CSV, POOL_SIZE, RUNS, SAMPLES_CSV,
                     STREAK_K, STRONG_VOTES, WALK_TEST, WALK_TRAIN, WALK_VALIDATION)
from .combine import LEVELS, STREAKS, distinct_calls, pool_levels, run_combined, score_calls
from .regime import STATES, run_regime
from .evolve import SPLITS, evolve, scores, split_columns
from .filter import barrier_filter
from .genome import Space, feature_menu, threshold_ranges
from .samples import build_samples, feature_names

WALK_CSV = DATA_DIR / "processed" / "ga_walk_forward.csv"
COMBINED_CSV = DATA_DIR / "processed" / "ga_combined.csv"
REGIME_CSV = DATA_DIR / "processed" / "ga_regime.csv"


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


def beyond_floor(real_values, random_values, q: float = 0.95):
    """Two-sided noise floor: the q-percentile of |value| on random data.

    Returns (floor, real values above +floor, real values below -floor).
    """
    floor = percentile([abs(v) for v in random_values], q)
    return floor, sum(v > floor for v in real_values), sum(v < -floor for v in real_values)


def consistency(zs) -> float:
    """How one-sided a walk's windows are: |sum of signs of z| / windows.

    1 means every window strayed from chance the same way (all better or all worse);
    near 0 means mixed. Windows with no GO calls count as 0.
    """
    signs = [(z > 0) - (z < 0) for z in zs]
    return abs(sum(signs)) / len(signs) if signs else 0.0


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
        unit = "GO z-score" if experiment == "C" else "log-loss skill"
        mean = lambda runs: sum(floor_score(r) for r in runs) / len(runs)
        top = Counter(f for r in real_runs for f in r["features"].split()).most_common(3)
        if experiment == "C":  # two-sided: far from chance either way is a signal
            floor, above, below = beyond_floor([floor_score(r) for r in real_runs],
                                               [floor_score(r) for r in null_runs])
            verdict = (f"noise floor |z| {floor:.2f} | real runs beyond it: {above} above chance, "
                       f"{below} below chance, of {len(real_runs)}")
        else:
            floor = percentile([floor_score(r) for r in null_runs], 0.95)
            beat = sum(floor_score(r) > floor for r in real_runs)
            verdict = f"noise floor {floor:+.3f} | real runs above it: {beat} of {len(real_runs)}"
        print(f"Experiment {experiment} ({unit}): mean test real {mean(real_runs):+.3f}, random "
              f"{mean(null_runs):+.3f} | {verdict}")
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
            p = pooled(results) | {"consistency": consistency([r["test_z"] for r in results])}
            summary[data_name].append(p)
            print(f"{data_name:<6} seed {seed:2d}: GO {p['calls']:3d}x on test windows, right "
                  f"{p['hits']:3d} ({p['hit_rate']:.1%} vs chance {p['expected_rate']:.1%}), "
                  f"pooled z {p['z']:+.2f} | windows " + " ".join(f"{r['test_z']:+.1f}" for r in results)
                  + f" | consistency {p['consistency']:.2f}", flush=True)
            if data_name == "real" and seed == 1:
                for r in results:
                    print(f"    window {r['window']} (samples {r['start']}-{r['start'] + WALK_TRAIN + WALK_VALIDATION + WALK_TEST - 1}): "
                          f"{describe_run(r)} | {r['rule']}")
    write_results(rows, args.walk_out)

    print("\nA signal only has to differ from random, either way (two-sided), or be consistent.")
    floor, above, below = beyond_floor([p["z"] for p in summary["real"]], [p["z"] for p in summary["random"]])
    print(f"Different, pooled over windows: noise floor |z| {floor:.2f} | real walks beyond it: "
          f"{above} above chance, {below} below, of {len(summary['real'])}")
    real_z = [r["test_z"] for r in rows if r["data"] == "real"]
    w_floor, w_above, w_below = beyond_floor(real_z, [r["test_z"] for r in rows if r["data"] == "random"])
    print(f"Different, single windows: noise floor |z| {w_floor:.2f} | real windows beyond it: "
          f"{w_above} above, {w_below} below, of {len(real_z)} (about 5% expected by luck)")
    one_sided = {name: sum(p["consistency"] == 1 for p in runs) / len(runs) for name, runs in summary.items()}
    print(f"Consistent: walks whose windows all strayed the same way: real {one_sided['real']:.0%}, "
          f"random {one_sided['random']:.0%}")
    print(f"\nSaved {len(rows)} window results to {args.walk_out}")


def describe_levels(levels) -> str:
    parts = []
    for level in LEVELS:
        s = levels[level]
        if s["calls"]:
            parts.append(f"{level} GO {s['calls']:3d}x, right {s['hits']:3d} ({s['hit_rate']:.0%} vs "
                         f"chance {s['expected_rate']:.0%}), z {s['z']:+.2f}")
        else:
            parts.append(f"{level} GO never")
    for name in STREAKS:
        s = levels[name]
        label = name.replace("_", " ")
        parts.append(f"{label} {s['hits']}/{s['calls']}" if s["calls"] else f"{label} -")
    return " | ".join(parts)


def flatten(levels):
    return {f"{level}_{k}": v for level in LEVELS + STREAKS for k, v in levels[level].items()
            if k not in ("expected", "variance")}


def combined_summary(summary):
    """Two-sided floors per level, plus whether strong GO strays further from chance than weak."""
    print("\nA level counts if its z is further from 0 than random digits get (two-sided).")
    for level in LEVELS:
        real_z = [lv[level]["z"] for lv in summary["real"]]
        floor, above, below = beyond_floor(real_z, [lv[level]["z"] for lv in summary["random"]])
        calls = pool_levels([lv[level] for lv in summary["real"]])
        rate = f"{calls['hit_rate']:.1%} vs {calls['expected_rate']:.1%} chance" if calls["calls"] else "no calls"
        print(f"  {level:<6} GO: noise floor |z| {floor:.2f} | real beyond it: {above} above chance, "
              f"{below} below, of {len(real_z)} | real calls together: {calls['calls']}, {rate}")
    for name in ("real", "random"):
        strong = sum(abs(lv["strong"]["z"]) for lv in summary[name]) / len(summary[name])
        weak = sum(abs(lv["weak"]["z"]) for lv in summary[name]) / len(summary[name])
        print(f"  {name:<6}: average distance from chance |z|: strong {strong:.2f}, weak {weak:.2f}")
    print(f"\nBack-to-back: the strong GO that follows {STREAK_K} strong GOs in a row that were all "
          f"right (or all wrong).")
    for name in STREAKS:
        real_z = [lv[name]["z"] for lv in summary["real"] if lv[name]["calls"]]
        random_z = [lv[name]["z"] for lv in summary["random"] if lv[name]["calls"]]
        calls = pool_levels([lv[name] for lv in summary["real"]])
        label = name.replace("_", " ")
        if not calls["calls"] or not random_z:
            print(f"  {label:<11}: too few strong GOs in a row to check")
            continue
        floor, above, below = beyond_floor(real_z, random_z)
        print(f"  {label:<11}: real calls together: {calls['calls']}, right {calls['hit_rate']:.1%} vs "
              f"{calls['expected_rate']:.1%} chance, z {calls['z']:+.2f} | noise floor |z| {floor:.2f}: "
              f"{above} above, {below} below, of {len(real_z)} runs with such calls")


def tag_calls(calls, data_name, seed):
    """Random runs each use their own random digits, so their batches never repeat across runs."""
    if data_name == "real":
        return calls
    return {name: [dict(c, batch_id=(seed, c["batch_id"])) for c in group]
            for name, group in calls.items()}


def distinct_summary(streak_lists):
    """The back-to-back check with each batch counted once, against each block's own 0 rate."""
    print("\nBack-to-back, each batch counted once. Chance here is how often the same bet was right "
          "on the other\nbatches of the same block, so blocks with unusually many or few 0s do not "
          "count as an edge.")
    for name in STREAKS:
        label = name.replace("_", " ")
        for data_name in ("real", "random"):
            lists = [calls[name] for calls in streak_lists[data_name]]
            total = sum(len(c) for c in lists)
            calls, conflicts = distinct_calls(lists)
            if not calls:
                print(f"  {label:<11} {data_name:<6}: no calls")
                continue
            s = score_calls(calls)
            print(f"  {label:<11} {data_name:<6}: {s['calls']:3d} separate batches (from {total} calls), "
                  f"right {s['hit_rate']:.1%} vs {s['expected_rate']:.1%} chance, z {s['z']:+.2f}"
                  + (f", {conflicts} batches bet both ways by different runs" if conflicts else ""))


def combined_fixed(args, real, n_ticks):
    print(f"Experiment D: pools of {POOL_SIZE} GO/HOLD rules, strong GO at a net vote of "
          f"{STRONG_VOTES} or more\n")
    rows, summary = [], {"real": [], "random": []}
    streak_lists = {"real": [], "random": []}
    for data_name in ("real", "random"):
        for seed in range(1, args.runs + 1):
            samples = real if data_name == "real" else random_samples(n_ticks)
            result = run_combined(samples, seed)
            both = result["levels"] | result["streaks"]
            summary[data_name].append(both)
            streak_lists[data_name].append(tag_calls(result["streak_calls"], data_name, seed))
            rows.append({"data": data_name, "seed": seed} | flatten(both)
                        | {"pool": " || ".join(result["pool"])})
            print(f"{data_name:<6} seed {seed:2d}: {describe_levels(both)}", flush=True)
    write_results(rows, args.combined_out)
    combined_summary(summary)
    distinct_summary(streak_lists)
    print(f"\nSaved {len(rows)} runs to {args.combined_out}")


def combined_walk_forward(args, real, n_ticks):
    windows = walk_forward_windows(len(real))
    if not windows:
        raise SystemExit(f"Walk-forward needs at least {WALK_TRAIN + WALK_VALIDATION + WALK_TEST} "
                         f"samples; there are {len(real)}.")
    print(f"Experiment D walk-forward: {len(windows)} windows, pools of {POOL_SIZE} rules, strong GO "
          f"at a net vote of {STRONG_VOTES} or more\n")
    rows, summary = [], {"real": [], "random": []}
    streak_lists = {"real": [], "random": []}
    one_sided = {"real": [], "random": []}
    for data_name in ("real", "random"):
        for seed in range(1, args.runs + 1):
            samples = real if data_name == "real" else random_samples(n_ticks)
            per_window = []
            for w, start in enumerate(walk_forward_windows(len(samples))):
                result = run_combined(label_window(samples, start), seed)
                both = result["levels"] | result["streaks"]
                streak_lists[data_name].append(tag_calls(result["streak_calls"], data_name, seed))
                per_window.append(both)
                rows.append({"data": data_name, "seed": seed, "window": w, "start": start}
                            | flatten(both) | {"pool": " || ".join(result["pool"])})
            pooled_levels = {level: pool_levels([lv[level] for lv in per_window])
                             for level in LEVELS + STREAKS}
            summary[data_name].append(pooled_levels)
            strong_windows = [lv["strong"]["z"] for lv in per_window if lv["strong"]["calls"]]
            one_sided[data_name].append(len(strong_windows) > 1 and consistency(strong_windows) == 1)
            print(f"{data_name:<6} seed {seed:2d}: {describe_levels(pooled_levels)} | strong by window "
                  + " ".join(f"{lv['strong']['z']:+.1f}" if lv["strong"]["calls"] else "  -  " for lv in per_window),
                  flush=True)
    write_results(rows, args.combined_out)
    combined_summary(summary)
    distinct_summary(streak_lists)
    print(f"  Consistent: walks whose strong-GO windows all strayed the same way: real "
          f"{sum(one_sided['real']) / len(one_sided['real']):.0%}, random "
          f"{sum(one_sided['random']) / len(one_sided['random']):.0%}")
    print(f"\nSaved {len(rows)} window results to {args.combined_out}")


def label_holdout(samples, n_new: int, train: int = WALK_TRAIN, validation: int = WALK_VALIDATION):
    """Breed and pick only on old batches; test only on the last n_new batches.

    The last train + validation old batches are used (the walk-forward layout, where the
    bounce-back lead first showed); every new batch is test. Nothing new is seen while the pool
    is built.
    """
    old, new = samples[:-n_new], samples[-n_new:]
    breed = old[-(train + validation):]
    return ([dict(r, split="train") for r in breed[:train]]
            + [dict(r, split="validation") for r in breed[train:]]
            + [dict(r, split="test") for r in new])


def combined_holdout(args, real, n_ticks):
    n_new = sum(int(r["batch_id"]) > args.test_after for r in real)
    if not n_new:
        raise SystemExit(f"No batches after {args.test_after}; fetch new ticks first.")
    print(f"Experiment D on new batches only: pools bred on the {WALK_TRAIN + WALK_VALIDATION} batches "
          f"up to {args.test_after}, judged on the {n_new} batches after it.\n")
    rows, summary = [], {"real": [], "random": []}
    streak_lists = {"real": [], "random": []}
    for data_name in ("real", "random"):
        for seed in range(1, args.runs + 1):
            samples = real if data_name == "real" else random_samples(n_ticks)
            result = run_combined(label_holdout(samples, n_new), seed)
            both = result["levels"] | result["streaks"]
            summary[data_name].append(both)
            streak_lists[data_name].append(tag_calls(result["streak_calls"], data_name, seed))
            rows.append({"data": data_name, "seed": seed} | flatten(both)
                        | {"pool": " || ".join(result["pool"])})
            print(f"{data_name:<6} seed {seed:2d}: {describe_levels(both)}", flush=True)
    write_results(rows, args.combined_out)
    combined_summary(summary)
    distinct_summary(streak_lists)
    print(f"\nSaved {len(rows)} runs to {args.combined_out}")


def describe_score(s) -> str:
    if not s["calls"]:
        return "no calls"
    return (f"{s['calls']:3d} calls, right {s['hit_rate']:.0%} vs chance {s['expected_rate']:.0%}, "
            f"z {s['z']:+.2f}")


def regime_mode(args, real, n_ticks):
    print(f"Experiment E: a library bred once on the first {LIBRARY_BATCHES} batches, then every rule "
          f"watched on the rest.\nRecent record = last {RECORD_CALLS} calls; on at z >= {Z_ON:g}, "
          f"reversed at z <= -{Z_ON:g}.\nOn/reversed rows show acting on the state (follow / bet "
          f"against); decision = GO with the rule most in charge.\n")
    rows, summary, decisions = [], {"real": [], "random": []}, {"real": [], "random": []}
    for data_name in ("real", "random"):
        for seed in range(1, args.runs + 1):
            samples = real if data_name == "real" else random_samples(n_ticks)
            result = run_regime(samples, seed)
            scores = result["persistence"] | {"decision": result["decision_score"]}
            summary[data_name].append(scores)
            decisions[data_name].append(result["decisions"] if data_name == "real" else
                                        [dict(d, batch_id=(seed, d["batch_id"])) for d in result["decisions"]])
            rows.append({"data": data_name, "seed": seed, "library": len(result["library"]),
                         "watched": result["watched"]}
                        | {f"{name}_{k}": v for name, sc in scores.items() for k, v in sc.items()
                           if k not in ("expected", "variance")}
                        | {"rules": " || ".join(result["library"])})
            print(f"{data_name:<6} seed {seed:2d}: {len(result['library']):2d} rules | "
                  + " | ".join(f"{name} {describe_score(scores[name])}" for name in ("on", "reversed"))
                  + f" | decision {describe_score(scores['decision'])}", flush=True)
    write_results(rows, args.regime_out)

    print("\nCounts only if further from chance than random digits get (two-sided).")
    for name in ("on", "reversed", "waiting", "decision"):
        real_z = [sc[name]["z"] for sc in summary["real"] if sc[name]["calls"]]
        random_z = [sc[name]["z"] for sc in summary["random"] if sc[name]["calls"]]
        together = pool_levels([sc[name] for sc in summary["real"]])
        if not real_z or not random_z:
            print(f"  {name:<9}: too few calls")
            continue
        floor, above, below = beyond_floor(real_z, random_z)
        random_together = pool_levels([sc[name] for sc in summary["random"]])
        print(f"  {name:<9}: real {together['calls']} calls, right {together['hit_rate']:.1%} vs "
              f"{together['expected_rate']:.1%} chance | random {random_together['hit_rate']:.1%} vs "
              f"{random_together['expected_rate']:.1%} | floor |z| {floor:.2f}: {above} above, "
              f"{below} below, of {len(real_z)}")
    calls, conflicts = distinct_calls(decisions["real"])
    if calls:
        s = score_calls(calls)
        print(f"\nDecisions, each real batch counted once: {s['calls']} batches, right "
              f"{s['hit_rate']:.1%} vs {s['expected_rate']:.1%} chance, z {s['z']:+.2f}"
              + (f" ({conflicts} batches bet both ways by different runs)" if conflicts else ""))
    if args.test_after is not None:
        new = [[d for d in run if int(d["batch_id"]) > args.test_after] for run in decisions["real"]]
        calls, _ = distinct_calls(new)
        if calls:
            s = score_calls(calls)
            print(f"New batches only (after {args.test_after}): {s['calls']} batches, right "
                  f"{s['hit_rate']:.1%} vs {s['expected_rate']:.1%} chance, z {s['z']:+.2f}")
        else:
            print(f"New batches only (after {args.test_after}): no decisions")
    print(f"\nSaved {len(rows)} runs to {args.regime_out}")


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
    parser.add_argument("--combine", action="store_true", help="experiment D: weak signals combined by vote")
    parser.add_argument("--combined-out", type=Path, default=COMBINED_CSV)
    parser.add_argument("--regime", action="store_true", help="experiment E: rules that take turns")
    parser.add_argument("--regime-out", type=Path, default=REGIME_CSV)
    parser.add_argument("--test-after", type=int, help="with --combine: breed on batches up to this "
                        "batch id, judge only the batches after it")
    args = parser.parse_args()

    real = read_samples(args.samples)
    n_ticks = count_ticks(args.ticks)
    counts = Counter(r["split"] for r in real)
    print(f"Real samples: {len(real):,} (train {counts['train']}, validation {counts['validation']}, "
          f"test {counts['test']}) | random runs use {n_ticks:,} known-random ticks each\n")
    if args.regime:
        regime_mode(args, real, n_ticks)
    elif args.combine and args.test_after is not None:
        combined_holdout(args, real, n_ticks)
    elif args.combine and args.walk_forward:
        combined_walk_forward(args, real, n_ticks)
    elif args.combine:
        combined_fixed(args, real, n_ticks)
    elif args.walk_forward:
        walk_forward_mode(args, real, n_ticks)
    else:
        fixed_split(args, real, n_ticks)


if __name__ == "__main__":
    main()
