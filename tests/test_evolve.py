import random

from ga_digits.evolve import evolve, scores, split_columns
from ga_digits.genome import Space, feature_menu, threshold_ranges

COLUMNS = ["signal", "noise_a", "noise_b"]


def planted_samples(n=900, seed=0):
    """y = 1 is likely when signal is high (60%) and rare otherwise (10%); noise columns are useless."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        signal = rng.random()
        y = int(rng.random() < (0.6 if signal > 0.7 else 0.1))
        rows.append({"y": y, "signal": signal, "noise_a": rng.random(), "noise_b": rng.random(),
                     "split": "train" if i < 0.6 * n else "validation" if i < 0.8 * n else "test"})
    return rows


def make(experiment, samples):
    data = split_columns(samples, COLUMNS)
    space = Space(feature_menu(COLUMNS), threshold_ranges({c: data["train"][c] for c in COLUMNS}), experiment)
    return space, data


def test_split_columns_keeps_time_order_per_split():
    data = split_columns(planted_samples(10), COLUMNS)
    assert [len(data[s]["y"]) for s in ("train", "validation", "test")] == [6, 2, 2]


def test_ga_finds_a_planted_signal_and_it_holds_on_test():
    for experiment in ("A", "B"):
        space, data = make(experiment, planted_samples())
        winner, generations, _ = evolve(space, data, seed=1, population_size=40, max_generations=40)
        assert "signal" in space.features(winner)
        assert scores(space, winner, data["test"])["skill"] > 0.05


def test_ga_is_repeatable_with_the_same_seed():
    space, data = make("B", planted_samples())
    a = evolve(space, data, seed=7, population_size=20, max_generations=10)
    b = evolve(space, data, seed=7, population_size=20, max_generations=10)
    assert a[0] == b[0] and a[2] == b[2]


def test_ga_stops_early_when_validation_stalls():
    space, data = make("A", planted_samples())
    _, generations, history = evolve(space, data, seed=3, population_size=20, max_generations=200, patience=5)
    assert generations == len(history) < 200


def test_experiment_c_finds_the_go_moments_and_respects_the_minimum_rate():
    space, data = make("C", planted_samples())
    winner, _, _ = evolve(space, data, seed=2, population_size=40, max_generations=40)
    assert "signal" in space.features(winner) and winner["direction"] == "no 0"
    test = scores(space, winner, data["test"])
    assert test["coverage"] >= 0.15 and test["hit_rate"] > 0.4 and test["z"] > 2


def test_a_go_ceiling_keeps_rules_selective():
    space, data = make("C", planted_samples())
    space.go_max = 0.4
    winner, _, _ = evolve(space, data, seed=4, population_size=40, max_generations=40)
    coverage = scores(space, winner, data["train"])["coverage"]
    assert 0.2 <= coverage <= 0.4
