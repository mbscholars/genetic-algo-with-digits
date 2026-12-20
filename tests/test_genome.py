import random

from ga_digits.genome import Space, feature_menu, threshold_ranges

COLUMNS = ["zero_rate_k1", "zero_rate_k2", "gap_last0", "ema_zero_a05", "ema_zero_a1", "noise"]


def make_space(experiment="B"):
    rows = {c: [float(i) for i in range(101)] for c in COLUMNS}
    return Space(feature_menu(COLUMNS), threshold_ranges(rows), experiment), rows


def test_feature_menu_groups_parameter_settings():
    assert feature_menu(COLUMNS) == [("zero_rate", ["zero_rate_k1", "zero_rate_k2"]),
                                     ("gap_last0", ["gap_last0"]),
                                     ("ema_zero", ["ema_zero_a05", "ema_zero_a1"]),
                                     ("noise", ["noise"])]


def test_threshold_range_is_1st_to_99th_percentile():
    assert threshold_ranges({"x": [float(i) for i in range(101)]}) == {"x": (1.0, 99.0)}


def test_experiment_a_has_one_condition_always_on():
    space, _ = make_space("A")
    rng = random.Random(0)
    for _ in range(50):
        g = space.random_genome(rng)
        space.mutate(g, rng, rate=1.0)
        assert len(g["conditions"]) == 1 and g["conditions"][0]["on"]


def test_experiment_b_never_has_every_switch_off():
    space, _ = make_space("B")
    rng = random.Random(1)
    for _ in range(200):
        g = space.random_genome(rng)
        for c in g["conditions"]:
            c["on"] = False
        space.repair(g, rng)
        assert sum(c["on"] for c in g["conditions"]) == 1


def test_parameter_gene_picks_a_setting_of_the_current_feature():
    space, _ = make_space()
    cond = {"on": True, "feature": 0, "param": 0.99, "op": "<=", "thr": 0.5}
    assert space.column(cond) == "zero_rate_k2"
    cond["feature"] = 1
    assert space.column(cond) == "gap_last0"  # no parameter: the gene is ignored


def test_threshold_gene_maps_onto_training_range():
    space, _ = make_space()
    cond = {"on": True, "feature": 1, "param": 0.0, "op": "<=", "thr": 0.5}
    assert space.threshold(cond) == 50.0


def test_predict_and_describe_a_two_condition_rule():
    space, rows = make_space()
    g = {"conditions": [{"on": True, "feature": 1, "param": 0, "op": ">=", "thr": 0.5},
                        {"on": True, "feature": 3, "param": 0, "op": "<=", "thr": 0.75},
                        {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0.0}],
         "combine": "AND", "p_true": 0.3, "p_false": 0.2}
    ps = space.predict(g, rows)
    assert ps[49] == 0.2 and ps[50] == 0.3 and ps[74] == 0.3 and ps[75] == 0.2
    assert space.describe(g) == "IF (gap_last0 >= 50 AND noise <= 74.5) THEN p(no 0) = 0.300 ELSE 0.200"


def test_crossover_takes_every_gene_from_a_parent():
    space, _ = make_space()
    rng = random.Random(2)
    a, b = space.random_genome(rng), space.random_genome(rng)
    child = space.crossover(a, b, rng)
    for key in ("combine", "p_true", "p_false"):
        assert child[key] in (a[key], b[key])
    for cc, ca, cb in zip(child["conditions"], a["conditions"], b["conditions"]):
        assert all(cc[k] in (ca[k], cb[k]) for k in cc)


def test_mutation_keeps_genes_in_range():
    space, _ = make_space()
    rng = random.Random(3)
    g = space.random_genome(rng)
    for _ in range(500):
        space.mutate(g, rng, rate=0.5)
        assert 0.01 <= g["p_true"] <= 0.99 and 0.01 <= g["p_false"] <= 0.99
        assert all(0 <= c["thr"] <= 1 and 0 <= c["param"] < 1 for c in g["conditions"])


def test_experiment_c_says_go_or_hold_with_a_direction():
    space, rows = make_space("C")
    rng = random.Random(4)
    g = space.random_genome(rng)
    assert g["direction"] in ("no 0", "a 0") and "p_true" not in g
    g["conditions"] = [{"on": True, "feature": 1, "param": 0, "op": ">=", "thr": 0.5},
                       {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0.0},
                       {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0.0}]
    g["direction"] = "no 0"
    fires = space.fires(g, rows)
    assert not fires[49] and fires[50]
    assert space.describe(g) == "GO (bet: no 0 in next batch) IF gap_last0 >= 50 ELSE HOLD"


def test_experiment_c_breeds_and_mutates_its_direction():
    space, _ = make_space("C")
    rng = random.Random(5)
    a, b = space.random_genome(rng), space.random_genome(rng)
    child = space.crossover(a, b, rng)
    assert set(child) == {"conditions", "combine", "direction"}
    seen = set()
    for _ in range(100):
        space.mutate(child, rng, rate=0.5)
        seen.add(child["direction"])
    assert seen == {"no 0", "a 0"}


def test_zero_streak_settings_are_one_feature():
    assert feature_menu(["zero_streak_b0", "zero_streak_b1", "dry_streak"]) == [
        ("zero_streak", ["zero_streak_b0", "zero_streak_b1"]), ("dry_streak", ["dry_streak"])]
