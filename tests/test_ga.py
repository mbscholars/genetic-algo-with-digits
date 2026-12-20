import pytest

from ga_digits.ga import label_holdout, percentile, random_samples, run_once


def test_percentile_interpolates():
    assert percentile([0, 10], 0.95) == pytest.approx(9.5)
    assert percentile([3.0], 0.95) == 3.0


def test_random_samples_look_like_real_samples():
    samples = random_samples(30000)
    assert len(samples) > 100
    assert {"y", "split", "gap_last0", "noise"} <= set(samples[0])
    share = sum(s["y"] for s in samples) / len(samples)
    assert 0.1 < share < 0.3  # about 0.2059 if digits are random


def test_run_once_reports_scores_on_every_split():
    result = run_once(random_samples(30000), "A", seed=1)
    for split in ("train", "validation", "test"):
        assert {f"{split}_skill", f"{split}_brier_skill", f"{split}_ece"} <= set(result)
    assert result["conditions"] == 1 and result["rule"].startswith("IF ")


def test_walk_forward_windows_slide_by_the_test_size():
    from ga_digits.ga import walk_forward_windows
    assert walk_forward_windows(289) == [0, 40, 80]
    assert walk_forward_windows(199) == []


def test_label_window_marks_splits_in_time_order():
    from ga_digits.ga import label_window
    samples = [{"batch_id": i, "split": "test"} for i in range(300)]
    rows = label_window(samples, 40)
    assert len(rows) == 200 and rows[0]["batch_id"] == 40
    assert [r["split"] for r in rows].count("train") == 120 and rows[-1]["split"] == "test"
    assert samples[40]["split"] == "test"  # the originals are not changed


def test_pooled_go_calls_weigh_each_window_by_its_calls():
    from ga_digits.ga import pooled
    windows = [{"test_calls": 10, "test_hits": 5, "test_chance": 0.2},
               {"test_calls": 0, "test_hits": 0, "test_chance": 0.8}]
    p = pooled(windows)
    assert p["calls"] == 10 and p["hits"] == 5 and p["expected_rate"] == pytest.approx(0.2)
    assert p["z"] == pytest.approx((5 - 2) / (10 * 0.2 * 0.8) ** 0.5)


def test_experiment_c_runs_end_to_end_on_random_samples():
    result = run_once(random_samples(30000), "C", seed=1)
    assert {"test_calls", "test_hits", "test_z", "test_coverage"} <= set(result)
    assert result["rule"].startswith("GO (bet: ")


def test_beyond_floor_counts_both_directions():
    from ga_digits.ga import beyond_floor
    floor, above, below = beyond_floor([3.0, -3.0, 0.5], [-1.0, 1.0, 0.5, -0.5] * 5)
    assert floor == pytest.approx(1.0) and above == 1 and below == 1


def test_consistency_measures_how_one_sided_windows_are():
    from ga_digits.ga import consistency
    assert consistency([1.2, 0.3, 2.0]) == 1.0        # all better than chance
    assert consistency([-1.2, -0.3, -2.0]) == 1.0     # all worse: just as consistent
    assert consistency([1.0, -1.0, 0.5]) == pytest.approx(1 / 3)
    assert consistency([]) == 0.0


def test_label_holdout_tests_only_new_batches():
    samples = [{"batch_id": i} for i in range(300)]
    rows = label_holdout(samples, n_new=20, train=120, validation=40)
    test = [r["batch_id"] for r in rows if r["split"] == "test"]
    train = [r["batch_id"] for r in rows if r["split"] == "train"]
    validation = [r["batch_id"] for r in rows if r["split"] == "validation"]
    assert test == list(range(280, 300))
    assert train == list(range(120, 240)) and validation == list(range(240, 280))
