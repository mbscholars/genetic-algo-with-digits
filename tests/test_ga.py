import pytest

from ga_digits.ga import percentile, random_samples, run_once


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
