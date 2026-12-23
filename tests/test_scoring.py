import math

import pytest

from ga_digits.scoring import (BASE_RATE, brier, brier_skill, clip, ece, log_loss,
                               log_loss_skill)


def random_like_labels(n=10000):
    """Labels whose share of y = 1 equals the base rate, as random digits would give."""
    ones = round(n * BASE_RATE)
    return [1] * ones + [0] * (n - ones)


def test_base_rate_log_loss_is_about_0_508_nats():
    ys = random_like_labels()
    assert log_loss([BASE_RATE] * len(ys), ys) == pytest.approx(0.508, abs=0.001)


def test_base_rate_brier_is_about_0_164():
    ys = random_like_labels()
    assert brier([BASE_RATE] * len(ys), ys) == pytest.approx(0.1635, abs=0.001)


def test_base_rate_rule_has_zero_skill():
    ys = random_like_labels()
    ps = [BASE_RATE] * len(ys)
    assert log_loss_skill(ps, ys) == pytest.approx(0)
    assert brier_skill(ps, ys) == pytest.approx(0)


def test_overconfident_rule_has_negative_skill():
    ys = random_like_labels()
    assert log_loss_skill([0.99] * len(ys), ys) < 0


def test_knowing_the_answer_gives_positive_skill():
    ys = [1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert log_loss_skill([0.9 if y else 0.1 for y in ys], ys) > 0.5


def test_probabilities_are_clipped_so_a_miss_is_not_infinite():
    assert clip(0.0) == 0.01 and clip(1.0) == 0.99
    assert log_loss([1.0], [0]) == pytest.approx(-math.log(0.01))


def test_ece_is_zero_when_probabilities_match_outcomes():
    ys = [1, 0, 0, 0] * 25
    assert ece([0.25] * 100, ys) == pytest.approx(0)


def test_ece_of_overconfident_rule():
    ys = random_like_labels()
    assert ece([0.99] * len(ys), ys) == pytest.approx(0.99 - BASE_RATE, abs=0.001)


def test_selective_scores_judge_only_go_batches():
    from ga_digits.scoring import selective_scores
    ys = [1, 1, 0, 0, 0, 1, 0, 0, 0, 0]
    fires = [True, True, True, False, False, True, False, False, False, False]
    s = selective_scores(fires, ys, "no 0")
    assert s["calls"] == 4 and s["hits"] == 3 and s["coverage"] == 0.4
    assert s["hit_rate"] == 0.75 and s["lift"] == pytest.approx(0.75 - BASE_RATE) and s["z"] > 2


def test_selective_scores_bet_on_a_zero_and_silent_rule():
    from ga_digits.scoring import selective_scores
    s = selective_scores([True] * 4, [0, 0, 0, 1], "a 0")
    assert s["hits"] == 3 and s["chance"] == pytest.approx(1 - BASE_RATE)
    silent = selective_scores([False] * 4, [0, 0, 0, 1], "no 0")
    assert silent["calls"] == 0 and silent["z"] == 0.0 and silent["p_value"] == pytest.approx(0.5)
