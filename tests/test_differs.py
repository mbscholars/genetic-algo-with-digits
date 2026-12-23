import json

import pytest

from ga_digits.differs import DIFFERS_JSON, chance_of_at_most, judge, new_bets


def test_binomial_tail():
    assert chance_of_at_most(0, 1) == pytest.approx(0.9)
    assert chance_of_at_most(1, 2) == pytest.approx(0.99)
    assert chance_of_at_most(1000, 10000) == pytest.approx(0.5, abs=0.02)
    assert chance_of_at_most(1215, 13000) < 0.05 < chance_of_at_most(1260, 13000)


def ticks(digits, start=100):
    return [(start + 2 * i, 0.0, d, 2) for i, d in enumerate(digits)]


def test_new_bets_pairs_consecutive_collected_digits_after_the_lock():
    rows = ticks([4, 7, 1, 4, 7, 4, 3])           # collected: 7 (t102), 7 (t108), 3 (t112)
    assert new_bets(rows, 0) == [(7, 7), (7, 3)]
    assert new_bets(rows, 108) == [(7, 3)]         # only bets settled after the lock


def test_bets_do_not_cross_a_hole():
    rows = ticks([4, 7]) + ticks([4, 7], start=200)
    assert new_bets(rows, 0) == []


def test_verdict_only_at_the_target():
    doc = {"bets_needed": 4, "repeat_rate_if_random": 0.10, "pass_if_p_below": 0.05}
    assert judge(doc, [(1, 2)] * 3)["verdict"] is None
    assert judge(doc, [(1, 2)] * 4)["verdict"] == "failed"   # 0 repeats in 4 happens 66% by luck


def test_locked_file():
    doc = json.loads(DIFFERS_JSON.read_text(encoding="utf-8"))
    assert doc["bets_needed"] == 13000 and doc["count_bets_after_epoch"] == 1798009332
