import json

import pytest

from ga_digits.over5 import OVER5_JSON, chance_of_at_least, judge, new_trades


def test_binomial_upper_tail():
    assert chance_of_at_least(1, 1, 0.4) == pytest.approx(0.4)
    assert chance_of_at_least(0, 5, 0.4) == pytest.approx(1.0)
    assert chance_of_at_least(2, 2, 0.4) == pytest.approx(0.16)
    assert chance_of_at_least(1296, 3100, 0.40) < 0.05 < chance_of_at_least(1280, 3100, 0.40)


def ticks(digits, start=100):
    return [(start + 2 * i, 0.0, d, 2) for i, d in enumerate(digits)]


def test_trade_after_three_losses_only():
    # collected digits (each the tick after a 4; a collected 4 is also a barrier): 1, 5, 0, 7, 2, 3, 4, 9
    rows = ticks([4, 1, 4, 5, 4, 0, 4, 7, 4, 2, 4, 3, 4, 4, 9])
    assert new_trades(rows, 0) == [True, True]    # after 1,5,0 -> 7 wins; after 2,3,4 -> 9 wins
    rows = ticks([4, 1, 4, 6, 4, 0, 4, 7])          # 6 breaks the run: no trade
    assert new_trades(rows, 0) == []


def test_longer_run_triggers_every_step_and_lock_time_applies():
    rows = ticks([4, 0, 4, 1, 4, 2, 4, 3, 4, 8])     # collected 0,1,2,3,8
    assert new_trades(rows, 0) == [False, True]       # after 0,1,2 -> 3 loses; after 1,2,3 -> 8 wins
    assert new_trades(rows, 116) == [True]            # only the trade settled after the lock


def test_no_trades_across_a_hole():
    rows = ticks([4, 0, 4, 1, 4, 2]) + ticks([4, 9], start=300)
    assert new_trades(rows, 0) == []


def test_verdicts_only_at_their_targets():
    doc = {"verdicts": [{"name": "real", "trades_needed": 4, "against": 0.4, "pass_if_p_below": 0.05},
                        {"name": "profitable", "trades_needed": 8, "against": 0.4082, "pass_if_p_below": 0.05}]}
    r = judge(doc, [True] * 4)
    assert r[0]["verdict"] == "passed" and r[1]["verdict"] is None   # 4 of 4 at 40%: 2.6% by luck


def test_locked_file():
    doc = json.loads(OVER5_JSON.read_text(encoding="utf-8"))
    assert doc["count_trades_after_epoch"] == 1798012710
    assert [v["trades_needed"] for v in doc["verdicts"]] == [3100, 7700]
