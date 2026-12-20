import random

import pytest

from ga_digits.demo_trade import Trader

RULES = [{"name": "W1", "bet": "no 0"}, {"name": "W2", "bet": "a 0"},
         {"name": "W4", "bet": "a 0"}, {"name": "W5", "bet": "a 0"}]
NO_ZERO = [1] * 15
ONE_ZERO = [0] + [1] * 14


def trader(pick="switch", **kw):
    args = dict(stake=0.40, multiplier=1.125, max_stake=5.0, stop_loss=20.0)
    args.update(kw)
    return Trader(RULES, pick, rng=random.Random(1), **args)


def test_only_a0_genomes_can_hold_the_seat():
    t = trader("random")
    seats = {t.open_batch(i, {})[0] for i in range(50)}
    assert seats <= {"W2", "W4", "W5"} and len(seats) > 1


def test_buys_only_when_the_seat_says_go():
    t = trader()
    genome, _ = t.open_batch(0, {"W2": ("HOLD", "a 0"), "W4": ("HOLD", "a 0"), "W5": ("HOLD", "a 0")})
    assert not t.should_buy(0)
    t.close_batch(0, NO_ZERO)
    t.open_batch(1, {g: ("GO", "a 0") for g in ("W2", "W4", "W5")})
    assert t.should_buy(1) and not t.should_buy(2)


def test_stake_grows_after_all_lost_and_resets_after_a_win():
    t = trader()
    go = {g: ("GO", "a 0") for g in ("W2", "W4", "W5")}
    t.open_batch(0, go); t.bought(0)
    t.close_batch(0, NO_ZERO)
    assert t.money() == 0.45
    t.open_batch(1, go); t.bought(1)
    t.close_batch(1, NO_ZERO)
    assert t.money() == round(0.40 * 1.125 ** 2, 2)
    t.open_batch(2, go); t.bought(2)
    t.close_batch(2, ONE_ZERO)
    assert t.money() == 0.40


def test_stake_does_not_change_on_a_batch_without_trades():
    t = trader()
    t.open_batch(0, {})
    t.close_batch(0, NO_ZERO)
    assert t.money() == 0.40


def test_switch_keeps_a_winner_and_leaves_a_loser():
    t = trader("switch")
    go = {g: ("GO", "a 0") for g in ("W2", "W4", "W5")}
    first, _ = t.open_batch(0, go)
    t.close_batch(0, ONE_ZERO)                 # all right
    assert t.open_batch(1, go)[0] == first
    t.close_batch(1, NO_ZERO)                  # all wrong
    assert t.open_batch(2, go)[0] != first


def test_switch_moves_to_a_genome_whose_last_call_was_right():
    t = trader("switch")
    t.current = "W2"
    t.last_right = {"W2": False, "W4": False, "W5": True}
    assert t.choose() == "W5"


def test_limits_stop_trading():
    t = trader(max_stake=0.44)
    go = {g: ("GO", "a 0") for g in ("W2", "W4", "W5")}
    t.open_batch(0, go); t.bought(0)
    t.close_batch(0, NO_ZERO)
    t.open_batch(1, go)
    assert t.stopped and not t.should_buy(1)
    t2 = trader(stop_loss=1.0)
    t2.settled(-0.6); t2.settled(-0.6)
    assert t2.stopped


def test_unknown_pick_is_refused():
    with pytest.raises(ValueError):
        trader("best")


def test_pick_one_genome_by_name_in_any_form():
    for word in ("W4", "w4", "4"):
        t = trader(word)
        assert {t.open_batch(i, {})[0] for i in range(10)} == {"W4"}


def test_pick_refuses_a_no0_genome():
    with pytest.raises(ValueError, match="no 0"):
        trader("W1")


def test_load_env_reads_dotenv_without_overriding(tmp_path, monkeypatch):
    from ga_digits.demo_trade import load_env
    env = tmp_path / ".env"
    env.write_text('# comment\nDEMO_A="one"\nexport DEMO_B=two\nDEMO_C=three\n', encoding="utf-8")
    monkeypatch.delenv("DEMO_A", raising=False)
    monkeypatch.delenv("DEMO_B", raising=False)
    monkeypatch.setenv("DEMO_C", "kept")
    load_env(env)
    import os
    assert os.environ["DEMO_A"] == "one" and os.environ["DEMO_B"] == "two" and os.environ["DEMO_C"] == "kept"
    monkeypatch.delenv("DEMO_A"); monkeypatch.delenv("DEMO_B")
