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


LEAD = {"feature": "zero_rate_k4", "threshold": 0.105}
VOTERS = [{"name": "W1", "bet": "no 0"}, {"name": "W2", "bet": "a 0"}, {"name": "W4", "bet": "a 0"}]


def rule_trader(pick, min_vote=1):
    return Trader(VOTERS, pick, 0.40, 1.125, 5.0, 20.0, rng=random.Random(1), lead=LEAD, min_vote=min_vote)


def test_lead_pick_follows_the_locked_threshold():
    t = rule_trader("lead")
    assert t.open_batch(0, {}, {"zero_rate_k4": "0.1167"}) == ("LEAD", "GO")
    assert t.open_batch(1, {}, {"zero_rate_k4": "0.0833"}) == ("LEAD", "HOLD")
    assert t.open_batch(2, {}, None) == ("LEAD", "HOLD")      # warm-up: no features, no trade


def test_vote_counts_a0_minus_no0():
    calls = {"W1": ("GO", "no 0"), "W2": ("GO", "a 0"), "W4": ("GO", "a 0")}
    assert Trader.net_vote(calls) == 1
    assert rule_trader("vote").open_batch(0, calls)[1] == "GO"
    assert rule_trader("vote", min_vote=2).open_batch(0, calls)[1] == "HOLD"
    calls["W4"] = ("HOLD", "a 0")
    assert rule_trader("vote").open_batch(0, calls)[1] == "HOLD"   # net 0


def test_lead_plus_vote_needs_both():
    t = rule_trader("lead+vote")
    yes = {"W2": ("GO", "a 0")}
    assert t.open_batch(0, yes, {"zero_rate_k4": "0.12"})[1] == "GO"
    assert t.open_batch(1, yes, {"zero_rate_k4": "0.05"})[1] == "HOLD"
    assert t.open_batch(2, {}, {"zero_rate_k4": "0.12"})[1] == "HOLD"


def test_lead_pick_needs_the_locked_rule():
    with pytest.raises(ValueError):
        Trader(VOTERS, "lead", 0.40, 1.125, 5.0, 20.0)


def test_back_to_back_failures_are_counted():
    t = rule_trader("lead")
    pattern = [NO_ZERO, NO_ZERO, ONE_ZERO, NO_ZERO, ONE_ZERO, NO_ZERO, NO_ZERO, NO_ZERO]
    for i, digits in enumerate(pattern):
        t.open_batch(i, {}, {"zero_rate_k4": "0.2"}); t.bought(i)
        note = t.close_batch(i, digits)
    assert "3 failed batch(es) in a row" in note
    assert t.runs == [2, 1] and t.fail_run == 3 and t.traded == 8 and t.failed == 6
    report = "\n".join(t.streak_report())
    assert "longest run of failures: 3" in report and "runs of 2+ failures in a row: 2" in report
