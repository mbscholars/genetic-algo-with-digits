import pytest

from ga_digits.regime import acted, decide, library_windows, persistence, run_regime, state, watch
from ga_digits.scoring import BASE_RATE
from tests.test_evolve import planted_samples


class FiresAlways:
    """Stand-in for a Space: the rule fires on every row."""
    def fires(self, rule, rows):
        return [True] * len(rows["y"])


def test_library_stretches_cover_the_library_period():
    assert library_windows(160, 60, 20, 20) == [0, 20, 40, 60, 80]


def test_states_follow_the_record():
    assert [state(z, 1.0) for z in (None, -1.5, -1.0, 0.3, 1.0, 2.0)] == \
        [None, "reversed", "reversed", "waiting", "on", "on"]


def test_watch_uses_only_earlier_calls_for_the_record():
    samples = [{"batch_id": i, "y": 1, "x": 0.0} for i in range(30)]
    library = [(FiresAlways(), {"direction": "no 0"}, "always no 0")]
    events = watch(library, samples, start=5, record=20, min_record=10)
    assert len(events) == 25 and events[0]["batch_id"] == 5
    assert all(e["z_before"] is None for e in events[:10])
    assert events[10]["z_before"] > 0  # 10 earlier calls, all right


def test_a_reversed_rule_is_bet_against():
    e = {"z_before": -2.0, "right": False, "chance": BASE_RATE}
    assert acted(e, 1.0) == (True, pytest.approx(1 - BASE_RATE))


def test_decide_follows_the_rule_most_in_charge_and_holds_otherwise():
    events = [
        {"t": 0, "batch_id": 10, "rule": 0, "bet": "no 0", "right": True, "chance": BASE_RATE, "z_before": 1.5},
        {"t": 0, "batch_id": 10, "rule": 1, "bet": "no 0", "right": True, "chance": BASE_RATE, "z_before": -2.5},
        {"t": 1, "batch_id": 11, "rule": 0, "bet": "no 0", "right": True, "chance": BASE_RATE, "z_before": 0.2},
    ]
    d = decide(events, 1.0)
    assert len(d) == 1                                   # batch 11: nobody in charge, HOLD
    assert d[0]["rule"] == 1 and d[0]["bet"] == "a 0"    # rule 1 is reversed and more extreme
    assert d[0]["right"] is False


def test_persistence_scores_each_state():
    events = [{"z_before": 2.0, "right": True, "chance": 0.5},
              {"z_before": -2.0, "right": True, "chance": 0.5},
              {"z_before": 0.0, "right": False, "chance": 0.5}]
    p = persistence(events, 1.0)
    assert p["on"]["hits"] == 1 and p["reversed"]["hits"] == 0 and p["waiting"]["calls"] == 1


def test_a_lasting_edge_stays_on_and_pays():
    samples = [dict(r, batch_id=i) for i, r in enumerate(planted_samples(600))]
    result = run_regime(samples, seed=1, n=160, population_size=30, max_generations=15)
    assert result["library"] and result["watched"] == 440
    on = result["persistence"]["on"]
    assert on["calls"] > 50 and on["z"] > 3
