import json

import pytest

from ga_digits.genome import Space, feature_menu, threshold_ranges
from ga_digits.watchlist import concrete, describe, fires, freeze, new_rows, track

RULE = {"bet": "a 0", "combine": "AND", "reversed": False,
        "conditions": [{"column": "x", "op": ">=", "threshold": 5.0}]}


def test_concrete_rules_keep_the_real_threshold_and_can_be_reversed():
    space = Space(feature_menu(["x"]), threshold_ranges({"x": [float(i) for i in range(101)]}), "C")
    genome = {"conditions": [{"on": True, "feature": 0, "param": 0, "op": ">=", "thr": 0.5},
                             {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0}],
              "combine": "AND", "direction": "no 0"}
    rule = concrete(space, genome, reverse=True)
    assert rule["bet"] == "a 0" and rule["reversed"]
    assert rule["conditions"] == [{"column": "x", "op": ">=", "threshold": pytest.approx(50.0)}]
    assert "against" in describe(rule)


def test_fires_checks_every_condition():
    assert fires(RULE, {"x": "6"}) and not fires(RULE, {"x": "4"})


def test_only_batches_after_the_freeze_count():
    samples = [{"batch_id": "1"}, {"batch_id": "2"}, {"batch_id": "3"}]
    starts = {"1": 100, "2": 200, "3": 300}
    assert [r["batch_id"] for r in new_rows(samples, starts, after_epoch=200)] == ["3"]


def test_track_compares_with_chance_and_with_always_betting():
    rows = [{"x": 6, "y": 0}, {"x": 6, "y": 0}, {"x": 1, "y": 1}, {"x": 1, "y": 1}]
    s = track(RULE, rows)
    assert s["calls"] == 2 and s["hits"] == 2 and s["hit_rate"] == 1.0
    assert s["always_rate"] == 0.5   # always betting "a 0" was right on 2 of the 4 new batches


def test_a_frozen_watchlist_is_never_overwritten(tmp_path):
    path = tmp_path / "watchlist.json"
    freeze([RULE], after_epoch=123, path=path)
    assert json.loads(path.read_text())["track_batches_starting_after_epoch"] == 123
    with pytest.raises(FileExistsError):
        freeze([RULE], after_epoch=456, path=path)
