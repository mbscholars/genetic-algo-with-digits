import pytest

from ga_digits.combine import (level_of, level_scores, net_votes, pool_levels, run_combined,
                               streak_calls, streak_scores, distinct_calls)
from ga_digits.genome import Space, feature_menu, threshold_ranges
from ga_digits.scoring import BASE_RATE
from tests.test_evolve import planted_samples


def test_levels_follow_the_net_vote():
    assert [level_of(v, strong=3) for v in (-4, -3, -2, 0, 1, 2, 3)] == \
        ["strong", "strong", "weak", None, "weak", "weak", "strong"]


def test_rules_vote_for_their_bet_and_votes_cancel():
    columns = ["x"]
    rows = {"x": [float(i) for i in range(101)], "y": [0] * 101}
    space = Space(feature_menu(columns), threshold_ranges({"x": rows["x"]}), "C")

    def rule(direction, op, thr):
        return {"conditions": [{"on": True, "feature": 0, "param": 0, "op": op, "thr": thr},
                               {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0},
                               {"on": False, "feature": 0, "param": 0, "op": "<=", "thr": 0}],
                "combine": "AND", "direction": direction}

    pool = [rule("no 0", ">=", 0.5), rule("no 0", ">=", 0.0), rule("a 0", "<=", 0.25)]
    votes = net_votes(space, pool, rows)
    # thresholds on the 1-99 training range: x >= 50, x >= 1 and x <= 25.5
    assert votes[0] == -1     # only x <= 25.5 fires: one vote for "a 0"
    assert votes[10] == 0     # x >= 1 fires (+1), x <= 25.5 fires (-1): they cancel
    assert votes[40] == 1     # only x >= 1 fires
    assert votes[60] == 2     # x >= 1 and x >= 50 fire


def test_level_scores_pool_both_directions_within_a_level():
    votes = [3, 3, -3, 1, 0]
    ys = [1, 0, 0, 1, 1]
    s = level_scores(votes, ys, strong=3)
    assert s["strong"]["calls"] == 3 and s["strong"]["hits"] == 2
    assert s["strong"]["expected_rate"] == pytest.approx((2 * BASE_RATE + (1 - BASE_RATE)) / 3)
    assert s["weak"]["calls"] == 1 and s["weak"]["hits"] == 1


def test_pool_levels_adds_up_windows():
    a = level_scores([3, 3], [1, 1], strong=3)["strong"]
    b = level_scores([3], [0], strong=3)["strong"]
    p = pool_levels([a, b])
    assert p["calls"] == 3 and p["hits"] == 2 and p["expected_rate"] == pytest.approx(BASE_RATE)
    again = pool_levels([p, a])  # pooled results can be pooled again
    assert again["calls"] == 5 and again["hits"] == 4


def test_stacked_signals_find_a_planted_edge():
    result = run_combined(planted_samples(), seed=1, population_size=30, max_generations=20)
    strong = result["levels"]["strong"]
    assert len(result["pool"]) == 10
    assert strong["calls"] > 0 and strong["hit_rate"] > 0.4 and strong["z"] > 2


def test_streaks_score_the_strong_go_after_a_run():
    # strong GOs (all betting "no 0") in order: right, right, right, wrong, wrong, right
    votes = [3, 3, 1, 3, 0, 3, 3, 3]   # the weak GO (1) and HOLD (0) are skipped
    ys = [1, 1, 0, 1, 1, 0, 0, 1]
    s = streak_scores(votes, ys, k=2, strong=3)
    # after 2 right: the 3rd (right) and 4th (wrong); after 2 wrong: the 6th (right)
    assert s["after_right"]["calls"] == 2 and s["after_right"]["hits"] == 1
    assert s["after_wrong"]["calls"] == 1 and s["after_wrong"]["hits"] == 1
    assert s["after_right"]["expected_rate"] == pytest.approx(BASE_RATE)


def test_streaks_need_k_earlier_strong_gos():
    s = streak_scores([3, -3], [1, 0], k=2, strong=3)
    assert s["after_right"]["calls"] == 0 and s["after_wrong"]["calls"] == 0


def test_streak_calls_name_the_batches_and_local_chance():
    votes = [3, 3, 1, 3, 0, 3, 3, 3]
    ys = [1, 1, 0, 1, 1, 0, 0, 1]
    c = streak_calls(votes, ys, ids=list("abcdefgh"), k=2, strong=3)
    assert [x["batch_id"] for x in c["after_right"]] == ["d", "f"]
    assert [x["batch_id"] for x in c["after_wrong"]] == ["h"]
    # batch h: the other 7 batches have 4 with no 0
    assert c["after_wrong"][0]["local_chance"] == pytest.approx(4 / 7)


def test_distinct_calls_count_each_batch_once():
    one = {"batch_id": 7, "bet": "a 0", "right": True, "local_chance": 0.8}
    other = {"batch_id": 7, "bet": "no 0", "right": False, "local_chance": 0.2}
    calls, conflicts = distinct_calls([[one], [one], [one, other]])
    assert len(calls) == 2 and conflicts == 1
