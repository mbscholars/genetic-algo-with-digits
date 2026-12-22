import json

import pytest

from ga_digits.lead import LEAD_JSON, chance_of_gap, judge, new_batches

DOC = {"feature": "zero_rate_k4", "threshold": 0.105, "batches_needed": 40, "pass_if_p_below": 0.05}


def rows(common, scarce):
    """Zero counts for batches after common and after scarce 0s."""
    return [({"zero_rate_k4": "0.116667"}, z) for z in common] + [({"zero_rate_k4": "0.1"}, z) for z in scarce]


def test_chance_of_gap_matches_a_hand_count():
    # 4 batches, 2 with a 0: both land in the common pair in 1 of 6 ways
    assert chance_of_gap(2, 2, 0, 2) == pytest.approx(1 / 6)
    assert chance_of_gap(0, 2, 2, 2) == pytest.approx(1.0)


def test_no_verdict_before_the_target():
    assert judge(DOC, rows([1] * 20, [0] * 19))["verdict"] is None


def test_passes_a_clear_gap_and_fails_no_gap():
    assert judge(DOC, rows([1] * 20, [0] * 20))["verdict"] == "passed"
    assert judge(DOC, rows([1, 0] * 10, [1, 0] * 10))["verdict"] == "failed"


def test_batches_after_the_target_cannot_change_the_verdict():
    first = rows([1, 0] * 10, [1, 0] * 10)
    assert judge(DOC, first + rows([3] * 500, [0] * 500)) == judge(DOC, first)


def test_only_batches_after_the_lock_count():
    samples = [{"batch_id": "2"}, {"batch_id": "1"}, {"batch_id": "0"}]
    batches = [{"batch_id": str(i), "start_epoch": str(100 * i), "zero_count": str(i)} for i in range(3)]
    assert [z for _, z in new_batches(samples, batches, 0)] == [1, 2]


def test_the_locked_file_has_not_been_edited():
    doc = json.loads(LEAD_JSON.read_text(encoding="utf-8"))
    assert (doc["feature"], doc["threshold"], doc["batches_needed"], doc["pass_if_p_below"]) == \
           ("zero_rate_k4", 0.105, 450, 0.05)
