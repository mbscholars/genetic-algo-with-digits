from ga_digits.features import (
    dry_streak, zero_streak, ema_before_each_batch, four_runs, gaps_since_last_zero, prefix_counts,
    window_share, z_score, zero_rate_last_k,
)


def test_window_share_uses_prefix_counts():
    p = prefix_counts([0, 1, 0, 0, 5], 0)
    assert window_share(p, 0, 5) == 0.6
    assert window_share(p, 1, 3) == 0.5


def test_zero_rate_looks_only_at_past_batches():
    batches = [[0] * 15, [1] * 15, [0] * 15]
    assert zero_rate_last_k(batches, 2, 1) == 0.0   # only batch 1
    assert zero_rate_last_k(batches, 2, 2) == 0.5   # batches 0 and 1, not 2


def test_z_score_is_zero_at_ten_percent():
    assert z_score(0.1, 0.1, 1000) == 0
    assert round(z_score(0.08, 0.1, 1000), 2) == -2.11


def test_gap_resets_after_a_zero():
    assert gaps_since_last_zero([3, 0, 5, 6]) == [0, 1, 0, 1, 2]


def test_dry_streak_counts_back_until_a_zero():
    assert dry_streak([True, False, False], 3) == 2
    assert dry_streak([False, True], 2) == 0


def test_ema_rises_with_zeros_and_fades_without():
    e = ema_before_each_batch([True, False], 0.5, start=0.5)
    assert e == [0.5, 0.75, 0.375]


def test_four_runs_count_trailing_fours():
    assert four_runs([4, 4, 1, 4]) == [0, 1, 2, 0, 1]


def test_zero_streak_counts_batches_with_a_zero_in_a_row():
    has_zero = [True, True, False, True, True, True]
    assert zero_streak(has_zero, 6) == 3               # strict: stops at the batch without a 0
    assert zero_streak(has_zero, 6, breaks=1) == 5     # one break allowed: skips it, counts on
    assert zero_streak([True, False], 2) == 0          # last batch had no 0
    assert zero_streak([True, False], 2, breaks=1) == 1
