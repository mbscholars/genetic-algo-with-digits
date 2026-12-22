from ga_digits.filter import barrier_filter, batch_label, chi_square_uniform, dataset1, make_batches


def test_design_example():
    # From the design doc: ticks 7 4 2 9 4 4 0 3 4 8 give stored digits 2, 4, 0, 8
    ticks = [7, 4, 2, 9, 4, 4, 0, 3, 4, 8]
    assert [ticks[i] for i in barrier_filter(ticks)] == [2, 4, 0, 8]


def test_chained_fours_are_all_stored():
    ticks = [4, 4, 4, 5]
    assert [ticks[i] for i in barrier_filter(ticks)] == [4, 4, 5]


def test_trailing_four_stores_nothing():
    assert barrier_filter([1, 2, 4]) == []


def test_batches_are_full_and_leftover_dropped():
    batches, leftover = make_batches(list(range(10)) * 4, size=15)
    assert len(batches) == 2 and all(len(b) == 15 for b in batches)
    assert leftover == 10


def test_label_is_zero_when_zero_present():
    assert batch_label([1, 0, 3]) == 0
    assert batch_label([1, 2, 3]) == 1


def test_chi_square_is_zero_for_perfectly_uniform():
    assert chi_square_uniform(list(range(10)) * 5) == 0


def test_nothing_reaches_across_a_hole():
    # 16 fours in a row store 15 digits: one full batch per stretch
    def stretch(start, digits):
        return [(start + 2 * i, "", d, 2) for i, d in enumerate(digits)]
    first, second = stretch(0, [4] * 16 + [1, 4]), stretch(9000, [0] + [4] * 16)
    stored, batches, spans, leftover = dataset1([first, second])
    assert len(batches) == 2 and all(0 not in b for b in batches)   # the 0 after the hole is not stored
    assert spans == [(2, 30), (9004, 9032)] and leftover == 1
    assert stored[-1] == (1, 14, 18 + 16, 9032, 4)
