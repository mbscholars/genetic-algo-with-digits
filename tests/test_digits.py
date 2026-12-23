from ga_digits.digits import format_quote, last_digit


def test_trailing_zero_is_restored():
    # The API sends 1234.50 as 1234.5; the displayed last digit is 0
    assert format_quote(1234.5, 2) == "1234.50"
    assert last_digit(1234.5, 2) == 0


def test_whole_number_gets_two_zeros():
    assert format_quote(1234, 2) == "1234.00"
    assert last_digit(1234.0, 2) == 0


def test_normal_quote_keeps_its_digit():
    assert last_digit(1234.56, 2) == 6
    assert last_digit(987.01, 2) == 1


def test_float_noise_does_not_change_digit():
    assert last_digit(0.1 + 0.2, 2) == 0  # 0.30000000000000004 -> "0.30"
