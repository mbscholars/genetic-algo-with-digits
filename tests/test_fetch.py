import pytest

from ga_digits.fetch import add_page, build_request, merge_ticks, parse_history, read_ticks, write_ticks


def test_build_request_pages_backwards():
    req = build_request("R_100", 5000, 1700000000, 3)
    assert req["ticks_history"] == "R_100" and req["end"] == 1700000000
    assert req["count"] == 5000 and req["style"] == "ticks" and req["req_id"] == 3


def test_parse_history_reads_prices_and_pip_size():
    message = {"history": {"times": [10, 12], "prices": [1234.5, 1234.56]}, "pip_size": 2}
    page, pip = parse_history(message)
    assert page == [(10, 1234.5), (12, 1234.56)] and pip == 2


def test_parse_history_raises_on_api_error():
    with pytest.raises(RuntimeError, match="RateLimit"):
        parse_history({"error": {"code": "RateLimit", "message": "slow down"}})


def test_add_page_counts_only_new_ticks():
    ticks = {}
    assert add_page(ticks, [(10, 1234.5), (12, 1234.56)], 2) == 2
    # Past the history limit Deriv repeats ticks already held: nothing new, so the fetch stops.
    assert add_page(ticks, [(10, 1234.5), (12, 1234.56)], 2) == 0
    assert ticks == {10: (1234.5, 2), 12: (1234.56, 2)}


def test_merge_ticks_joins_overlapping_runs_by_epoch():
    saved = [(10, "1234.50", 2), (12, "1234.56", 2)]
    fetched = [(12, 9999.0, 2), (14, 1234.6, 2)]  # overlaps at epoch 12
    assert merge_ticks(saved, fetched) == [(10, "1234.50", 2), (12, "1234.56", 2), (14, 1234.6, 2)]


def test_merge_ticks_refuses_a_hole_in_the_stream():
    with pytest.raises(ValueError, match="hole"):
        merge_ticks([(10, "1234.50", 2)], [(7210, 1234.6, 2)])


def test_read_ticks_round_trips_write_ticks_with_trailing_zeros(tmp_path):
    path = tmp_path / "ticks.csv"
    write_ticks([(10, 1234.5, 2), (12, 1234.56, 2)], path)
    rows = read_ticks(path)
    assert rows == [(10, "1234.50", 2), (12, "1234.56", 2)]
    write_ticks(rows, path)  # rewriting what was read keeps the padded quote and its 0
    assert read_ticks(path) == rows
