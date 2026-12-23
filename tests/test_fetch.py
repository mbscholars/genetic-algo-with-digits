import pytest

from ga_digits.fetch import add_page, build_request, parse_history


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

