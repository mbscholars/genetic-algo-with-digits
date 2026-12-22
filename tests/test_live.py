import csv
import random

from ga_digits.config import BATCH_SIZE
from ga_digits.filter import barrier_filter
from ga_digits.live import LOG_FIELDS, LiveMonitor, score_logs
from ga_digits.samples import build_samples

ALWAYS = {"name": "W1", "bet": "a 0", "combine": "AND", "reversed": False,
          "conditions": [{"column": "noise", "op": ">=", "threshold": -1.0}]}
NEVER = {"name": "W2", "bet": "no 0", "combine": "AND", "reversed": False,
         "conditions": [{"column": "noise", "op": ">=", "threshold": 2.0}]}


class Log:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(row)


def ticks(n, start_epoch=1000, seed=3):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        d = rng.randrange(10)
        out.append((start_epoch + 2 * i, f"{1000 + d / 100:.2f}", d, 2))
    return out


def run(n_history=3000, n_live=3000):
    stream = ticks(n_history + n_live)
    log = Log()
    monitor = LiveMonitor(stream[:n_history], [ALWAYS, NEVER], log, window=200, max_k=2)
    seen = {}
    original = monitor.features_for_next_batch

    def spy():
        row = original()
        if row is not None:
            seen[row["batch_id"]] = row
        return row

    monitor.features_for_next_batch = spy
    for epoch, quote, _, pip in stream[n_history:]:
        monitor.add_tick(epoch, quote, pip)
    return monitor, log, seen, stream


def test_live_features_match_the_study_pipeline():
    monitor, _, seen, stream = run()
    digits = [d for _, _, d, _ in stream]
    positions = barrier_filter(digits)
    full = {r["batch_id"]: r for r in build_samples(digits, positions, [digits[i] for i in positions],
                                                    window=200, max_k=2)}
    assert len(seen) > 10
    for batch_id, row in seen.items():
        if batch_id in full:
            expected = {k: v for k, v in full[batch_id].items() if k not in ("y", "split")}
            assert {k: v for k, v in row.items() if k not in ("y", "split")} == expected


def test_calls_come_before_results_and_get_scored():
    monitor, log, _, _ = run()
    order = {}
    for i, row in enumerate(log.rows):
        order.setdefault((row["kind"], row["trigger_epoch"]), i)
    calls = {e for k, e in order if k == "call"}
    results = {e for k, e in order if k == "result"}
    scored = calls & results
    assert scored and all(order[("call", e)] < order[("result", e)] for e in scored)
    assert monitor.tallies["W1"].calls == len(scored)   # W1 always says GO
    assert monitor.tallies["W2"].calls == 0             # W2 never does


def test_calls_are_made_on_the_4_before_a_batch_starts():
    monitor, log, _, _ = run()
    epochs = dict(zip(monitor.epochs, monitor.digits))
    for row in log.rows:
        if row["kind"] == "call":
            assert epochs[row["trigger_epoch"]] == 4


def test_filled_in_ticks_make_no_calls():
    stream = ticks(6000)
    log = Log()
    monitor = LiveMonitor(stream[:3000], [ALWAYS], log, window=200, max_k=2)
    for epoch, quote, _, pip in stream[3000:]:
        monitor.add_tick(epoch, quote, pip, live=False)
    assert not [r for r in log.rows if r["kind"] == "call"]
    assert [r for r in log.rows if r["kind"] == "result"]


def test_snapshots_overlap_the_previous_one_by_a_tick():
    stream = ticks(3010)
    monitor = LiveMonitor(stream[:3000], [], None, window=200, max_k=2)
    for epoch, quote, _, pip in stream[3000:3005]:
        monitor.add_tick(epoch, quote, pip)
    first = monitor.take_snapshot_rows()
    assert first[0][0] == stream[2999][0] and len(first) == 6
    for epoch, quote, _, pip in stream[3005:]:
        monitor.add_tick(epoch, quote, pip)
    second = monitor.take_snapshot_rows()
    assert second[0][0] == first[-1][0]


def test_score_logs_joins_calls_and_results(tmp_path):
    path = tmp_path / "session_x.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerow({"kind": "call", "trigger_epoch": 10, "genome": "W1", "decision": "GO", "bet": "a 0"})
        w.writerow({"kind": "call", "trigger_epoch": 20, "genome": "W1", "decision": "HOLD", "bet": "a 0"})
        w.writerow({"kind": "result", "trigger_epoch": 10, "y": 0})
        w.writerow({"kind": "result", "trigger_epoch": 20, "y": 1})
    scores, batches = score_logs([path])
    tally, always = scores["W1"]
    assert batches == 2 and tally.calls == 1 and tally.hits == 1 and always == 0.5


class FakeTerminal:
    def __init__(self, tty=True):
        self.text, self.tty = "", tty

    def isatty(self):
        return self.tty

    def write(self, text):
        self.text += text

    def flush(self):
        pass


def test_status_line_rewrites_itself_and_wipes_old_text():
    from ga_digits.live import StatusLine
    out = FakeTerminal()
    line = StatusLine(out)
    line.show("long text")
    line.show("short")
    assert out.text == "\rlong text\rshort    "
    line.clear()
    assert out.text.endswith("\r     \r") and "\n" not in out.text


def test_status_line_is_silent_when_output_is_a_file():
    from ga_digits.live import StatusLine
    out = FakeTerminal(tty=False)
    StatusLine(out).show("text")
    assert out.text == ""


def test_tick_text_shows_price_digit_and_batch_progress():
    from ga_digits.live import LiveMonitor, tick_text
    monitor = LiveMonitor([(0, "1.04", 4, 2)], [], None)
    monitor.add_tick(2, 1.5, 2)
    text = tick_text(monitor, 1.5, 2)
    assert "1.50  digit 0  batch 0: 1/15 [0]" in text and "next digit" not in text
    monitor.add_tick(4, 1.54, 2)
    assert tick_text(monitor, 1.54, 2).endswith("next digit is stored")


def test_a_gap_too_long_to_fill_adds_nothing():
    import asyncio
    import json

    import pytest

    from ga_digits.live import LiveMonitor, fill_gap

    class Feed:
        async def send(self, text):
            pass

        async def recv(self):   # Deriv answers a long gap with only its newest ticks
            return json.dumps({"req_id": 7, "msg_type": "history", "pip_size": 2,
                               "history": {"times": [9000, 9002], "prices": [1.0, 1.1]}})

    monitor = LiveMonitor([(0, "1.04", 4, 2)], [], None)
    with pytest.raises(LookupError):
        asyncio.run(fill_gap(Feed(), monitor, 1, 9002, 7, []))
    assert monitor.epochs == [0] and not monitor.unsaved
