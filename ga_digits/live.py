"""Live monitor: the frozen watchlist genomes call each batch before it fills; precision is recorded.

Research only: it records calls and results, and never places a trade.

    python -m ga_digits.live                # run until Ctrl+C
    python -m ga_digits.live --minutes 30   # run for 30 minutes
    python -m ga_digits.live --report       # precision so far, from all logged sessions

How a call is made. A batch's first digit is the tick right after a 4. Its features use every
raw tick before that digit, so the earliest honest moment to call is when that 4 arrives, about
2 seconds before the batch starts. At that moment each genome says GO (with its bet) or HOLD,
and the call is written to the session log at once. When the batch's 15th digit arrives, the
result is written and every GO call is scored. Calls and results are joined by the epoch of the
4 that opened the batch, which is unique in time.

Start-up loads the saved history (data/raw) after topping it up with a fetch, so features
are the same as in the study from the first live batch. Live ticks are saved as new write-once
snapshots, each overlapping the previous by one tick so the normal pipeline merges them. If the
feed drops, missing ticks are filled from Deriv's history; batches whose call moment fell in a
gap get no call (a late call would not be a call made in advance).
"""
import argparse
import asyncio
import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from websockets.exceptions import ConnectionClosed

from .combine import call
from .config import BARRIER_DIGIT, BATCH_SIZE, DATA_DIR, DERIV_WS_URL, MAX_K, RAW_DIR, RAW_WINDOW, SYMBOL, TICK_SECONDS
from .digits import format_quote, last_digit
from .filter import barrier_filter, batch_label
from .samples import build_samples
from .scoring import BASE_RATE
from .watchlist import WATCHLIST_JSON, describe, fires

LIVE_DIR = DATA_DIR / "live"
SAVE_EVERY = 900          # live ticks per raw snapshot (about 30 minutes)
KEEP_ALIVE = 25           # seconds between pings; without them Deriv drops the feed after ~2 minutes
LOG_FIELDS = ["kind", "utc", "trigger_epoch", "batch_id", "genome", "decision", "bet", "y", "digits"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StatusLine:
    """One console line rewritten in place on every tick. Silent when output is not a terminal."""

    def __init__(self, out=None):
        self.out = out
        self.shown = 0                          # characters now on the line

    def show(self, text: str):
        out = self.out or sys.stdout
        if not out.isatty():
            return
        text = text[:shutil.get_terminal_size().columns - 1]   # a wrapped line cannot be rewritten
        out.write("\r" + text.ljust(self.shown))
        out.flush()
        self.shown = len(text)

    def clear(self):
        if self.shown:
            out = self.out or sys.stdout
            out.write("\r" + " " * self.shown + "\r")
            out.flush()
            self.shown = 0


STATUS = StatusLine()


def say(text: str = ""):
    """Print a normal line above the tick line."""
    STATUS.clear()
    print(text, flush=True)


def tick_text(monitor, price, pip_size: int) -> str:
    """The tick line: time, price, last digit, and how full the current batch is."""
    filled = len(monitor.stored) % BATCH_SIZE
    digit = monitor.digits[-1]
    text = (f"{monitor.clock(monitor.epochs[-1])}  {format_quote(price, pip_size)}  digit {digit}  "
            f"batch {len(monitor.stored) // BATCH_SIZE}: {filled}/{BATCH_SIZE}")
    if filled:
        text += " [" + "".join(map(str, monitor.stored[-filled:])) + "]"
    return text + ("  next digit is stored" if digit == BARRIER_DIGIT else "")


class Tally:
    """Running precision of one genome's GO calls, with chance and always-the-same-bet baselines."""

    def __init__(self):
        self.calls = self.hits = 0
        self.expected = 0.0

    def add(self, right: bool, chance: float):
        self.calls += 1
        self.hits += right
        self.expected += chance

    def line(self, always_rate: float) -> str:
        if not self.calls:
            return "no GO calls yet"
        chance = self.expected / self.calls
        return (f"{self.hits}/{self.calls} right = precision {self.hits / self.calls:.0%} | chance "
                f"{chance:.0%} | always-same-bet {always_rate:.0%}")


class LiveMonitor:
    """Keeps the tick stream, makes calls at the right moment and scores them. No network here."""

    def __init__(self, history, rules, log, window: int = RAW_WINDOW, max_k: int = MAX_K,
                 base: float = BASE_RATE):
        self.epochs = [int(r[0]) for r in history]
        self.digits = [int(r[2]) for r in history]
        positions = barrier_filter(self.digits)
        self.stored_ticks = positions
        self.stored = [self.digits[i] for i in positions]
        self.rules, self.log = rules, log
        self.window, self.max_k, self.base = window, max_k, base
        self.pending = {}                       # trigger epoch -> {genome: (decision, bet)}
        self.rows = {}                          # trigger epoch -> feature row the calls used
        self.tallies = defaultdict(Tally)
        self.batches = self.batches_with_zero = 0
        self.unsaved = []                       # live ticks not yet in a snapshot
        self.last_saved = tuple(history[-1][:2]) + (int(history[-1][3]),) if history else None

    # -- the stream ----------------------------------------------------------------------
    def add_tick(self, epoch: int, price, pip_size: int, live: bool = True):
        """Add one tick. Returns printable lines. live=False for ticks filled in after a gap."""
        if self.epochs and epoch <= self.epochs[-1]:
            return []
        digit = last_digit(price, pip_size)
        index = len(self.digits)
        self.epochs.append(epoch)
        self.digits.append(digit)
        self.unsaved.append((epoch, price, pip_size))
        lines = []
        if index > 0 and self.digits[index - 1] == BARRIER_DIGIT:
            self.stored.append(digit)
            self.stored_ticks.append(index)
            if len(self.stored) % BATCH_SIZE == 0:
                lines += self.finish_batch()
        if digit == BARRIER_DIGIT and len(self.stored) % BATCH_SIZE == 0:
            lines += self.make_calls(epoch) if live else [
                f"{self.clock(epoch)}  batch {len(self.stored) // BATCH_SIZE}: call moment fell in a "
                f"filled-in gap, no call"]
        return lines

    # -- calls and results ---------------------------------------------------------------
    def features_for_next_batch(self):
        """Features of the batch that starts with the next stored digit, from past ticks only."""
        n = len(self.digits)
        samples = build_samples(self.digits, self.stored_ticks + [n + k for k in range(BATCH_SIZE)],
                                self.stored + [1] * BATCH_SIZE, window=self.window, max_k=self.max_k)
        batch_id = len(self.stored) // BATCH_SIZE
        if not samples or samples[-1]["batch_id"] != batch_id:
            return None  # warm-up: not enough history for this batch's features
        return samples[-1]

    def make_calls(self, trigger_epoch: int):
        batch_id = len(self.stored) // BATCH_SIZE
        row = self.features_for_next_batch()
        if row is None:
            return []
        calls, words = {}, []
        for rule in self.rules:
            decision = "GO" if fires(rule, row) else "HOLD"
            calls[rule["name"]] = (decision, rule["bet"])
            self.write("call", trigger_epoch, batch_id, genome=rule["name"], decision=decision,
                       bet=rule["bet"])
            if decision == "GO":
                words.append(f"{rule['name']} GO {rule['bet']}")
        self.pending[trigger_epoch] = calls
        self.rows[trigger_epoch] = row
        return [f"{self.clock(trigger_epoch)}  calls for batch {batch_id}: "
                + (", ".join(words) if words else "all HOLD")]

    def finish_batch(self):
        batch_id = len(self.stored) // BATCH_SIZE - 1
        first = batch_id * BATCH_SIZE
        digits = self.stored[first:first + BATCH_SIZE]
        trigger_epoch = self.epochs[self.stored_ticks[first] - 1]
        y = batch_label(digits)
        self.write("result", trigger_epoch, batch_id, y=y, digits="".join(map(str, digits)))
        self.batches += 1
        self.batches_with_zero += 1 - y
        calls = self.pending.pop(trigger_epoch, None)
        self.rows.pop(trigger_epoch, None)
        if calls is None:
            return []
        marks = []
        for name, (decision, bet) in calls.items():
            if decision != "GO":
                continue
            right, chance = call(1 if bet == "no 0" else -1, y, self.base)
            self.tallies[name].add(right, chance)
            marks.append(f"{name} {'right' if right else 'wrong'}")
        outcome = "had a 0" if y == 0 else "no 0"
        lines = [f"{self.clock(self.epochs[-1])}  batch {batch_id} done: {outcome}"
                 + (" | " + ", ".join(marks) if marks else "")]
        return lines + self.summary()

    def always_rate(self, bet: str) -> float:
        if not self.batches:
            return float("nan")
        zero_share = self.batches_with_zero / self.batches
        return zero_share if bet == "a 0" else 1 - zero_share

    def summary(self):
        return [f"     {rule['name']:>3}: {self.tallies[rule['name']].line(self.always_rate(rule['bet']))}"
                for rule in self.rules if self.tallies[rule["name"]].calls]

    # -- output --------------------------------------------------------------------------
    def write(self, kind, trigger_epoch, batch_id, **fields):
        if self.log is not None:
            self.log.writerow({"kind": kind, "utc": utc_now(), "trigger_epoch": trigger_epoch,
                               "batch_id": batch_id, **fields})

    @staticmethod
    def clock(epoch: int) -> str:
        return datetime.fromtimestamp(epoch, timezone.utc).strftime("%H:%M:%S")

    def take_snapshot_rows(self):
        """Unsaved live ticks, led by the last saved tick so snapshots overlap and merge."""
        if not self.unsaved:
            return []
        rows = ([self.last_saved] if self.last_saved else []) + self.unsaved
        self.last_saved, self.unsaved = self.unsaved[-1], []
        return rows


def score_logs(paths, base: float = BASE_RATE):
    """Precision per genome over logged sessions: {genome: (Tally, always-same-bet rate)}."""
    tallies, bets = defaultdict(Tally), {}
    batches = zeros = 0
    for path in paths:
        calls, results = defaultdict(dict), {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["kind"] == "call":
                    calls[row["trigger_epoch"]][row["genome"]] = (row["decision"], row["bet"])
                    bets[row["genome"]] = row["bet"]
                elif row["kind"] == "result":
                    results[row["trigger_epoch"]] = int(row["y"])
        for epoch, y in results.items():
            batches += 1
            zeros += 1 - y
            for genome, (decision, bet) in calls.get(epoch, {}).items():
                if decision == "GO":
                    tallies[genome].add(*call(1 if bet == "no 0" else -1, y, base))
    share = zeros / batches if batches else float("nan")
    return {g: (tallies[g], share if bets[g] == "a 0" else 1 - share) for g in bets}, batches


def print_report(live_dir: Path = LIVE_DIR):
    paths = sorted(live_dir.glob("session_*.csv"))
    if not paths:
        print(f"No live sessions in {live_dir} yet.")
        return
    scores, batches = score_logs(paths)
    print(f"Live record: {len(paths)} session(s), {batches} finished batches\n")
    for genome in sorted(scores, key=lambda g: int(g[1:])):
        tally, always = scores[genome]
        print(f"  {genome:>3}: {tally.line(always)}")


# -- network -------------------------------------------------------------------------------
async def ask(ws, request: dict, req_id: int, backlog: list):
    """Send a request and wait for its reply, keeping any live ticks that arrive meanwhile."""
    await ws.send(json.dumps(request | {"req_id": req_id}))
    while True:
        message = json.loads(await ws.recv())
        if message.get("req_id") == req_id and message.get("msg_type") != "tick":
            if "error" in message:
                raise RuntimeError(message["error"].get("message"))
            return message
        backlog.append(message)  # ticks and any other replies are handled by the main loop


async def fill_gap(ws, monitor, start: int, end: int, req_id: int, backlog: list):
    """Fetch ticks from start to end (inclusive) and add them as filled-in (no calls)."""
    reply = await ask(ws, {"ticks_history": SYMBOL, "start": start, "end": end, "style": "ticks",
                           "count": 5000}, req_id, backlog)
    history, pip = reply["history"], int(reply.get("pip_size", 2))
    if history["times"] and int(history["times"][0]) > start + TICK_SECONDS:
        # Deriv sent only the newest part. Adding it would leave a hole in the stream, so stop:
        # the caller restarts from history, which fetches back to the last saved tick.
        raise LookupError("gap too long to fill in one request")
    lines = []
    for epoch, price in zip(history["times"], history["prices"]):
        lines += monitor.add_tick(int(epoch), price, pip, live=False)
    return lines, len(history["times"])


def load_history():
    """Top up the raw snapshots with a fetch, then load the ticks since the newest hole."""
    from .fetch import fetch_ticks
    from .raw import load_ticks, split_stretches, write_snapshot
    rows, _ = load_ticks(RAW_DIR)
    fresh = asyncio.run(fetch_ticks(50_000, stop_at=rows[-1][0])) if rows else []
    if fresh and fresh[-1][0] > rows[-1][0]:
        print(f"Topped up history: saved {write_snapshot(fresh, RAW_DIR).name}")
        rows, _ = load_ticks(RAW_DIR)
    stretches = split_stretches(rows)
    if len(stretches) > 1:
        print(f"The saved ticks have {len(stretches) - 1} hole(s); using the {len(stretches[-1]):,} "
              f"ticks since the newest one.")
    return stretches[-1]


def save_snapshot(monitor):
    from .raw import write_snapshot
    rows = monitor.take_snapshot_rows()
    if len(rows) > 1:
        say(f"Saved live ticks to {write_snapshot(rows, RAW_DIR).name}")


async def stream(monitor, stop_at: float):
    import websockets
    req_id = 1
    async with websockets.connect(DERIV_WS_URL, ping_interval=20, max_size=2 ** 24) as ws:
        backlog = []
        # the reply to a subscription is itself the first tick, so do not wait for a separate reply
        await ws.send(json.dumps({"ticks": SYMBOL, "subscribe": 1, "req_id": req_id}))
        say("Connected; listening to live ticks. Ctrl+C to stop.\n")
        last_ping = time.time()
        while time.time() < stop_at:
            if time.time() - last_ping > KEEP_ALIVE:
                await ws.send(json.dumps({"ping": 1}))
                last_ping = time.time()
            if backlog:
                message = backlog.pop(0)
            else:
                try:
                    message = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                except asyncio.TimeoutError:
                    raise ConnectionError("no ticks for 30 seconds")
            if "error" in message:
                raise RuntimeError(message["error"].get("message"))
            if message.get("msg_type") != "tick":
                continue
            tick = message["tick"]
            epoch, price, pip = int(tick["epoch"]), tick["quote"], int(tick.get("pip_size", 2))
            if monitor.epochs and epoch > monitor.epochs[-1] + 2:
                req_id += 1
                lines, n = await fill_gap(ws, monitor, monitor.epochs[-1] + 1, epoch - 1, req_id, backlog)
                if n >= 5000:
                    raise LookupError("gap too long to fill in one request")
                say(f"(filled a gap of {n} tick(s))")
                for line in lines:
                    say(line)
            for line in monitor.add_tick(epoch, price, pip):
                say(line)
            STATUS.show(tick_text(monitor, price, pip))
            if len(monitor.unsaved) >= SAVE_EVERY:
                save_snapshot(monitor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, help="stop after this many minutes")
    parser.add_argument("--report", action="store_true", help="precision so far from all sessions")
    parser.add_argument("--watchlist", type=Path, default=WATCHLIST_JSON)
    args = parser.parse_args()
    if args.report:
        print_report()
        return
    with open(args.watchlist, encoding="utf-8") as f:
        rules = json.load(f)["rules"]
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LIVE_DIR / f"session_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    stop_at = time.time() + args.minutes * 60 if args.minutes else float("inf")
    say(f"Watching {len(rules)} frozen genomes. Research only: calls are recorded, never traded.")
    for rule in rules:
        say(f"  {rule['name']}: {describe(rule)}")
    say(f"Session log: {log_path}\n")
    with open(log_path, "x", newline="") as f:
        log = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        log.writeheader()
        f.flush()

        class Flushing:  # every call and result reaches the disk at once
            def writerow(self, row):
                log.writerow(row)
                f.flush()

        monitor = None
        try:
            while time.time() < stop_at:
                if monitor is None:
                    monitor = LiveMonitor(load_history(), rules, Flushing())
                try:
                    asyncio.run(stream(monitor, stop_at))
                except (OSError, ConnectionError, RuntimeError, ConnectionClosed) as err:
                    if time.time() >= stop_at:
                        break
                    say(f"Connection problem ({err}); reconnecting in 5 seconds.")
                    time.sleep(5)
                except Exception as err:  # e.g. a gap too long to fill: start again from history
                    say(f"Restarting from saved history ({err}).")
                    save_snapshot(monitor)
                    monitor = None
                    time.sleep(5)
        except KeyboardInterrupt:
            say("\nStopping.")
        finally:
            if monitor is not None:
                save_snapshot(monitor)
    say()
    print_report()


if __name__ == "__main__":
    main()
