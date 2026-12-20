"""Fetch Volatility 100 (R_100) tick history from Deriv and store every tick with its true last digit.

Run once from the project root to populate the experiment dataset:

    python -m ga_digits.fetch --count 300000

Deriv's public endpoint keeps only about 24 hours of ticks, so build a longer history by running
once a day with --append: each run fetches back to the newest saved tick and merges by epoch.

    python -m ga_digits.fetch --append

Deriv returns at most 5,000 ticks per request, so the fetcher walks backwards in time,
page by page, until it has the requested number of ticks. Output is written oldest first.
"""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

import websockets

from .config import (
    DEFAULT_PIP_SIZE,
    DERIV_WS_URL,
    HISTORY_PAGE_SIZE,
    RAW_TICKS_CSV,
    SYMBOL,
)
from .digits import format_quote, last_digit


def build_request(symbol: str, count: int, end, req_id: int) -> dict:
    """Build one ticks_history request ending at `end` ("latest" or an epoch)."""
    return {
        "ticks_history": symbol,
        "end": end,
        "count": count,
        "style": "ticks",
        "adjust_start_time": 1,
        "req_id": req_id,
    }


def parse_history(message: dict):
    """Return ([(epoch, price), ...], pip_size) from a ticks_history response."""
    if "error" in message:
        err = message["error"]
        raise RuntimeError(f"Deriv API error {err.get('code')}: {err.get('message')}")
    history = message["history"]
    pip_size = int(message.get("pip_size", DEFAULT_PIP_SIZE))
    page = [(int(t), p) for t, p in zip(history["times"], history["prices"])]
    return page, pip_size


def add_page(ticks: dict, page, pip_size: int) -> int:
    """Add a page of (epoch, price) to `ticks`; return how many epochs were new."""
    before = len(ticks)
    for epoch, price in page:
        ticks[epoch] = (price, pip_size)
    return len(ticks) - before


async def fetch_ticks(target: int, symbol: str = SYMBOL, page_size: int = HISTORY_PAGE_SIZE,
                      pause: float = 0.5, stop_at=None):
    """Fetch up to `target` most recent ticks. Returns [(epoch, price, pip_size)] oldest first.

    With `stop_at` (an epoch), stop as soon as the fetched ticks reach back to it.
    """
    ticks = {}
    end = "latest"
    req_id = 1
    async with websockets.connect(DERIV_WS_URL, ping_interval=20, max_size=2 ** 24) as ws:
        while len(ticks) < target:
            count = min(page_size, target - len(ticks))
            await ws.send(json.dumps(build_request(symbol, count, end, req_id)))
            while True:  # skip any message that is not the reply to this request
                message = json.loads(await ws.recv())
                if message.get("req_id") == req_id:
                    break
            page, pip_size = parse_history(message)
            if not page or add_page(ticks, page, pip_size) == 0:
                # The public endpoint keeps about 24 hours of ticks; past that it repeats the same page.
                print("No older ticks available; stopping early.")
                break
            oldest = min(epoch for epoch, _ in page)
            end = oldest - 1
            req_id += 1
            print(f"Fetched {len(ticks):,} / {target:,} ticks (oldest epoch {oldest})", flush=True)
            if stop_at is not None and oldest <= stop_at:
                break
            await asyncio.sleep(pause)
    return [(epoch, *ticks[epoch]) for epoch in sorted(ticks)]


def read_ticks(path: Path):
    """Read a ticks CSV written by write_ticks. Returns [(epoch, quote, pip_size)] in file order."""
    with path.open(newline="") as f:
        return [(int(r["epoch"]), r["quote"], int(r["pip_size"])) for r in csv.DictReader(f)]


def merge_ticks(existing, new):
    """Merge two tick lists by epoch, oldest first; saved ticks win over refetched ones.

    Raises ValueError if `new` starts after the newest saved tick: the stream would have a hole,
    and the barrier filter would pair a 4 with a digit that did not really follow it.
    """
    if existing and new:
        newest_saved = max(epoch for epoch, _, _ in existing)
        oldest_new = min(epoch for epoch, _, _ in new)
        if oldest_new > newest_saved:
            hours = (oldest_new - newest_saved) / 3600
            raise ValueError(
                f"the newest saved tick is {hours:.1f} hours older than the oldest tick Deriv returned, "
                "so appending would leave a hole in the stream")
    merged = {epoch: (price, pip) for epoch, price, pip in new}
    merged.update({epoch: (price, pip) for epoch, price, pip in existing})
    return [(epoch, *merged[epoch]) for epoch in sorted(merged)]


def write_ticks(rows, path: Path) -> None:
    """Write ticks to CSV with the displayed quote and its last digit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "quote", "last_digit", "pip_size"])
        for epoch, price, pip_size in rows:
            writer.writerow([epoch, format_quote(price, pip_size), last_digit(price, pip_size), pip_size])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch R_100 tick history from Deriv.")
    parser.add_argument("--count", type=int, default=300_000, help="number of ticks to fetch")
    parser.add_argument("--out", type=Path, default=RAW_TICKS_CSV, help="output CSV path")
    parser.add_argument("--append", action="store_true",
                        help="add new ticks to the existing output file instead of replacing it")
    args = parser.parse_args()

    existing = read_ticks(args.out) if args.append and args.out.exists() else []
    stop_at = max(epoch for epoch, _, _ in existing) if existing else None
    rows = asyncio.run(fetch_ticks(args.count, stop_at=stop_at))
    if existing:
        try:
            rows = merge_ticks(existing, rows)
        except ValueError as err:
            sys.exit(f"Not appending: {err}. Nothing was written. Fetch more often than every "
                     "24 hours, or start a new file without --append.")
        print(f"Added {len(rows) - len(existing):,} new ticks to {len(existing):,} saved ticks")
    write_ticks(rows, args.out)
    hours = (rows[-1][0] - rows[0][0]) / 3600 if rows else 0
    print(f"Saved {len(rows):,} ticks ({hours:.1f} hours) to {args.out}")


if __name__ == "__main__":
    main()
