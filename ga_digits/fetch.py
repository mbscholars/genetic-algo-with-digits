"""Fetch Volatility 100 (R_100) tick history from Deriv and store every tick with its true last digit.

Run from the project root, at least once a day:

    python -m ga_digits.fetch --count 300000

Each run saves a new write-once snapshot in data/raw, named after its newest tick, and never
changes an older one. Deriv's public endpoint keeps only about 24 hours of ticks, so run this at
least once a day; filter merges all snapshots into one stream.

Deriv returns at most 5,000 ticks per request, so the fetcher walks backwards in time,
page by page, until it has the requested number of ticks. Output is written oldest first.
"""
import argparse
import asyncio
import json
from pathlib import Path

import websockets

from .config import (
    DEFAULT_PIP_SIZE,
    DERIV_WS_URL,
    HISTORY_PAGE_SIZE,
    RAW_DIR,
    SYMBOL,
)
from .raw import write_snapshot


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch R_100 tick history from Deriv.")
    parser.add_argument("--count", type=int, default=300_000, help="number of ticks to fetch")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder for raw snapshots")
    args = parser.parse_args()

    rows = asyncio.run(fetch_ticks(args.count))
    path = write_snapshot(rows, args.raw_dir)
    hours = (rows[-1][0] - rows[0][0]) / 3600
    print(f"Saved {len(rows):,} ticks ({hours:.1f} hours) to {path}")


if __name__ == "__main__":
    main()
