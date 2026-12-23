"""Raw tick snapshots: one write-once CSV per fetch in data/raw, merged into one tick stream.

Deriv's public endpoint keeps only about 24 hours of R_100 ticks, so the history is built from
snapshots fetched at least once a day. Raw data is immutable: a snapshot is never changed or
deleted after it is written, and the files in data/raw are kept in git.

Snapshots overlap in time. Merging joins them by epoch and checks two things:
- Ticks held by more than one snapshot must agree, or the merge stops with an error.
- Holes, where ticks are missing (the PC slept, or Deriv no longer had them), are found from the
  epochs, because a hole can also sit inside one snapshot. split_stretches cuts the stream at each
  hole; every later step treats a stretch on its own, so a 4 is never paired with a digit that did
  not follow it, and no batch or feature reaches across a hole.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

from .config import TICK_SECONDS
from .digits import format_quote, last_digit

SNAPSHOT_PREFIX = "r100_ticks_"
HEADER = ["epoch", "quote", "last_digit", "pip_size"]


def snapshot_name(last_epoch: int) -> str:
    """File name for a snapshot, from the UTC time of its newest tick, e.g. r100_ticks_20261220T104902Z.csv."""
    stamp = datetime.fromtimestamp(last_epoch, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{SNAPSHOT_PREFIX}{stamp}.csv"


def write_snapshot(rows, raw_dir: Path) -> Path:
    """Write [(epoch, price, pip_size)], oldest first, as a new snapshot. Never overwrites a file."""
    if not rows:
        raise ValueError("no ticks to save")
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / snapshot_name(rows[-1][0])
    with path.open("x", newline="") as f:  # "x" fails if the file exists: raw data is write-once
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for epoch, price, pip_size in rows:
            writer.writerow([epoch, format_quote(price, pip_size), last_digit(price, pip_size), pip_size])
    return path


def read_snapshot(path: Path):
    """Return [(epoch, quote, last_digit, pip_size)] from a snapshot, in file order."""
    with path.open(newline="") as f:
        return [(int(r["epoch"]), r["quote"], int(r["last_digit"]), int(r["pip_size"]))
                for r in csv.DictReader(f)]


def list_snapshots(raw_dir: Path):
    """Snapshot paths in data/raw, sorted by name (which is by time of the newest tick)."""
    return sorted(raw_dir.glob(f"{SNAPSHOT_PREFIX}*.csv"))


def merge_snapshots(snapshots):
    """Merge [(name, rows)] into one stream. Returns (rows, names), oldest first.

    rows are (epoch, quote, last_digit, pip_size). The stream may contain holes: see
    split_stretches. Raises ValueError if two snapshots disagree about the same tick.
    """
    ticks, source, names = {}, {}, []
    for name, rows in sorted((s for s in snapshots if s[1]), key=lambda s: s[1][0][0]):
        names.append(name)
        for row in rows:
            epoch, quote = row[0], row[1]
            if epoch in ticks and ticks[epoch][1] != quote:
                raise ValueError(f"snapshots disagree at epoch {epoch}: {source[epoch]} has "
                                 f"{ticks[epoch][1]}, {name} has {quote}")
            if epoch not in ticks:
                ticks[epoch], source[epoch] = row, name
    return [ticks[epoch] for epoch in sorted(ticks)], names


def split_stretches(rows):
    """Cut rows (each starting with an epoch, oldest first) wherever ticks are missing."""
    stretches = []
    for row in rows:
        if not stretches or row[0] - stretches[-1][-1][0] > TICK_SECONDS:
            stretches.append([])
        stretches[-1].append(row)
    return stretches


def load_ticks(raw_dir: Path):
    """Read and merge every snapshot in raw_dir. Returns (rows, names)."""
    paths = list_snapshots(raw_dir)
    if not paths:
        raise FileNotFoundError(f"no {SNAPSHOT_PREFIX}*.csv files in {raw_dir}; run python -m ga_digits.fetch")
    return merge_snapshots([(p.name, read_snapshot(p)) for p in paths])


def write_stream(rows, path: Path) -> None:
    """Write the merged stream (a derived file, rebuilt on every run) to data/processed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
