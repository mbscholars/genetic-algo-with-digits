"""Raw tick snapshots: one write-once CSV per fetch in data/raw, merged into one tick stream.

Deriv's public endpoint keeps only about 24 hours of R_100 ticks, so the history is built from
snapshots fetched at least once a day. Raw data is immutable: a snapshot is never changed or
deleted after it is written, and the files in data/raw are kept in git.

Snapshots overlap in time. Merging joins them by epoch and checks two things:
- Ticks held by more than one snapshot must agree, or the merge stops with an error.
- The stream must have no hole. A snapshot that starts after everything before it ends would
  make the barrier filter pair a 4 with a digit that did not really follow it, so only the
  newest continuous stretch of snapshots is used and the older ones are reported as skipped.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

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
    """Merge [(name, rows)] into one stream. Returns (rows, used_names, skipped_names).

    rows are (epoch, quote, last_digit, pip_size), oldest first, from the newest continuous
    stretch of snapshots. Raises ValueError if two snapshots disagree about the same tick.
    """
    stretches = []  # each: [ticks by epoch, names, newest epoch]
    seen = {}       # epoch -> (quote, name), across all snapshots, to check agreement
    for name, rows in sorted((s for s in snapshots if s[1]), key=lambda s: s[1][0][0]):
        for epoch, quote, _, _ in rows:
            if epoch in seen and seen[epoch][0] != quote:
                raise ValueError(f"snapshots disagree at epoch {epoch}: {seen[epoch][1]} has "
                                 f"{seen[epoch][0]}, {name} has {quote}")
            seen.setdefault(epoch, (quote, name))
        first, last = rows[0][0], rows[-1][0]
        if not stretches or first > stretches[-1][2]:  # starts after the stretch ends: a hole
            stretches.append([{}, [], last])
        ticks, names, _ = stretches[-1]
        ticks.update({row[0]: row for row in rows})
        names.append(name)
        stretches[-1][2] = max(stretches[-1][2], last)
    if not stretches:
        return [], [], []
    ticks, used, _ = stretches[-1]
    skipped = [name for stretch in stretches[:-1] for name in stretch[1]]
    return [ticks[epoch] for epoch in sorted(ticks)], used, skipped


def load_ticks(raw_dir: Path):
    """Read and merge every snapshot in raw_dir. Returns (rows, used_names, skipped_names)."""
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
