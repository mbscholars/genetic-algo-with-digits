"""Draw the Over 5 (after 5 losses) results as SVG charts for docs/OVER5_RULE.md.

    python docs/figures/make_over5_figures.py      # from the project folder, after a fetch

Reads every snapshot in data/raw, replays the rule at $1 flat and the confirmed 2.38x payout
(the same counting as ga_digits.over5), and writes over5_run5_hourly.svg and over5_run5_daily.svg
next to this file. Standard library only. Prints the daily table in Markdown.
"""
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ga_digits.config import RAW_DIR  # noqa: E402
from ga_digits.raw import load_ticks, split_stretches  # noqa: E402

PAYOUT, RUN, LOCK_EPOCH = 2.38, 5, 1798016398
UP, DOWN, INK, MUTED, GRID, BASE = "#257de0", "#ec4647", "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc)


def replay():
    """Hours that have ticks, in order: {"19 Dec 10": [trades, wins]}; plus the first and last tick."""
    rows, _ = load_ticks(RAW_DIR)
    hours = OrderedDict()
    for r in rows:
        hours.setdefault(utc(r[0]).strftime("%d %b %H"), [0, 0])
    for stretch in split_stretches(rows):
        collected = [(b[0], b[2]) for a, b in zip(stretch, stretch[1:]) if a[2] == 4]
        for i in range(RUN, len(collected)):
            if all(d <= 5 for _, d in collected[i - RUN:i]):
                h = hours[utc(collected[i][0]).strftime("%d %b %H")]
                h[0] += 1
                h[1] += collected[i][1] > 5
    return hours, rows[0][0], rows[-1][0]


def money(n, w):
    return w * (PAYOUT - 1) - (n - w)


def svg(width, height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="sans-serif" font-size="12">\n'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n{body}</svg>\n')


def axis(x0, x1, y_of, lo, hi, step, fmt):
    out = []
    v = lo
    while v <= hi + 1e-9:
        y = y_of(v)
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{BASE if v == 0 else GRID}"/>')
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{MUTED}">{fmt(v)}</text>')
        v += step
    return out


def money_tick(v):
    return "$0" if v == 0 else ("-" if v < 0 else "+") + f"${abs(v):.0f}"


def sign(v):
    return ("-" if v < 0 else "+") + f"${abs(v):.2f}"


def hourly_svg(hours, last):
    keys = list(hours)
    pl = [money(*hours[k]) for k in keys]
    cum, s = [], 0.0
    for v in pl:
        s += v
        cum.append(s)
    W, L, R = 900, 60, 20
    bw = (W - L - R) / len(keys)
    out = [f'<text x="{L}" y="22" font-size="14" fill="{INK}">Over 5 after 5 losses, $1 a trade at 2.38x: profit per hour (UTC)</text>']
    top, bot = 40, 260
    y_of = lambda v: bot - (v + 12) / 24 * (bot - top)
    out += axis(L, W - R, y_of, -12, 12, 4, money_tick)
    lock_x = None
    for i, (k, v) in enumerate(zip(keys, pl)):
        x = L + i * bw
        y0, y1 = sorted((y_of(0), y_of(v)))
        out.append(f'<rect x="{x + 1:.1f}" y="{y0:.1f}" width="{max(bw - 2, 1):.1f}" height="{max(y1 - y0, 0.5):.1f}" '
                   f'fill="{UP if v >= 0 else DOWN}"><title>{k}:00 UTC, {hours[k][0]} trades, {sign(v)}</title></rect>')
        if k.endswith(" 00") or i == 0:
            out.append(f'<text x="{x:.1f}" y="{bot + 16}" fill="{MUTED}">{k[:6]}</text>')
        if lock_x is None and utc(LOCK_EPOCH).strftime("%d %b %H") == k:
            lock_x = x + bw
    top2, bot2 = 310, 470
    hi = max(10, (int(max(cum)) // 10 + 1) * 10)
    y2 = lambda v: bot2 - (v + 10) / (hi + 10) * (bot2 - top2)
    out.append(f'<text x="{L}" y="{top2 - 12}" font-size="14" fill="{INK}">Running total</text>')
    out += axis(L, W - R, y2, -10, hi, 10, lambda v: ("-" if v < 0 else "") + f"${abs(v):.0f}")
    pts = " ".join(f"{L + (i + 0.5) * bw:.1f},{y2(v):.1f}" for i, v in enumerate(cum))
    out.append(f'<polyline points="{pts}" fill="none" stroke="{UP}" stroke-width="2" stroke-linejoin="round"/>')
    out.append(f'<text x="{W - R - 30}" y="{y2(cum[-1]) + 4:.1f}" text-anchor="end" fill="{INK}">{sign(cum[-1])}</text>')
    if lock_x:
        for a, b in ((top, bot), (top2, bot2)):
            out.append(f'<line x1="{lock_x:.1f}" x2="{lock_x:.1f}" y1="{a}" y2="{b}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        out.append(f'<text x="{lock_x - 4:.1f}" y="{top + 12}" text-anchor="end" fill="{MUTED}">lock</text>')
    out.append(f'<text x="{L}" y="{bot2 + 28}" fill="{MUTED}">Blue: hour in profit. Red: hour in loss. Hours with no ticks (feed gaps) are left out. '
               f'Data to {utc(last):%d %b %H:%M} UTC.</text>')
    return svg(W, 510, "\n".join(out) + "\n")


def daily(hours):
    days = OrderedDict()
    for k, (n, w) in hours.items():
        d = days.setdefault(k[:6], [0, 0])
        d[0] += n
        d[1] += w
    return days


def daily_svg(days, last):
    keys = list(days)
    pl = [money(*days[k]) for k in keys]
    W, L, R, top, bot = 640, 60, 20, 40, 300
    bw = (W - L - R) / len(keys)
    y_of = lambda v: bot - (v + 15) / 45 * (bot - top)
    out = [f'<text x="{L}" y="22" font-size="14" fill="{INK}">Over 5 after 5 losses, $1 a trade at 2.38x: profit per day (UTC)</text>']
    out += axis(L, W - R, y_of, -15, 30, 5, money_tick)
    for i, (k, v) in enumerate(zip(keys, pl)):
        x = L + i * bw + bw / 2
        y0, y1 = sorted((y_of(0), y_of(v)))
        n, w = days[k]
        out.append(f'<rect x="{x - 12:.1f}" y="{y0:.1f}" width="24" height="{y1 - y0:.1f}" fill="{UP if v >= 0 else DOWN}"/>')
        out.append(f'<text x="{x:.1f}" y="{(y0 - 6) if v >= 0 else (y1 + 14):.1f}" text-anchor="middle" fill="{INK}">{sign(v)}</text>')
        out.append(f'<text x="{x:.1f}" y="{bot + 18}" text-anchor="middle" fill="{MUTED}">{k}</text>')
        out.append(f'<text x="{x:.1f}" y="{bot + 34}" text-anchor="middle" fill="{MUTED}">{w}/{n} won</text>')
    out.append(f'<text x="{L}" y="{bot + 58}" fill="{MUTED}">First day from the first tick; last day to {utc(last):%d %b %H:%M} UTC.</text>')
    return svg(W, bot + 72, "\n".join(out) + "\n")


def main():
    hours, first, last = replay()
    (HERE / "over5_run5_hourly.svg").write_text(hourly_svg(hours, last), encoding="utf-8")
    days = daily(hours)
    (HERE / "over5_run5_daily.svg").write_text(daily_svg(days, last), encoding="utf-8")
    print(f"Data {utc(first):%d %b %H:%M} to {utc(last):%d %b %H:%M} UTC\n")
    print("| Day (UTC) | Trades | Won | Win rate | Profit at $1 |\n| --- | --- | --- | --- | --- |")
    tn = tw = 0
    for k, (n, w) in days.items():
        tn, tw = tn + n, tw + w
        print(f"| {k} | {n} | {w} | {w / n:.1%} | {sign(money(n, w))} |")
    print(f"| **All** | **{tn:,}** | **{tw}** | **{tw / tn:.2%}** | **{sign(money(tn, tw))}** |")


if __name__ == "__main__":
    main()
