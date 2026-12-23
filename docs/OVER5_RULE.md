# The Over 5 leads: the rule in detail

*Written 2026-12-23. Part of the GA digit prediction project; the project record is [EXPERIMENT.md](EXPERIMENT.md).*

Two locked tests (`data/lead_over5.json`, `data/lead_over5_run5.json`) share one rule and differ
only in how many losses come first. This file states the rule exactly, as the code
(`ga_digits/over5.py`) applies it. It describes a research lead, not a proven edge: see
"Where it stands" below.

## Definitions

- Tick: one R_100 price, every 2 seconds. Its last digit is taken after padding the price to
  2 decimals (1234.5 is 1234.50, last digit 0).
- Collected digit: the last digit of the tick right after a tick whose last digit is 4. A
  collected 4 is itself a 4, so the tick after it is collected too.
- Loss (for Over 5): a collected digit of 0, 1, 2, 3, 4 or 5. Win: 6, 7, 8 or 9 (4 of 10 digits,
  40% if digits are random).
- Stretch: an unbroken run of ticks, 2 seconds apart. Where ticks are missing the stretch ends and
  the count of losses starts again from zero.

## Trigger

Keep the collected digits in order. When the last k collected digits are all losses
(k = 3 for the first lock, k = 5 for the second), a trade is due on the next collected digit. A
longer run of losses triggers again at every step: 8 losses in a row with k = 5 give trades on
the 6th, 7th and 8th (all lost) and on the 9th.

## Trade

At the tick whose digit is 4 (the next collected digit will be the tick after it), buy
one 1-tick DIGITOVER contract with barrier 5 at a flat stake. It settles on the next tick, so it
wins exactly when the next collected digit is 6 to 9. In the demo logs all 80 contracts bought at
a 4 settled on the tick 2 seconds later, and Deriv's result matched the digit every time. The buy
must reach Deriv within those 2 seconds; a late buy settles on a later digit, which is a plain
40% bet.

## Example

Collected digits in order, 20 Dec, 12:52 UTC:
`5 2 1 9 3 8 7 | 3 3 3 0 0 2 3 3 5 0 1 3 5 4 0 4 5 5`. After the 7, the first three 3s make k = 3;
from then on every collected digit is a trade, and all 15 lost because no 6 to 9 came. With k = 5
the trades start two digits later. One long run of low digits gives a burst of losses in a row.

## Money

Deriv pays 2.38 for 1 on Over 5 (confirmed on the demo account on 23 Dec; the first
lock assumed 2.45). Profit per 1 staked = win rate x 2.38 - 1, so break-even is 42.02% wins:
- 40% (random digits): -4.8 cents per 1
- 42.2% (k = 3 before its lock): +0.5 cents per 1
- 44.0% (k = 5 on all data to 23 Dec 08:59): +4.7 cents per 1

## How often

About 1 collected digit per 10 ticks, about 4,300 a day. k = 3 triggers on about
21.6% of them (0.6 cubed), about 930 trades a day; k = 5 on about 7.8%, about 300 a day.

## Risk

Even at 44% a trade loses 56% of the time. On the data so far the longest losing run was
15 (k = 3) and 13 (k = 5); runs of 7 or more came about once per 100 trades. At $1 flat from $100,
k = 5 dipped to $92.76 at worst; at $5 flat (5% a trade) it dipped to $63.80, and k = 3 at $5 lost
the $100 on the first day. Doubling after losses fails: 15 losses at 2.38x would need about
$3,000 to win back $1. Daily targets and stop losses change when trading stops, not the edge.

## Why it could be real, and why it may not be
- For: k = 5 held on data the search never saw (44.1% on the older 60%, 45.0% on the newer
  40%), and a grid over 40 contracts and about 2,400 conditions picked it out on its own as the
  only clear repeat. The first new trades after each lock were above 46% (68 and 15 trades on
  23 Dec 09:36: far too few to count).
- Against: it was found by searching many conditions; on random digits such a search finds a
  rule as good about 1 time in 6 (k = 3). No mechanism is known: Deriv's collected digits behave
  like a fair random source apart from slightly rarer repeats, which explain only about 0.3 points.
  The day-by-day rates swing from 40.8% to 48.8%, as chance does on a few hundred trades.

## Results so far (paper replay, k = 5)

Every trigger at $1 flat and the confirmed 2.38x payout, from the first tick we have (19 Dec 10:44
UTC) to 23 Dec 11:04 UTC. Most of these trades are on the data the rule was found on; only those
after the lock (dashed line, 23 Dec 08:59 UTC) are new. Rebuild the charts and the table after a
fetch with `python docs/figures/make_over5_figures.py`.

| Day (UTC) | Trades | Won | Win rate | Profit at $1 |
| --- | --- | --- | --- | --- |
| 19 Dec (from 10:44) | 167 | 78 | 46.7% | +$18.64 |
| 20 Dec | 311 | 127 | 40.8% | -$8.74 |
| 21 Dec (feed gaps 01:00-06:59, 09:00-09:59) | 174 | 82 | 47.1% | +$21.16 |
| 22 Dec | 326 | 139 | 42.6% | +$4.82 |
| 23 Dec (to 11:04) | 127 | 61 | 48.0% | +$18.18 |
| **All** | **1,105** | **487** | **44.07%** | **+$54.06** |

![Profit per day](figures/over5_run5_daily.svg)

![Profit per hour and running total](figures/over5_run5_hourly.svg)

By hour: 53 hours up, 37 down; the worst hour -$8.86 (20 Dec 12:00), the best +$10.42 (21 Dec
16:00). The running total was below zero only in the first two hours; its deepest fall was about
-$21 over 20 Dec 12:00-16:59, which held the 13-loss streak. From $100 at $1 the balance never went
below $92.76.

Staking checked on the same data (paper, from $100):
- Doubling the stake for a whole hour after a losing hour: ruined on 21 Dec (tripling too).
- Doubling after a losing hour but stopping that hour once its loss is won back: $228 to $259 here,
  but ruined in 72% to 81% of runs on random digits. Flat $1 ended at $154 to $158.

## Where it stands

Each lock counts only trades after it was written and gives its verdicts
once: k = 5 "real" (above 40%) at 800 trades and "profitable" (above 42.02%) at 2,500; k = 3 "real"
at 3,100 and "profitable" against 40.82% at 7,700 (that mark assumed 2.45x; judge profit against
42.02%). Until a verdict, any profit shown is progress only. Research only: no live or real-money use.
