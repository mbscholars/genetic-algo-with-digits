# Project handoff: GA digit prediction

Research project by Sunday Mba (MSc AI & Robotics). Question: can an evolutionary algorithm
predict whether digit 0 appears in the next 15-digit batch of the Deriv Volatility 100 (R_100)
tick stream, using only the digit that follows each 4? The project record is `docs/EXPERIMENT.md`:
the experiment design, the implementation log and all findings. It started as a copy of the
design doc (https://claude.ai/artifact/Sr6QdZ4pk5FfzCwYdHwkGX); the repo copy is now the one to update.

## Working rules
- Each stage lives on its own branch, branched from the previous stage. Do not merge into main
  unless Sunday asks.
- Every commit is small and clearly written: `type(scope): summary`, then a short body saying
  what and why (types used: chore, feat, test, docs).
- Python 3.10+, standard library plus `websockets` and `pytest`. Run `python -m pytest` before
  every commit.
- Raw data is immutable: every fetch writes a new snapshot in `data/raw` and never changes or deletes
  an older one. `data/raw` is kept in git; `data/processed` stays out (it is rebuilt from raw).
- This is research. No live trading and no real-money use of any rule. The only trading code is
  `ga_digits/demo_trade.py`, which works on a Deriv demo (virtual money) account only and refuses any other.
- Keep `docs/EXPERIMENT.md` up to date on every stage branch: add each commit to the
  implementation log, update the stage table, and record every run in Findings (newest first).

## Experiment facts
- Last digit: Deriv sends prices as JSON numbers, so 1234.50 arrives as 1234.5. Always pad to
  the pip size (2 for R_100) before taking the last digit, or 0 never appears.
- Dataset 1: every 4 is a barrier; the very next digit is stored (a stored 4 is also a barrier).
  Stored digits are cut into 15-digit batches in arrival order. FILO view = file read bottom-up.
- Label: y = 0 if the batch contains a 0, y = 1 if it does not. If digits are random,
  P(y = 1) = 0.9^15 ≈ 0.2059.
- Fitness: log-loss skill = 1 - (rule's mean log-loss / base-rate log-loss), minus 0.001 per
  active condition. Base-rate log-loss on random data ≈ 0.508 nats. Clip p to [0.01, 0.99].
  Track Brier skill score and ECE alongside; they are not used for selection.
- Every feature uses only data before the target batch's first stored digit.

## Stages
| Stage | Branch | Status |
| --- | --- | --- |
| 1 Data input and filtering | `stage-1-data-input` | Built and tested. First real fetch run on Sunday's PC (2026-12-20): Deriv's public endpoint keeps only about 24 hours, so 43,326 ticks, not 300,000. Run `python -m ga_digits.fetch` at least once every 24 hours (about 7 days to 300,000 ticks); each run adds a snapshot to `data/raw` |
| 2 Features | `stage-2-features` | Built and tested (32 tests). Latest real run: 289 samples (58 test rows) from 2 snapshots, too few for stage 3 |
| 3 Genetic algorithm | `stage-3-ga` | Built and tested (122 tests): experiments A, B, C (GO/HOLD), D (combined vote) and E (rules that take turns), plus `--walk-forward`. Run `python -m ga_digits.ga` after samples. On 739 samples (2026-12-22): no edge confirmed; one lead, 0s follow 0s (see Findings) |

## Open decisions from stage 2
Look-alike features on test data (correlation > 0.9): `gap_last0` ~ `dry_streak` (0.92);
`ema_spread` ~ `ema_zero_a3` (0.94) and `ema_zero_a5` (0.95). Suggested: keep `gap_last0`,
drop `dry_streak`; keep `ema_spread`, limit running-score speeds to 0.05, 0.1, 0.2.
First real data (279 samples, 2026-12-20) shows the same pairs, stronger: `gap_last0` ~ `dry_streak`
(0.93); `ema_spread` ~ `ema_zero_a2` (0.92), `ema_zero_a3` (0.98), `ema_zero_a5` (0.97); and a new
pair, `zero_rate_k3` ~ `zero_rate_k4` (0.91). Decided by Sunday (2026-12-20): the GA keeps all 17 features, look-alikes included.

## Stage 3 plan (from the design doc)
- Experiment A: genome = [feature, parameter, operator (<= or >=), threshold, p_true, p_false].
- Experiment B: 3 condition slots, each [switch on/off, feature, parameter, operator, threshold],
  plus combine (AND/OR), p_true, p_false. If all switches go off, turn one back on at random.
- Experiment C (added at Sunday's request, 2026-12-20): GO/HOLD. Same 3 slots plus a direction
  gene ("no 0" or "a 0"); GO when the conditions hold, else HOLD. Fitness = z-score of the GO
  hit rate against chance, minus 0.1 per active condition; GO on at least 20% of training rows.
  Sunday's view: edges are short-lived, so also run it walk-forward (breed 120 samples, pick on
  40, judge on the next 40, slide by 40). Feature `zero_streak` (batches with a 0 in a row,
  0 or 1 break allowed) added for Sunday's idea that 0s run across batches.
- Sunday's goal (2026-12-20): not a rule that is always right, but signals, however weak, that
  differ from random in either direction or are consistent, and can be combined. C is judged
  two-sided (|z| against random) with a consistency score across walk-forward windows.
- Experiment D (`--combine`): pool of 10 C rules voting +1 (no 0) / -1 (a 0); net vote 3+ strong
  GO, 1-2 weak GO, 0 HOLD. First runs: strong GO fired on about 80% of batches, so pool rules
  now must GO on 20% to 40% of training rows. Back-to-back check (Sunday's idea): score the strong
  GO after 2 strong GOs all right / all wrong. Lead to recheck with more data: after 2 misses the
  next strong GO was right more often than chance (both modes), but on few, overlapping calls.
  Counting each batch once: 16 batches 56% vs 47% (fixed split, fades); 10 batches 9 right vs 53%
  (walk-forward, holds). Found and rechecked on the same data: confirm only on new batches.
  First test on new batches (296 to 324, `--test-after 295`): 9 batches, 4 right vs 39% chance.
  Did not repeat. Rerun `--test-after 295` (or a later id) after each fetch.
- Experiment E (`--regime`, Sunday's regime view from manual trading: approaches take turns; watch
  and spot the handover): library of up to 20 rules bred once on the first 160 batches, all
  paper-traded after; record of last 20 calls, on at z >= 1 (follow), reversed at z <= -1 (bet
  against). First run: following the rule in charge did not beat chance (each batch once: 54.8%
  vs 54.8%; new batches 50% vs 50%); a hint of the opposite (hot rules cool) tied to one stretch.
- Watchlist (`python -m ga_digits.watchlist`, Sunday's request): 10 genomes frozen 2026-12-20 14:35
  UTC in `data/watchlist.json` (in git, never edit or overwrite; freeze a new file for other
  rules). Scored only on batches starting after 14:04 UTC, by precision vs chance and vs always
  making the same bet. Run it after every fetch and record the result in Findings.
- Live monitor (`python -m ga_digits.live`, Sunday's request): calls each batch at the 4 that
  opens it, logs calls before results in `data/live/session_*.csv` (append-only, one per
  session), `--report` totals them. Needs a ping every 25 s or Deriv drops the feed. Research only.
- Locked lead (`python -m ga_digits.lead`, locked 2026-12-22 at Sunday's request in
  `data/lead_zeros.json`, never edit): judged once, on the first 450 batches after 12:16:42 UTC that
  day. No verdict before that; record it in Findings when it comes. A batch has a 0 more often when
  `zero_rate_k4` >= 0.105 (86.6% vs 76.6% on 739 samples). Even if real, 0s are 10.7% of digits
  there and DIGITMATCH 0 needs 14.0% (it pays 7.15x).
- Locked Over 5 lead (`python -m ga_digits.over5`, locked 2026-12-23 at Sunday's request in
  `data/lead_over5.json`, never edit): after 3 collected digits in a row of 0-5, DIGITOVER 5 (2.45x) wins
  more than 40% (42.2% before the lock, found by a search). Verdict "real" on the first 3,100 trades after
  07:58:30 UTC that day, "profitable" (above 40.82%) on the first 7,700. Real payout is 2.38x (break-even 42.02%).
- Second Over 5 lock (`python -m ga_digits.over5 --lead data/lead_over5_run5.json`, locked 2026-12-23, never
  edit): the same trade after 5 losses in a row. "Real" (above 40%) on the first 800 trades after 08:59:58 UTC,
  "profitable" (above 42.02%) on the first 2,500.
- Locked Differs lead (`python -m ga_digits.differs`, locked 2026-12-23 at Sunday's request in
  `data/lead_differs.json`, never edit): the digit after a 4 repeats the previous collected digit less
  than 10% of the time (9.35% before the lock). Judged once, on the first 13,000 bets after 07:02:12 UTC
  that day (about 3 days; fetch every 24 h). Profit also needs repeats below 9.83% at payout 11.09 or
  8.00% at 10.87.
- Pause genomes (`python -m ga_digits.pause`, Sunday's request 2026-12-23): 10 even/odd genomes with a
  pause, bred on all data up to 23 Dec 06:13 UTC to avoid 7 right or 7 wrong in a row, frozen in
  `data/pause_genomes.json` (never edit). Judge them only on later digits. The same design bred to
  22 Dec 18:06 gave 1 in 125 on new digits (chance 1 in 128).
- Holes: the stream is cut wherever ticks are missing (`split_stretches`); batch numbers after a
  hole differ from those in older live logs, so join logs by epoch, not by batch number.
- Demo trader (`python -m ga_digits.demo_trade --pick random|switch|W5|lead|vote|lead+vote`, Sunday's request):
  DIGITMATCH 0 at every 4 of a batch whose seat says GO (lead = locked 0s rule, vote = net genome vote
  >= `--min-vote`); counts failed batches (no 0) in a row against chance; `--pick traderB` runs a frozen
  evolved trader from `data/trader_b.json` (never edit; B3 at $1 by default) in sessions of 100 chances; stake 0.40, x1.125 after an all-lost batch. Demo
  account only; `--pick over5` / `--pick under4` (with `--count`, `--stake`, default $1) just buys 1-tick
  contracts straight away to show the real payout (token from `DERIV_DEMO_TOKEN` in `.env`, kept out of git); Claude never handles the token or runs it.
- Threshold ranges per feature: derive from the training rows (e.g. 1st to 99th percentile).
- Population 100; up to 200 generations, stop after 30 with no validation improvement;
  tournament of 3; crossover 80% (uniform, gene by gene); mutation 10% per gene; elitism 2.
- Breed on train, pick the winner on validation, score once on test.
- 10 runs per experiment with different seeds, plus the same runs on known-random ticks
  (Python `secrets`) to get the noise floor. A result counts only if test skill beats the
  95th percentile of the null runs.
- Log every winning genome, its features, and train/validation/test skill, Brier skill, ECE.
