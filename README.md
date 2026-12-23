# GA digit prediction

Research project: can an evolutionary algorithm predict whether digit 0 appears in the next
15-digit batch of the Deriv Volatility 100 (R_100) tick stream, using only digits that follow a 4?

Each stage of the work lives on its own branch:

| Stage | Branch | What it does |
| --- | --- | --- |
| 1 | `stage-1-data-input` | Fetches R_100 tick history, extracts the true last digit, builds Dataset 1 |
| 2 | `stage-2-features` | Turns Dataset 1 into one row of features per prediction, with labels and splits |
| 3 | `stage-3-ga` | Evolves prediction rules and tests them against a known-random noise floor |

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
```

## Stage 1: data input and filtering

Run from the project root at least once every 24 hours (about 7 days for 300,000 ticks):

```
python -m ga_digits.fetch
python -m ga_digits.filter
git add data/raw
git commit -m "chore(data): add raw tick snapshot"
```

`fetch` pulls the most recent R_100 ticks from Deriv's public WebSocket API (pages of 5,000) and
saves them as a new snapshot, `data/raw/r100_ticks_<time of newest tick, UTC>.csv`: epoch,
displayed quote, last digit, pip size. The public endpoint keeps only about the last 24 hours
(about 43,000 ticks), so each snapshot covers about a day.

**Raw data is immutable.** A snapshot is opened in create-only mode, so it can never be
overwritten, and older snapshots are never changed or deleted. `data/raw` is kept in git, stored
byte for byte; `data/processed` is not, because it is rebuilt from the snapshots.

`filter` joins all snapshots by epoch into one stream, `data/processed/r100_ticks_merged.csv`.
Ticks held by two snapshots must agree, or it stops. If more than about 24 hours pass between
fetches, Deriv no longer holds the ticks in between, so the stream has a hole. `filter` lists each
hole and cuts the stream there: storing, batching and features start fresh after it, so a 4 is never
paired with a digit that did not follow it. The data on both sides is used.

**Why 0 seemed missing:** Deriv sends prices as JSON numbers, so 1234.50 arrives as 1234.5 and the
trailing 0 is dropped. Every price is padded back to the symbol's pip size (2 decimals for R_100)
before the last digit is taken, which restores the 0s. Expect 0 to be about 10% of last digits.

`filter` builds Dataset 1:

- the digit straight after every 4 is stored; a stored 4 also triggers the next digit
- stored digits are cut into 15-digit batches in arrival order; leftover digits are dropped
- each batch gets y = 0 if it contains a 0, y = 1 if not

It writes `data/processed/dataset1_stored_digits.csv` and `data/processed/dataset1_batches.csv`
and prints the share of each digit with a chi-square uniformity check (above 16.92 means the
digits are not equally common at the 5% level).

Files keep arrival order, oldest first. The FILO stack view is the file read from the bottom up.

Live data for testing comes in a later stage.

## Stage 2: features

Run after Stage 1:

```
python -m ga_digits.samples
```

It writes `data/processed/dataset1_samples.csv`: one row per target batch with 17 features,
the label `y` (1 = no 0 in the batch) and a `split` column (60% train, 20% validation,
20% test, in time order).

| Feature | What it measures |
| --- | --- |
| `zero_rate_k1`..`k4` | Share of 0s in the last 1 to 4 stored batches |
| `zero_z_raw_W` | How unusual the share of 0s is in the last 1,000 raw ticks (z-score; 0 = normal 10%) |
| `gap_last0` | Stored digits since the last 0 |
| `dry_streak` | Batches in a row without a 0 |
| `zero_streak_b0`, `zero_streak_b1` | Batches in a row with a 0; `_b1` lets one batch without a 0 interrupt the run |
| `ema_zero_a05`..`a5` | Running score of batches with a 0, at speeds 0.05 to 0.5 (the genome picks one) |
| `ema_spread` | Fast running score (0.3) minus slow one (0.05) |
| `four_rate_raw_W` | Share of 4s in the last 1,000 raw ticks |
| `four_chain` | Stored 4s in a row just before the batch |
| `after4_vs_raw` | Share of 0s in stored digits minus share in raw ticks, last 1,000 ticks |
| `noise` | Random control; if the algorithm picks it, it is fitting luck |

Every feature uses only data from before the target batch's first stored digit. Samples start
once 4 earlier batches and 1,000 raw ticks exist. The run also prints feature pairs that move
together (correlation above 0.9 on training rows); keep one of each pair.

## Stage 3: genetic algorithm

Run after Stage 2:

```
python -m ga_digits.ga
```

It evolves rules of the form IF condition THEN p(no 0 in next batch) = p_true ELSE p_false:

- Experiment A: one condition, such as `gap_last0 >= 12`.
- Experiment B: up to three conditions joined by AND or OR.
- Experiment C (GO/HOLD): up to three conditions; when they hold the rule says GO, betting the
  next batch has no 0 or has a 0 (the rule picks), otherwise HOLD. It is judged only on its GO
  calls: how often they are right against chance (20.6% for no 0, 79.4% for a 0), and it must
  say GO on at least 20% of training batches. A signal only has to differ from random, either
  way: GO calls that are reliably wrong count too (bet the other way), so C is judged two-sided
  against the random-digit floor, and walk-forward also checks whether windows stray from chance
  consistently in one direction.

Rules breed on the training rows and the winner is picked on the validation rows; the test rows
score it once. Fitness is log-loss skill against the random base rate (0.2059): above 0 beats
knowing the base rate. Each experiment runs 10 times with different seeds, then 10 more times on
known-random ticks to measure the skill luck alone produces. A real result counts only if its
test skill beats the 95th percentile of those random runs. Every winning rule is saved to
`data/processed/ga_runs.csv`. Settings are in `ga_digits/config.py`.

Edges may be short-lived, so experiment C can also run in sliding time windows:

```
python -m ga_digits.ga --walk-forward
```

A GO rule is bred on 120 samples, picked on the next 40 and judged on the 40 right after; then the
window slides forward 40 and a fresh rule is bred. Following each window's GO signal in turn gives
pooled GO calls, compared with chance and with the same walk-forward on known-random digits.
Results go to `data/processed/ga_walk_forward.csv`. It needs at least 200 samples, and gains a
window for every 40 more.

Experiment D combines weak signals by vote:

```
python -m ga_digits.ga --combine
python -m ga_digits.ga --combine --walk-forward
```

It breeds a pool of 10 GO/HOLD rules. On each batch every rule whose conditions hold votes for its
bet (+1 for no 0, -1 for a 0). A net vote of 3 or more is a strong GO, 1 or 2 a weak GO, 0 a HOLD.
Each level is judged on its own GO calls, two-sided, against the same pipeline on random digits.
Each pool rule must say GO on 20% to 40% of training batches, so a strong GO is rare agreement.
A back-to-back check also scores the strong GO that follows 2 strong GOs that were all right, or
all wrong (set by `STREAK_K` in `config.py`). Add `--test-after BATCH_ID` to breed only on batches up
to that id and judge only the newer ones (use it after a fetch to test a lead on fresh batches).

Experiment E tests the idea that rules take turns:

```
python -m ga_digits.ga --regime --test-after 295
```

It breeds a library of up to 20 rules once, on the first 160 batches, then paper-trades every rule
on every later batch. A rule whose last 20 calls beat chance clearly (z >= 1) is "on" and gets
followed; one clearly worse (z <= -1) is "reversed" and gets bet against. Each batch is GO with the
rule most in charge, or HOLD. Results go to `data/processed/ga_regime.csv`.

### Watchlist

10 genomes are frozen in `data/watchlist.json` (never changed). After each fetch:

```
python -m ga_digits.fetch
python -m ga_digits.filter
python -m ga_digits.samples
python -m ga_digits.watchlist
```

The last command scores each frozen genome only on batches that started after the freeze, and
shows its precision (how often its GO calls were right) next to chance and next to always making
the same bet on those batches.

### Locked lead: 0s follow 0s

```
python -m ga_digits.fetch && python -m ga_digits.filter && python -m ga_digits.samples
python -m ga_digits.lead
```

One rule, written down in `data/lead_zeros.json` before any new batch was scored: a batch has a 0
more often when 0s were common in the 4 batches before it (7 or more in the last 60 stored digits).
It is judged once, on the first 450 batches after 22 December 2026 12:16 UTC. Before that the report
shows progress only. The file is never edited; another rule gets a new file.

### Live monitor

```
python -m ga_digits.live            # run until Ctrl+C (or --minutes 60)
python -m ga_digits.live --report   # precision so far over all live sessions
```

It listens to live R_100 ticks and runs them through the same filter. At the 4 that opens each
new batch, the moment all of that batch's features are known (about 2 seconds before its first
digit), every watchlist genome says GO (with its bet) or HOLD. The call is written at once to a
session log in `data/live`. When the batch's 15th stored digit arrives, the result is written and
each GO call is marked right or wrong; the running precision is shown next to chance and next to
always making the same bet. It loads the saved history at start-up (the features look back up
to 1,000 raw ticks and over all past batches), saves live ticks as new raw snapshots, sends a
ping every 25 seconds (Deriv drops a silent feed after about 2 minutes), and reconnects on its
own, making no calls for batches whose call moment fell in a gap. Research only: it never trades.

In a terminal, the bottom line updates in place on every tick (about every 2 seconds): time (UTC),
price, last digit, and the stored digits of the current batch so far. Calls and results print
above it. The demo trader shows the same line.

### Locked lead: Over 5 after 3 losses

```
python -m ga_digits.over5    # after python -m ga_digits.fetch
```

The claim in `data/lead_over5.json` (write-once, locked 23 December 07:58 UTC): after 3 collected digits
in a row of 0-5, the next collected digit is 6-9 more often than 40% (42.2% before the lock). The trade is
one DIGITOVER 5 (pays 2.45x) at each such moment. Two verdicts, each given once: "real" (above 40%) on
the first 3,100 new trades (about 3.5 days of ticks), and "profitable" (above the 40.82% break-even) on
the first 7,700 (about 9 days). Fetch at least once every 24 hours.

### Locked lead: repeats are rarer (Differs)

```
python -m ga_digits.differs    # after python -m ga_digits.fetch
```

The claim in `data/lead_differs.json` (write-once, locked 23 December 07:02 UTC): the digit after a 4
repeats the previous collected digit less often than 1 in 10 (9.35% on all data before the lock). The
bet is DIGITDIFF against the previous collected digit at each 4. Judged once, on the first 13,000 new
bets, by an exact one-sided binomial test against 10% (pass below 5%). That takes about 3 days of
ticks, so fetch at least once every 24 hours. Until then the report shows progress only.

### Pause genomes: avoiding 7 in a row

```
python -m ga_digits.pause    # after python -m ga_digits.fetch
```

`data/pause_genomes.json` (write-once) holds 10 even/odd genomes with a pause, bred on paper on every
collected digit up to 23 December 06:13 UTC to avoid 7 right or 7 wrong predictions in a row.
Overfitting was allowed, so they are judged only on digits that arrive later, next to the same genomes
on random digits. Chance gives a run of 7 about once in 128 predictions; the goal is 1 in 500 or rarer.

### Demo trader (virtual money only)

```
# .env in the project folder (kept out of git):
#   DERIV_DEMO_TOKEN=your-token
#   DERIV_APP_ID=your-app-id       (needed with a personal access token)
python -m ga_digits.demo_trade --pick random    # a random "a 0" genome each batch
python -m ga_digits.demo_trade --pick switch    # keep the genome after a right call, change after a wrong one
python -m ga_digits.demo_trade --pick W5        # only genome W5 (any "a 0" genome: W2, W4 to W9)
python -m ga_digits.demo_trade --pick lead      # the locked 0s rule: GO when zero_rate_k4 >= 0.105
python -m ga_digits.demo_trade --pick vote      # GO when (genomes GO "a 0") - (genomes GO "no 0") >= --min-vote (1)
python -m ga_digits.demo_trade --pick lead+vote # GO only when both say GO
python -m ga_digits.demo_trade --pick traderB   # evolved trader B3, starting at $1
python -m ga_digits.demo_trade --pick traderB --genome B5 --start-stake 1 --stop-loss 20
```

`--pick traderB` runs a frozen evolved trader from `data/trader_b.json` (write-once; B0 to B7, B3 by
default). Sessions of 100 chances, one at each 4: it picks a contract (even/odd, over/under, matches,
differs) from its own results so far, buys it for 1 tick, moves the stake ($0.50, $1, $2, $5, $10) after
a win or loss, and stops for the rest of the session at its take-profit or stop-loss. The whole run stops
at `--stop-loss` (100.00 for traderB). On random digits every trader B genome loses money on average:
most sessions win a little and a few lose a lot.

Back-to-back failures: a traded batch fails when it has no 0. Each batch note shows how many
failed batches in a row there have been, and the end of the session lists how many runs of 1, 2,
3... failures happened next to what chance gives for the session's own failure rate.

It runs the live monitor and, for each batch, gives one genome the seat. If that genome says GO,
a 1-tick DIGITMATCH 0 contract is bought at every 4 in the batch, so each stored digit is one
trade. Only genomes that bet "a 0" can take the seat. Stake 0.40 (`--stake`), multiplied by 1.125
(`--multiplier`) after a batch in which every trade lost, back to 0.40 after a win; trading stops
at `--max-stake` (5.00) or a session loss of `--stop-loss` (20.00). It uses only the account whose
type is demo and stops if Deriv hands back anything but a demo WebSocket. Orders, fills and
settlements (with Deriv's exit-tick time, to check the contract settled on the stored digit) go to
`data/demo/demo_<UTC>.csv`.

Results go to `data/processed/ga_combined.csv`.
