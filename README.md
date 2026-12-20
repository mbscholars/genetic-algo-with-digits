# GA digit prediction

Research project: can an evolutionary algorithm predict whether digit 0 appears in the next
15-digit batch of the Deriv Volatility 100 (R_100) tick stream, using only digits that follow a 4?

Each stage of the work lives on its own branch:

| Stage | Branch | What it does |
| --- | --- | --- |
| 1 | `stage-1-data-input` | Fetches R_100 tick history, extracts the true last digit, builds Dataset 1 |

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
fetches, Deriv no longer holds the ticks in between, so the stream has a hole: `filter` then uses
only the newest continuous stretch of snapshots and warns which older files it skipped (they stay
in `data/raw`). A hole would otherwise make it pair a 4 with a digit that did not follow it.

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
