# Digit prediction experiment: choosing the fitness function

Dec 20, 2026 · Sunday Mba

> Project record. This file holds the experiment design, the implementation log (branches and commits) and every finding. Copied from the design doc on 2026-12-20: https://claude.ai/artifact/Sr6QdZ4pk5FfzCwYdHwkGX. From now on, update this file in the repo with each stage.

## Experiment overview

The model must output a probability that digit 0 does not appear in the next 15 ticks, and that probability is scored with a proper probability loss. A genetic algorithm evolves the prediction rules; the fitness function decides which rules survive.

If the digits are independent and uniform, the true probability is fixed for every window:

```latex
P(\text{at least one 0 in 15}) = 1 - 0.9^{15} \approx 0.7941
```

This 0.7941 is the **base-rate model**. It ignores history, and no rule can beat it on truly random data. Every candidate is judged against it.

With the label used here (y = 1 means no 0), the base-rate model outputs p = 0.9^15 ≈ 0.2059. Every loss value in this doc is the same under either labelling; where a section quotes p = 0.7941 or p = 0.99, read it as the probability that a 0 appears.

- **Input:** the last *k* digits (k is evolved).
- **Output:** a probability p between 0 and 1.
- **Label:** y = 0 if a 0 appears in the next 15 digits, y = 1 if it does not.
- **Success:** the out-of-sample loss is clearly better than the base-rate model and better than the same algorithm run on known-random digits.

## Dataset 1: digits after a 4

Dataset 1 keeps only the digit that comes straight after each 4 in the tick stream, then asks whether a 0 appears in the next 15-digit batch of those stored digits. It tests one hypothesis: does a 4 influence the digit that follows it?

How it is built:

1. Digits arrive one tick at a time from the stream.
2. Each tick enters the block.
3. When the current digit is a 4, it acts as a barrier: the very next digit is stored, whatever it is, including another 4.
4. A stored 4 is also a barrier, so the digit after it is stored too.
5. Stored digits are kept in a FILO stack, newest on top, and cut into 15-digit batches in arrival order.

Example: the ticks 7 4 2 9 4 4 0 3 4 8 give the stored digits 2, 4, 0, 8.

| Part | Definition |
| --- | --- |
| One sample | One 15-digit batch boundary |
| Input | The last k stored batches before the boundary (k evolved, e.g. 1 to 4) |
| Label | y = 0 if the next 15-digit batch contains a 0, y = 1 if it does not |
| Base rate if ticks are random | P(y = 1) = 0.9^15 ≈ 0.2059, the same as the overview, because stored digits are still uniform 0 to 9 |
| Data needed | About 1 stored digit per 10 ticks, so one batch per 150 ticks; 2,000 samples need about 300,000 ticks |
| Split | 60% training, 20% validation, 20% test, in time order, never shuffled |

The base-rate losses in the comparison table below apply to Dataset 1 unchanged. A rule only shows that a 4 matters if its test-block skill beats both 0 and the noise floor from the known-random run.

## Features

A feature is one number that sums up the past, and each feature is a question we ask the data. The genome can only use features from this menu, so the menu decides what the algorithm is able to discover. On truly random ticks, every feature should turn out useless; a feature only matters if it still helps on the test block.

| Group | Feature | What it measures, in plain words | The question it asks |
| --- | --- | --- | --- |
| Level | `zero_rate_k` | Share of 0s in the last k stored batches (k = 1 to 4) | Do lots of recent 0s mean more 0s next? |
| Level | `zero_z_raw_W` | How unusual the share of 0s is in the last 1,000 raw ticks, as a z-score: 0 = normal (10%), −2 = unusually few | When 0s have been rare, does the stream “catch up”? |
| Recency | `gap_last0` | How many stored digits since the last 0 | Is a 0 “due” after a long wait? |
| Recency | `dry_streak` | How many batches in a row had no 0 | Same question as the gap, counted in batches; keep one of the two |
| Recency | `zero_streak` | How many batches in a row had a 0, with 0 or 1 batch without a 0 allowed inside the run (added in stage 3) | Do 0s keep coming batch after batch, with only the odd break? |
| Momentum | `ema_zero` | A running score that rises when batches have a 0 and fades when they don’t; how fast it fades (α) is a gene | Do 0s come in clusters? |
| Momentum | `ema_spread` | A fast running score minus a slow one: positive means 0s are picking up, negative means fading | Is the trend speeding up or turning around? |
| Barrier | `four_rate_raw_W` | Share of 4s in the last 1,000 raw ticks | Does it matter how often the barrier fires? |
| Barrier | `four_chain` | How many stored 4s in a row (4 → 4 → 4) | Do back-to-back barriers behave differently? |
| Barrier | `after4_vs_raw` | Share of 0s in stored digits minus share of 0s in all raw ticks, over the same window | Are digits after a 4 different from digits in general? This is the most direct test of the 4 idea |
| Control | `noise` | A fresh random number for every sample | If evolution picks this, it is fitting luck, not pattern |

The running score (`ema_zero`) updates after every batch:

```latex
\text{score}_{\text{new}} = \alpha \cdot x + (1 - \alpha) \cdot \text{score}_{\text{old}}
```

Here x = 1 if the batch had a 0 and x = 0 if not. A large α (like 0.5) reacts fast and forgets fast; a small α (like 0.05) reacts slowly and remembers long.

The z-score (`zero_z_raw_W`) asks how far the share of 0s is from normal, in units of normal wobble:

```latex
z = \frac{f - 0.10}{\sqrt{0.09 / W}}
```

Here f is the share of 0s and W is the window (1,000 ticks). In random data, z sits between −2 and +2 about 95% of the time, so 1,000 random ticks usually hold 8% to 12% zeros. A stream that keeps showing 6% to 9% zeros would itself be a finding worth testing with a chi-square test.

Rules that keep the features honest:

- **Past only.** Build every feature from ticks before the batch being predicted. One digit from the future makes every genome look brilliant.
- **Keep the menu short.** With about 2,000 samples, use 8 to 10 features. Each extra feature is another chance to find a pattern by luck.
- **Drop look-alikes.** If two features move together almost perfectly (correlation above 0.9), keep one.
- **Use comparable scales.** Shares and z-scores mean the same thing in every window, so thresholds stay meaningful.
- **Know what random looks like.** On random ticks, evolution should push every rule’s probabilities towards 0.2059 and ignore the features.

## Choosing the fitness function

Fitness is the single number the genetic algorithm uses to rank candidates for selection; higher fitness means a better chance to breed. It must reward honest, calibrated probabilities, not lucky hit rates.

Requirements for this experiment:

1. **Built from a proper scoring rule.** A proper rule is optimised only by reporting the true probability. This stops the algorithm from learning tricks such as “always say 0.99”.
2. **Higher is better.** Losses are lower-is-better, so fitness flips the sign or rescales them.
3. **Measured against the base rate.** Fitness should show how much a rule improves on 0.7941, so that zero means “no edge”.
4. **Penalises complexity.** Longer windows and more conditions fit noise more easily; a small penalty favours simple rules.
5. **Computed on held-out data.** Fitness used for the final pick must come from digits the rule never trained on.
6. **Smooth enough to compare.** Small improvements in prediction should give small improvements in fitness, so selection pressure works.

Accuracy fails requirement 1: a rule that always predicts yes scores about 79% accuracy while learning nothing.

## Choosing the loss: probability losses

Log-loss is the best primary loss for this experiment, with Brier score as a cross-check and calibration error as a diagnostic. Only losses that score a predicted probability against the 0/1 outcome are listed; accuracy and hinge loss are excluded. Below, p is the predicted probability of “yes” and y is the outcome (1 or 0).

### Log-loss (cross-entropy)

```latex
L_{\log} = -\left[\, y \ln p + (1-y) \ln(1-p) \,\right]
```

- Strictly proper: the only way to minimise it is to report the true probability.
- Punishes confident wrong answers very hard, so overconfident rules die quickly.
- Unbounded: p = 1 with y = 0 gives infinite loss. Clip p to \[0.001, 0.999\].
- Measured in nats; equals the negative log-likelihood, so it links directly to statistical tests.

### Brier score

```latex
L_{\text{Brier}} = (p - y)^2
```

- Strictly proper and bounded between 0 and 1.
- Gentler on overconfidence than log-loss, so it is less sensitive to a few extreme mistakes.
- Splits neatly into calibration, resolution and uncertainty parts, which helps diagnose a rule.

### Spherical score

```latex
S = \frac{p_y}{\sqrt{p^2 + (1-p)^2}}
```

- p\_y is the probability given to the outcome that happened. Higher is better.
- Strictly proper and bounded; sits between log-loss and Brier in how hard it punishes.
- Rarely used in practice, so results are harder to compare with others.

### Focal loss

```latex
L_{\text{focal}} = -(1-p_y)^{\gamma} \ln p_y
```

- Down-weights easy examples; built for imbalanced image classification.
- **Not proper** for γ > 0: it pushes predictions away from the true probability. Do not use it as fitness here.

### KL divergence

```latex
D_{KL}(q \,\|\, p) = q \ln\frac{q}{p} + (1-q)\ln\frac{1-q}{1-p}
```

- Needs the true probability q, which real data does not give.
- With 0/1 labels it equals log-loss minus a constant, so it ranks rules exactly like log-loss.

### Expected calibration error (ECE)

```latex
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\left|\,\bar{p}_b - \bar{y}_b\,\right|
```

- Groups predictions into B bins and compares the average prediction with the observed frequency in each.
- **Not a proper scoring rule**: the constant 0.7941 model scores near zero while knowing nothing. Use it as a check or a small penalty, never alone.

### Skill scores

```latex
\text{Skill} = 1 - \frac{L_{\text{model}}}{L_{\text{base rate}}}
```

- Turns any loss above into “improvement over the base rate”: 0 = no edge, above 0 = better, below 0 = worse.
- Common forms: Brier skill score and log-loss skill score.

### Comparison on random digits

Values are the expected loss per prediction when digits are truly random, so the true probability is 0.7941.

| Loss | Proper | Bounded | Base-rate model (p = 0.7941) | Overconfident model (p = 0.99) | Role here |
| --- | --- | --- | --- | --- | --- |
| Log-loss (nats) | Yes, strictly | No | 0.508 | 0.956 | Primary fitness |
| Brier score | Yes, strictly | Yes, 0 to 1 | 0.164 | 0.202 | Cross-check |
| Spherical score (higher is better) | Yes, strictly | Yes, 0 to 1 | 0.820 | below 0.820 | Optional cross-check |
| Focal loss | No | No | not meaningful | not meaningful | Avoid |
| KL divergence | Same ranking as log-loss | No | 0 | positive | Theory only |
| ECE | No | Yes, 0 to 1 | about 0 | about 0.196 | Diagnostic or penalty |

The overconfident model scores nearly twice as badly on log-loss but only about 23% worse on Brier, which is why log-loss gives stronger selection pressure against overconfidence.

## How the loss connects to the fitness function

The loss scores each single prediction; the fitness function turns the average loss over many predictions into one higher-is-better number per candidate. Choosing the loss decides *what counts as wrong*; the fitness function decides *how that wrongness drives selection*.

Recommended fitness for each candidate rule:

```latex
F = \underbrace{1 - \frac{\overline{L}_{\log}(\text{rule})}{\overline{L}_{\log}(\text{base rate})}}_{\text{log-loss skill}} \; - \; \lambda \cdot \text{complexity}
```

- The log-loss skill is 0 for a rule no better than 0.7941, positive for a real edge and negative for a worse rule.
- Complexity = number of conditions plus window length; start with λ around 0.001 and tune it on validation data.
- Optional: subtract a small multiple of ECE if evolved rules drift out of calibration.

How it runs in each generation:

1. Each candidate predicts p for every window in the training block.
2. Each prediction gets a log-loss against its 0/1 outcome; p is clipped to \[0.001, 0.999\].
3. The mean log-loss is divided by the base-rate log-loss (0.508 on random data) to get the skill.
4. The complexity penalty is subtracted to give fitness F.
5. Selection uses F. Tournament or rank selection works directly with negative values; roulette-wheel selection needs F shifted to be positive.
6. The best candidates breed and mutate; the loop repeats.

After evolution:

- Pick the winner by F on a separate **validation block**, not by training F.
- Report the winner’s skill once on a final **test block**.
- Repeat the whole run on known-random digits (for example, Python’s `secrets` module). The best skill found there is the noise floor; a real edge must clearly beat it.

## Design and methodology

Two experiments compare a one-feature genome (Experiment A) with a genome of one to three switchable conditions (Experiment B). Both use the same Dataset 1, feature menu, fitness function, data splits and settings, so any difference in results comes from the genome design alone.

### Experiment A: one feature per genome

Each genome asks one question of the data and gives one of two answers.

| Gene | What it holds |
| --- | --- |
| feature | Which feature from the menu to use |
| parameter | The feature’s setting, used only when it needs one: k (1 to 4 batches) or α (0.05 to 0.5) |
| operator | ≤ or ≥ |
| threshold | The value the feature is compared against |
| p\_true | Probability of y = 1 (no 0) when the condition holds, 0.01 to 0.99 |
| p\_false | Probability of y = 1 when it does not hold, 0.01 to 0.99 |

Example: `[gap_last0, —, ≥, 20, 0.24, 0.20]` reads “if at least 20 stored digits have passed since the last 0, predict 24% chance of no 0 next; otherwise 20%”.

### Experiment B: one to three switchable conditions

Each genome has three condition slots. A switch gene turns each slot on or off, so a genome can use one, two or three features.

| Gene | What it holds |
| --- | --- |
| slot 1 to 3: switch | On or off |
| slot 1 to 3: feature, parameter, operator, threshold | The same as in Experiment A, one set per slot |
| combine | AND (every active condition must hold) or OR (any one is enough) |
| p\_true | Probability of y = 1 when the combined condition holds |
| p\_false | Probability of y = 1 when it does not |

If mutation switches every slot off, one slot is switched back on at random, so a genome always uses at least one feature.

### Experiment C: GO/HOLD (added in stage 3)

Edges, if they exist, may be short-lived and not show up all the time. Experiment C looks for
moments rather than a rule that works on every batch: when its conditions line up it says GO,
betting the next batch goes one way; otherwise it says HOLD and makes no call.

| Gene | What it holds |
| --- | --- |
| slot 1 to 3 | The same switchable conditions as in Experiment B |
| combine | AND or OR |
| direction | What GO bets on: "no 0" in the next batch (chance 20.6%) or "a 0" (chance 79.4%) |

Fitness is the z-score of the GO calls: how far the GO hit rate sits above chance, weighed by the
number of calls, minus 0.1 per active condition. A rule must say GO on at least 20% of training
batches. Because a search that picks its own moments always finds some that looked good by luck,
the random-digit noise floor decides whether a GO rule counts.

A signal only has to differ from random, in either direction, or be consistent: GO calls that are
reliably wrong are as useful as reliably right ones (bet the other way), and a pattern that avoids
something (such as 0s avoiding streaks) counts as much as one that forms it. So C is judged
two-sided: a run counts if its test z-score is further from 0 than the 95th percentile of |z| on
random digits. Walk-forward also scores consistency: whether a walk's windows all stray from chance
the same way, compared with how often random digits do that.

**Walk-forward:** a rule is bred on 120 samples, picked on the next 40 and judged on the 40 right
after; the window then slides forward by 40. If an edge comes and goes, rules bred on recent data
should beat chance in the window that follows more often than the same walk-forward does on
known-random digits.

### Experiment D: weak signals combined by vote (added in stage 3)

No single signal has to be right. D breeds a pool of 10 GO/HOLD rules (experiment C, one seed
each). On every batch, each rule whose conditions hold votes for its bet: +1 for "no 0", -1 for
"a 0". A net vote of 3 or more is a **strong GO**, 1 or 2 a **weak GO**, 0 a **HOLD**. Each level
is scored on its own GO calls against chance, two-sided, against the same pipeline on
known-random digits, on the fixed split and walk-forward (a fresh pool in every window). If
stacking works, strong GO should stray from chance further than weak GO, and further than random
digits allow.

Two additions after the first runs. **Selective pool:** each pool rule must say GO on 20% to 40% of
training rows (`POOL_MAX_GO_RATE`), so a strong GO means rare agreement, not a constant bet.
**Back-to-back check:** strong GO calls are taken in time order; the call after 2 strong GOs that
were all right ("after right") and after 2 that were all wrong ("after wrong") are each scored
against chance and against random digits. The idea (Sunday's): if edges switch on and off, a run
of wins or misses tells you whether to go or hold next. The runner also repeats the check with
each batch counted once across runs, against a local chance: how often the same bet was right on
the other batches of the same block.

### Experiment E: rules that take turns (added in stage 3)

From Sunday's manual trading: an approach works for a while, stops while a different one takes
over, and comes back later; the skill is to keep watching and spot the handover. E breeds a
library of up to 20 GO/HOLD rules once (experiment C, selective), on 5 stretches of the first 160
batches (60 to breed, 20 to pick, starting every 20), and keeps them fixed. Every rule is then
paper-traded on every later batch. Each call carries the rule's record over its previous 20
calls (z against chance, from 10 calls on). Record z >= 1: **on** (follow it); z <= -1:
**reversed** (bet against it); otherwise **waiting**. Decision per batch: GO with the firing rule
most clearly in charge, HOLD when none is. If regimes exist, on and reversed calls beat chance
more than random digits allow. All settings were fixed before the first run.

### Watchlist: frozen genomes, judged only on new batches (added in stage 3)

Some genomes looked better than chance, but about 5 of 200 do so by luck (random-digit libraries
showed 3). To settle it fairly, 10 genomes were frozen on 2026-12-20 at 14:35 UTC into
`data/watchlist.json` (in git, written once, never changed) as plain rules: column, operator,
threshold, AND/OR, bet. `python -m ga_digits.watchlist` scores each one only on batches that start
after 14:04 UTC (decided by tick time) and shows its precision next to chance (20.6% / 79.4%) and
next to always making the same bet on the same new batches. A genome earns trust only if it stays
above both, z of 2 or more, on about 50 or more calls.

Frozen: W1 to W3 are the three genomes that beat chance on batches 167 to 295; W4 to W10 are the
next furthest from chance either way on batches 167 to 324, reversed where they were reliably
wrong. W4 to W9 are mostly one idea (after few 0s lately, bet a 0), so they will move together.

### Over 5 leads (added 2026-12-23)

The rule behind the two Over 5 locks, with definitions, a worked example, the money, the risks and
where it stands, is written out in [OVER5_RULE.md](OVER5_RULE.md).

### Shared settings

| Setting | Value | Why |
| --- | --- | --- |
| Population | 100 genomes | Enough variety without slow runs |
| Generations | Up to 200; stop early after 30 with no validation improvement | Stops before the population memorises noise |
| Selection | Tournament of 3 | Fitter genomes usually win, weaker ones still get chances |
| Crossover | 80% of children; each gene taken from either parent | Mixes good parts of two rules |
| Mutation | 10% chance per gene | Brings in new ideas |
| Elitism | Top 2 copied unchanged | The best rule is never lost |
| Fitness | Log-loss skill against 0.2059, minus 0.001 per active condition | Rewards honest probabilities; extra features must earn their place |
| Data split | 60% training, 20% validation, 20% test, in time order | Training breeds, validation picks, test judges once |
| Repeats | 10 runs per experiment, each with a different random seed | Shows whether a result is stable or a one-off |
| Null run | Both experiments repeated on known-random ticks | Gives the noise floor every result must beat |

How mutation changes each kind of gene:

- **Threshold:** nudged up or down by a small step.
- **p\_true, p\_false:** shifted by a small random amount, kept between 0.01 and 0.99.
- **Feature, operator, combine:** swapped for another option.
- **Switch (Experiment B only):** flipped on or off.

### What is measured and compared

| Measure | What it tells us |
| --- | --- |
| Test log-loss skill, across the 10 runs | Whether the best rule beats the base rate on unseen data |
| Noise floor from the null runs | How much skill random data produces by luck |
| Brier skill score and ECE on the test block | Whether the probabilities are accurate and honest |
| Features chosen by the winning genomes | Which question, if any, the data answers |
| Number of active conditions (Experiment B) | Whether combining features adds anything |

How to read the results:

- **A real edge:** test skill above the noise floor in most of the 10 runs, with the same feature chosen again and again.
- **No edge:** test skill near 0, chosen features changing from run to run, and p\_true and p\_false both close to 0.2059.
- **Experiment B versus A:** if B’s test skill is no better than A’s, combining features adds nothing, and the simpler design wins.

## Recommendation

Use log-loss skill against the 0.7941 base rate, minus a small complexity penalty, as the fitness. Track Brier skill score and ECE alongside it for every reported rule.

- [ ] Generate a known-random digit stream and record the noise-floor skill.
- [ ] Split the real digit stream into training, validation and test blocks in time order.
- [ ] Run the algorithm with log-loss skill fitness and log Brier skill and ECE.
- [ ] Compare the test-block skill with the noise floor before trusting any rule.

## Implementation log

Each stage lives on its own branch, branched from the previous stage. Commit hashes: `git log --oneline --graph --all`.

| Stage | Branch | Status |
| --- | --- | --- |
| 0 Setup | `main` | Done |
| 1 Data input and filtering | `stage-1-data-input` | Built and tested; first real fetch run, but Deriv's public endpoint keeps only about 24 hours (43,326 ticks) |
| 2 Features | `stage-2-features` | Built and tested; latest real run gives 289 samples (58 test rows), too few for stage 3 |
| 3 Genetic algorithm | `stage-3-ga` | Built and tested, experiments A to E, walk-forward, live monitor and demo trader; retrained on 739 samples: no edge confirmed, one lead (0s follow 0s) to test on new batches |

### Stage 0: setup (`main`)

1. `chore: initialise project structure`: package and test folders, data folder kept out of git, requirements, README.
2. `docs: add CLAUDE.md project handoff`: research question, working rules, experiment facts, stage status and stage 3 plan.
3. `docs: add experiment record`: this file.

### Stage 1: data input and filtering (`stage-1-data-input`)

1. `feat(data): add last-digit extraction that restores trailing zeros`: Deriv sends 1234.50 as 1234.5, so prices are padded back to 2 decimals before the last digit is taken.
2. `feat(data): add Deriv R_100 tick history fetcher`: pages backwards through `ticks_history`, 5,000 ticks per request, saves `data/raw/r100_ticks.csv`.
3. `feat(data): add Dataset 1 barrier filter and 15-digit batching`: stores the digit after every 4, cuts 15-digit batches, labels y, prints digit shares and a chi-square check.
4. `test(data): cover trailing zeros, request paging and the barrier filter`: 13 tests.
5. `docs: document stage 1 fetch and filter usage`.
6. `fix(data): fetch ticks from Deriv's new public WebSocket endpoint`: the old address stopped resolving (Cloudflare error 1016). The new one needs no app id but keeps only about 24 hours of ticks.
7. `fix(data): stop fetching once Deriv returns no older ticks`: past that limit the endpoint repeats the same page, so the fetcher used to loop for minutes. 14 tests in total.
8. `docs: log the first real fetch and the endpoint change`.
9. `feat(data): add --append to build tick history across days`: fetches back to the newest saved tick and merges by epoch; refuses if more than about 24 hours have passed, so the stream never has a hole. 17 tests in total.
10. `docs: document daily appending`.
11. `feat(data): keep each fetch as a write-once snapshot and merge them in filter`: replaces `--append`. Each fetch saves a new file in `data/raw`, never overwriting; `filter` merges all snapshots by epoch, stops if two disagree, and uses only the newest continuous stretch after a gap. 22 tests in total.
12. `chore(data): track raw tick snapshots in git`: `data/raw` kept in git byte for byte; adds the first two real snapshots.
13. `docs: document write-once raw snapshots`.

### Stage 2: features (`stage-2-features`)

1. `feat(features): add level, recency, momentum and barrier feature functions`.
2. `feat(features): build feature samples with warm-up, labels and time split`: writes `data/processed/dataset1_samples.csv` and reports look-alike features.
3. `test(features): cover each feature function and the no-leak rule`: 23 tests in total.
4. `docs: document stage 2 feature samples`.
5. to 7. The stage 1 commits 6 to 8 above (endpoint fix, early stop, docs), cherry-picked from `stage-1-data-input`. 24 tests in total.
8. `docs: log the first real stage 2 run`.
9. and 10. The stage 1 commits 9 and 10 above (append mode and its docs), cherry-picked from `stage-1-data-input`. 27 tests in total.
11. `docs: log the append commits on stage 2`.
12. `feat(data): keep each fetch as a write-once snapshot and merge them in filter`: stage 1 commit 11, cherry-picked, plus `samples` now reads the merged stream `data/processed/r100_ticks_merged.csv`. 32 tests in total.
13. `chore(data): track raw tick snapshots in git`: stage 1 commit 12, cherry-picked.
14. `docs: document write-once raw snapshots on stage 2`.

### Stage 3: genetic algorithm (`stage-3-ga`)

1. `feat(ga): add log-loss skill, Brier skill and ECE scoring`: fitness is log-loss skill against the random base rate 0.2059; p clipped to [0.01, 0.99].
2. `feat(ga): add genomes for experiments A and B`: A is one condition; B is three switchable slots joined by AND or OR. Parameter and threshold genes are numbers in [0, 1] mapped onto the current feature's settings and its 1st to 99th percentile training range.
3. `feat(ga): add the evolution loop with validation-based early stopping`: population 100, up to 200 generations, stop after 30 without validation improvement, tournament of 3, crossover 80%, mutation 10% per gene, elitism 2, 0.001 per active condition.
4. `feat(ga): run both experiments on real data and known-random ticks`: `python -m ga_digits.ga`, 10 seeds each, random runs on fresh `secrets` digit streams of the same length; noise floor = 95th percentile of random test skill; results in `data/processed/ga_runs.csv`. 56 tests in total.
5. `docs: document stage 3 and the first GA run`.
6. `feat(ga): add GO/HOLD scoring for selective rules`: judged only on GO batches: coverage, hits, hit rate against chance, lift, z-score.
7. `feat(ga): add experiment C, a GO/HOLD rule with a direction gene`.
8. `feat(features): add zero_streak, batches with a 0 in a row`: Sunday's idea that 0s run across batches with few breaks; 19 features now.
9. `feat(ga): evolve experiment C on the z-score of its GO calls`: GO on at least 20% of training rows; 0.1 per active condition.
10. `feat(ga): add experiment C and walk-forward windows to the runner`: `--walk-forward`; 67 tests in total.
11. `docs: document experiment C and walk-forward`.
12. `feat(ga): judge experiment C two-sided and measure consistency`: beyond the |z| noise floor either way counts; consistency across walk-forward windows. 69 tests in total.
13. `docs: log the two-sided rerun of experiment C`.
14. `feat(ga): add experiment D, weak GO signals combined by vote`: pool of 10 C rules; net vote 3+ strong GO, 1-2 weak GO, 0 HOLD.
15. `feat(ga): run experiment D from the runner, fixed split and walk-forward`: `--combine`, with `--walk-forward`; results in `data/processed/ga_combined.csv`. 74 tests in total.
16. `docs: document experiment D and its first runs`.
17. `feat(ga): make each voting rule speak up less often`: pool rules GO on 20% to 40% of training rows.
18. `feat(ga): check whether strong GOs that win in a row keep winning`: `streak_scores`, after 2 right / after 2 wrong (`STREAK_K`).
19. `feat(ga): show the back-to-back check when experiment D runs`. 77 tests in total.
20. `docs: log the selective pool and back-to-back runs`.
21. `feat(ga): remember which batches the back-to-back check bet on`: `streak_calls`, `distinct_calls`, local chance per block.
22. `feat(ga): show the back-to-back result with each batch counted once`. 79 tests in total.
23. `docs: log the count-each-batch-once recheck`.
24. `chore(data): add today's 14:06 UTC tick snapshot`: 29 new batches (296 to 324); the 289 old samples are unchanged.
25. `feat(ga): judge experiment D on new batches only`: `--test-after BATCH_ID`, breed on the last 160 old batches, test on the new ones. 80 tests in total.
26. `docs: log the bounce-back test on new batches`.
27. `feat(ga): add experiment E, rules that take turns`: `regime.py` (library, watch, state, decide, persistence).
28. `feat(ga): run experiment E from the runner`: `--regime`, results in `data/processed/ga_regime.csv`.
29. `fix(ga): read batch ids as numbers in experiment E's new-batches line`. 87 tests in total.
30. `docs: document experiment E and its first run`.
31. `feat(ga): add a watchlist of frozen genomes, judged only on new batches`: `watchlist.py`. 92 tests in total.
32. `chore(data): freeze the first watchlist of 10 genomes`: `data/watchlist.json`.
33. `docs: document the watchlist`.
34. `feat(live): watch live ticks and record the watchlist genomes' calls`: `live.py`; live features tested to match the study pipeline exactly.
35. `fix(live): stop waiting for a subscription reply that never comes`.
36. `fix(live): keep the live feed open with a ping every 25 seconds`: without pings the feed closed after 121 s; with them it stayed open.
37. `fix(live): separate the calls with commas so any console can show them`. 98 tests in total.
38. `docs: document the live monitor`.
39. `feat(demo): trade the watchlist calls on a Deriv demo account`: `demo_trade.py` (Sunday's request). DIGITMATCH 0, 1 tick, bought at every 4 of a batch whose seat genome says GO; `--pick random` or `--pick switch`; stake 0.40, x1.125 after a batch with all trades lost. Demo accounts only: it refuses any account or WebSocket that is not demo. The token is read from `DERIV_DEMO_TOKEN`. 106 tests in total.
40. `feat(demo): read the Deriv token and app id from .env`: `.env` added to `.gitignore`. 107 tests in total.
41. `fix(demo): show Deriv's reason when it refuses a request`.
42. `feat(demo): let --pick name one genome`: `--pick W5` (or w5, 5) trades only that genome; "no 0" genomes are refused with the reason. 109 tests in total.
43. `feat(live): show each tick on one line that updates in place`: `StatusLine` in `live.py`, used by the live monitor and the demo trader; checked on 21 live ticks. 112 tests in total.
44. `fix(data): stop joining ticks across holes`: the stream is cut wherever ticks are missing, and storing, batches and features start fresh after each hole; older stretches are now used, not skipped; the live programs no longer carry on after a long sleep with only the newest 5,000 ticks. 116 tests in total.
45. `chore(data): add tick snapshots up to 22 December 12:16 UTC`: 115,524 ticks in 4 stretches; 3 holes on 21 December cannot be recovered.
46. `docs: record the retraining on 739 samples`.
47. `feat(lead): lock the "0s follow 0s" rule for a test on new batches`: `data/lead_zeros.json` (write-once) and `lead.py`. Rule: 0s are common when `zero_rate_k4` >= 0.105 (7 or more 0s in the last 60 stored digits). Judged once, on the first 450 batches starting after 2026-12-22 12:16:42 UTC, by a one-sided Fisher exact test, pass below 5%. By simulation the test passes 84% of the time if the gap is as big as found (87% vs 77%), 48% if it is 84% vs 77.5%, and 4% if there is none. 122 tests in total.
48. `feat(demo): trade on the 0s rule and the genome vote, and count failures in a row`: `demo_trade.py` gets `--pick lead` (the locked rule in `data/lead_zeros.json`), `--pick vote` (net vote of all 10 genomes, "a 0" +1, "no 0" -1, GO at `--min-vote`, default 1) and `--pick lead+vote` (both). It counts traded batches with no 0 in a row and, at the end, compares the runs with chance for the session's failure rate. The live monitor now keeps each batch's feature row so the trader can read `zero_rate_k4`. Demo account only, as before. 127 tests in total.
49. `feat(demo): run the evolved trader B on the demo account`: `data/trader_b.json` freezes the 8 trader B genomes (rebuilt from ticks up to 12:16:42 UTC, write-once). `demo_trade.py --pick traderB` (`--genome`, default B3 at $1; `--start-stake`) makes one decision at each 4 in sessions of 100 chances, exactly as on paper (checked: 16,000 sessions, no difference). Results come from the digit after the 4, as Deriv settled all 80 earlier demo contracts on that tick; money comes from Deriv's settlements and any disagreement is printed and logged. Run stop-loss 100.00 by default. 132 tests in total.
50. `feat(pause): freeze pause genomes bred on all data, scored only on later digits`: 10 even/odd genomes with a pause (520 genes), bred on every collected digit up to 23 Dec 06:13 UTC (14,840) to avoid 7 right or 7 wrong in a row, frozen in `data/pause_genomes.json`. `pause.py` scores them on digits after that, next to the same genomes on random digits; it reproduces the training scores exactly. 137 tests in total.
51. `feat(differs): lock the "repeats are rarer" lead for a test on new bets`: `data/lead_differs.json` (write-once) and `differs.py`. Bet: DIGITDIFF against the previous collected digit at each 4, within one stretch. Claim: repeats below 10% (9.35%, 1,400 of 14,976, before the lock). Judged once on the first 13,000 bets after 2026-12-23 07:02:12 UTC by an exact one-sided binomial test, pass below 5%; about 80% power if the true rate is 9.35%, about 55% if 9.5%. 142 tests in total.
52. `feat(over5): lock the "Over 5 after 3 losses" lead for a test on new trades`: `data/lead_over5.json` (write-once) and `over5.py`. Trade: DIGITOVER 5 (pays 2.45x) on the collected digit after 3 collected digits in a row of 0-5, within one stretch. Claim: wins above 40% (1,347 of 3,191, 42.21%, before the lock). Two one-sided exact binomial verdicts, each once: "real" against 40% on the first 3,100 trades after 2026-12-23 07:58:30 UTC, "profitable" against 40.82% on the first 7,700; about 80% power each if the true rate is 42.2%. 148 tests in total.
53. `feat(demo): quick Over 5 / Under 4 trade to see the real payout`: `demo_trade.py --pick over5|under4` buys `--count` (1) one-tick DIGITOVER 5 or DIGITUNDER 4 contracts at `--stake` ($1) straight away, no conditions, demo account only, and prints cost, payout, payout multiple, break-even win rate, exit digit and result; log `data/demo/demo_over5_<UTC>.csv`. Why: the Over 5 lead's profit depends on the payout (2.45x needs 40.8% wins, the public 2.381x needs 42.0%). Tested with a fake socket. 149 tests in total.
54. `fix(demo): show the exit digit, and score the Over 5 lead at the real 2.38x payout`: Deriv's options API names the exit price `exit_spot` (the quick trade printed "exit digit ?"); `over5.py` also prints money at the confirmed 2.38x. The locked file is unchanged.
55. `feat(over5): lock "Over 5 after 5 losses" as a second test`: `data/lead_over5_run5.json` (write-once, "run": 5). Found by searching the older 60% (44.1% of 597), held on the newer 40% (45.0% of 398). Verdicts once each on trades after 2026-12-23 08:59:58 UTC: "real" vs 40% on 800, "profitable" vs 42.02% (2.38x) on 2,500; about 80% power each at 44.5%. `over5.py` reads the run length from the file. 150 tests in total.
56. `docs: record the betting-system, twin and Over 5 checks in Findings`: ten Findings rows for paper checks of 23 December that were not yet recorded (random twin, martingale, reverse martingale, compounding, the 7-pattern method, tables, Over 5 / Under 4 at every digit, longest runs, Over 4 / Under 5 switching), one for the close look at "Over 5 after 3 losses", and one for daily targets, stop losses, a $100 start and the demo-log timing check.
57. `docs: record the Over 6 / Under 3 search and the grid search in Findings`: two Findings rows; no code changes.
58. `fix(pause): chance of a run of 7 is 1 in 128, not 1 in 64`: `pause.py` printed the expected number of 7-runs on random digits twice too high; plus a Findings row for the 09:36 progress check of all locked tests.
59. `docs: write out the Over 5 rule in its own file`: `docs/OVER5_RULE.md` (definitions, trigger, trade, example, money, frequency, risk, for and against, verdicts), linked from Design and methodology.
60. `docs: add the Over 5 results so far, with charts, and record the filter and staking checks`: a results section in `docs/OVER5_RULE.md` (daily table, daily and hourly SVG charts drawn by `docs/figures/make_over5_figures.py` from `data/raw`, standard library only) and four Findings rows (hourly and daily replay with staking, Matches with filters, rare events as filters, rare-event counts).

## Findings

Record every run here, newest first. A result counts only if its test skill beats the 95th percentile of the null runs.

| Date | Stage / run | Data | Result | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Over 5 after 5 losses, paper replay by hour and by day at $1 flat and 2.38x; one trade per run vs every step; staking by the hour | All ticks, 19 Dec 10:44 to 23 Dec 11:04 UTC (mostly the data the rule was found on) | 1,105 trades, 487 won (44.07%), +$54.06; days +18.64, -8.74, +21.16, +4.82, +18.18; 53 hours up, 37 down; lowest from $100 $92.76. One trade per losing run (only after exactly 5): 206 of 468 (44.02%), +$22.28, same rate as every step. From $100: stake x2 for the next whole hour after a losing hour ruined on 21 Dec (x3 too; x1.5 fell to $57); x2 with the hour stopped once its loss is won back ended $228 to $259 here but was ruined in 72% to 81% of 300 random-twin runs | Charts and table in `docs/OVER5_RULE.md` (`docs/figures/make_over5_figures.py` rebuilds them). In-sample; the locked verdicts decide. Hourly doubling only survives if the edge is real |
| 2026-12-23 | Matches with filters (paper) | All ticks (153,889) and collected digits (15,452) | Digit shares 9.7% to 10.6% on both (break-even 12.0% at 8.33x, 14.0% at 7.15x). Rare filters x digit, 62 cells with 100+ trades: 11 at 12%+ on all data (best after 8 even, Matches 9, 43 of 303, 14.2%); random twins give median 7 such cells (3 to 12) and a best of 15.2% (13.2% to 18.1%) | No Matches edge: in-sample winners are what luck gives, and they faded on newer data |
| 2026-12-23 | Rare events (about 1 in 432 ticks: 10 of 0-5, 14 of 0-6, 8 even, 8 odd, same digit 4 times, 36 ticks without a digit) used as filters like the 4: all 40 contracts on the next tick, picked on the older 60%, checked on the newer 40%; random twins | All ticks, 3.56 days | Top 10 cells made +12% to +33% per $ on the older part (mostly Matches) and -0.4% per $ together on the newer part (e.g. after 8 even, Over 4: 59.5% then 51.7%); twins -12.5% median, range -28.2% to +4.0% | No edge; within the random range |
| 2026-12-23 | Rare-event counts against chance: once a day (about 1 in 43,200 ticks) and about 100 a day (about 1 in 432) | 153,889 ticks, 15,452 collected digits | Once a day: 15+ even 1 (chance 2.3), 15+ odd 5 (2.3), 19+ of 0-5 3 (3.8), 27+ of 0-6 2 (3.0), same digit 5+ 13 (13.9), 5-digit sequences seen 78,635 of 100,000 (chance 78,538). About 100 a day: 10+ of 0-5 346 (372), 14+ of 0-6 313 (313), 8+ even 303 (301), 36 ticks without a digit 340 (347) per digit, 9+ even-or-odd 258 (301, about -2.5 sd) | Rare events come at their random rates; the one short count is expected among this many looks |
| 2026-12-23 | Progress check of the locked tests (fetch 09:36 UTC; progress only, no verdicts) | New data after each lock | Over 5 after 3 losses: 32 of 68 (47.1%; +$8.16 at 2.38x). Over 5 after 5 losses: 7 of 15 (46.7%). Differs: 54 repeats in 469 (11.5%, above 10%: going against the lead; -$178.95 at 10.87). 0s lead: 237 of 450 batches, common 77.8% (70/90) vs scarce 83.0% (122/147), the wrong way so far. Pause genomes: 29 runs of 7 in 4,035 predictions (1 in 139; chance about 32, 1 in 128) | Too early for any verdict. Fixed: `pause.py` printed chance as about 63 (it used 2/128); it is 1/128, about 32 here |
| 2026-12-23 | Grid search: 40 digit contracts (Over 0-8, Under 1-9, Even, Odd, Matches 0-9, Differs 0-9, public payouts) x about 70 conditions each (losses in a row 0-12+, last digit, last two digits, wins in the last 10/20/50); top 20 cells by profit picked on the older 60%, checked on the newer 40%; same grid on 40 random twins | Collected digits to 08:59 UTC: older 60%, newer 40% | Cells with 100+ trades (2,400): top 20 made +20% to +58% per $ on the older part (mostly Matches after a two-digit pair, e.g. Matches 3 after 6-8 +58%, newer -75%); on the newer part together -16.5% per $, 5 of 20 in profit; twins -16.1% (range -30.0% to +8.5%), 5 in profit. Cells with 500+ trades: top 20 together -7.4% per $, 3 of 20 in profit; twins -6.6% (range -10.8% to -3.3%), 3 in profit. Only clear repeat: Over 5 after 5+ losses, 44.0% of 632 (+4.7% per $) then 44.2% of 403 (+5.2%); next, Under 5 when 7 of the last 20 were 0-4, +4.5% then +1.7% | The grid as a whole is noise: its best cells do no better than the best cells of random digits. It found the locked "Over 5 after 5 losses" on its own; one survivor among 2,400 can still be luck, so the lock decides. Nothing new locked. Scripts: scratchpad `grid.py`, `grid500.py` (not in the repo) |
| 2026-12-23 | Over 6 (7-9) and Under 3 (0-2) at 3.13x (Sunday's app; break-even 31.95%, random 30%): rare conditions picked on the older 60%, checked on the newer 40%; random twins | Collected digits: older 8,797, newer 5,832 | About 1 in 1,000 (exact last 3 digits): 509 combinations won 40%+ on the older part (49.0% of 4,386; e.g. 7-2-6 Over 6 7 of 8, 9-9-4 Under 3 6 of 7), newer part 29.6% of 3,014 (-$225 at $1); twins 30.0% (28.6% to 31.7%). 1 in 100-500: 8 picks, 42.0% then 33.6% of 125 (twins 22% to 36%). 1 in 20-100: 3 picks, 41.5% then 33.7% of 187 (twins 17% to 44%) | No edge. A 1-in-1,000 trigger gives about 15 trades in our data and needs about 450 days of data to show 35% against 31.95%; rare combinations at 80% on 6 to 9 trades are luck |
| 2026-12-23 | Money management on the two Over 5 locks, paper replay at the real 2.38x, $1 flat unless said; plus a check of the replay against the demo logs | All collected digits to 08:59 UTC (the data both rules were found on) | Daily target, after 5 losses (no target +$49.46): $2 +$12.42, $5 +$29.28, $10 +$47.22, $20 +$50.76. Daily stop loss: $5 -$8.74 (hit 4 of 5 days), $10 +$32.10, $10 target with $20 stop +$47.22 and no losing day. $100 stop never hit (worst day low -$16.38; 2,500 random-digit days never reached -$100). Random twins: every target/stop pair loses on average (no limits -$54 over 5 days; $5/$5 -$4.49, least, by trading least). From $100: after 5 losses $1 ends $149.46 (low $92.76), $5 ends $347.30 (low $63.80); after 3 losses $1 ends $129.46 (low $54.84), $5 ruined on day 1 (trade 419, $4.20). Demo logs: all 80 contracts bought at a 4 settled on the tick 2 s later; 0 disagreements with Deriv | Targets and stops change when you stop, not the edge: with no edge every setting loses. Tight stops cut normal dips of a 40% bet. $5 on $100 (5% a trade) can be wiped out by ordinary losing runs (13 to 15). The timing assumption is confirmed; the profits are in-sample and wait on the locked verdicts |
| 2026-12-23 | Conditions for Over 5 / Under 4 above 42%: searched on the older 60%, checked on the newer 40%; "Over 5 after 5 losses" locked (`data/lead_over5_run5.json`) | collected digits to 07:58 UTC | 17 conditions won 44%+ on the older part; together 40.3% on the newer part (random twins: 40.1%); 9 of 17 held 42%+ (twins: up to 8). Over 5 after 5 losses: 44.1% then 45.0%. All data to 08:59: 467 of 1,062 (43.97%), $1 at 2.38x +$49.46; by day 46.7%, 40.8%, 47.1%, 42.6%, 48.8%; worst drop -$32.04, longest losing run 13 | Nothing confirmed; the search as a whole is noise. One consistent thread locked for verdicts on new trades only |
| 2026-12-23 | Real payout, quick demo trade (`--pick under4`, $1, 08:42 UTC) | 1 demo contract | Under 4 cost 1.00 and paid 2.38 (won, +1.38): 2.38x, break-even 42.02% wins, not the 2.45x (40.82%) the Over 5 lock assumed | The Over 5 lead's 42.21% is only 0.19 points above break-even (about +0.5 cents per $1; +$16 on the 3,191 old trades, not +$109). Its "real" verdict (vs 40%) still stands; its "profitable" verdict is set against 40.82% and cannot be edited, so a pass there no longer means profit: judge profit against 42.02% |
| 2026-12-23 | "Over 5 after 3 losses" looked at closely after its lock (paper, $1 flat, 2.45x as then assumed): by day, losing runs, a search for 50%, a month simulation | All collected digits to 07:58 UTC; 200 and 60 random twins; 240 simulated months | By day 40.6%, 41.8%, 43.8%, 41.5%, 45.7%; +$109.15 (2.38x: +$16.21); worst drop -$37.70; longest losing run 15 (20 Dec 12:52-12:56; 30 runs of 7+, as chance gives). 20 Dec: +$22.30 from 943 trades, 3 hours carried it, 11 of 24 hours lost. Same search on random twins reached 42.2% in 34 of 200 (17%). 70 conditions (200+ trades): none at 50% for Over 5, best 47.8% (6 losses in a row, 251); twins' best median 44.5%, 95th percentile 48.1%, one 50.7%. Month, $1 flat: edge real at 2.45x about +$900, at 2.381x about +$120 (71% of months up); no edge -$580 to -$1,350 | 50% is out of reach: the best condition is what a search finds in noise. The lock is the only check; profit depends on the payout (confirmed later at 2.38x) |
| 2026-12-23 | Over 5 / Under 4 (2.45x) after k losses in a row, paper scan; "Over 5 after 3 losses" locked (`data/lead_over5.json`) | 15,134 collected digits before 07:58 UTC | Over 5 after 3 losses: 1,347 of 3,191 won (42.2% +/- 1.7%; random 40%, break-even 40.8%); by time quarter 40.7%, 42.2%, 42.8%, 43.1%. After 2 to 6 losses 41.3% to 43.8%. Under 4 patchier (40.2% to 44.0%; quarters 38% to 45%). Plain Over 5 39.8%, Under 4 39.5% | The most consistent pattern so far, but picked from a search over 2 contracts, many run lengths and window rules, and the rows overlap. No mechanism known (rarer repeats explain about +0.3%). Locked for verdicts on new trades only |
| 2026-12-23 | Over 4 / Under 5 (19.23 on 10): bet the other side after k digits in a row on one side, or the scarce side of a lopsided last 50 (paper scan) | 14,976 collected digits | Other side next: k=1 50.5%, 2 51.2%, 3 51.3%, 4 51.3%, 5 53.2% +/- 3.3% (857), 6 53.6% (401), 7 48.9%, 8 54.7%, 9 46.5%. Scarce side of the last 50 (<= 38%): 52.7% +/- 2.6% (1,443); <= 30%: 48.7% (78). Break-even 52% | No row clears 52% beyond its margin; rows overlap and many were looked at. Rarer repeats explain about +0.6 points of switching. One trade per 1,000 digits would give about 15 trades: too few to judge |
| 2026-12-23 | Longest runs in the collected digits | 14,983 collected digits | Even 15, odd 12, alternating 16, 5-9 14, 0-4 12, same digit 4, no 0 78, 4-or-5 5 | All near what random digits give (about 13 for a coin-like split) |
| 2026-12-23 | Over 5 and Under 4 at 2.45x (as Sunday then gave it), every collected digit, and both at once | 14,983 collected digits | Over 5 39.83% (-2.4 cents per $1), Under 4 39.48% (-3.3 cents). Both at once lose only on 4 or 5: 20.70% (-2.9 cents); longest run of 4-or-5 is 5. A recovery ladder after 5 losses needs about $2,150 per side | Every-trade play loses at the house edge. (The real payout, confirmed later, is 2.38x) |
| 2026-12-23 | Tables: 128 planned sequences of 7 even/odd trades, goal no table fails (all 7 wrong) | Old and new collected digits; random twins | Best on old data EOEEOOE, 5 fails in 1,806; on new data 2 in 331 (chance 2.6). No table had 0 fails; a twin's best table gets 3 to 7 | Planning trades in advance does not avoid 7-wrong runs; the best table is luck |
| 2026-12-23 | Sunday's 7-pattern method (last 7 parities against the next 7; for or against it by how often it showed in the last 1,000), 32 settings | Collected digits; random twins | Right 45.8% to 50.4%; 7 wrong in a row 1 in 162 to 1 in 363; all lose at 1.923 payout; all inside the twin's range | No setting beats random |
| 2026-12-23 | Compounding GA (start $100, goal +$100, compound wins up to 7, threshold follows profit) on even/odd | Random twin and Deriv collected digits | Sunday's plan on the twin: 5% reach the goal, 20.8% ruined, -$55 on average. Bred genomes learn to bet big: 20% to 28% reach the goal; genomes bred on random digits do the same | Compounding changes the spread of outcomes, not the average: still the house edge |
| 2026-12-23 | Reverse martingale (bank after 2 to 7 wins in a row), even/odd | Deriv collected digits and the twin | -3.7% to -4.2% of stake on both | Same as flat betting |
| 2026-12-23 | Martingale capped at 7 steps on even/odd ($1 base: 1.08 to 88.61; 7 losses cost $169) | Deriv collected digits and the twin | Deriv: -$1,849 always even, -$4,067 same parity as last; twin -$2,541. 7-wrong runs come back within 100 calls 41% / 26% of the time; gaps are memoryless; sitting out 100 calls after one did not help | 7 wrong in a row cannot be pushed 100 calls away; a capped martingale loses |
| 2026-12-23 | Random twin (`random.SystemRandom().choices` with Deriv's digit shares) as a model of the stream and as a predictor | Deriv collected digits vs twins | Twin matches Deriv on even share, run lengths, 7+ runs and 7-wrong runs; Deriv's repeat rate 0.093 sits just below the twin's 0.095 to 0.105. Streak timing lines up no better than random placement. As a predictor: 50% right; -3.85 cents per $1 on even/odd, Matches -$25k, Differs -$3.2k over the data | Deriv's collected digits behave like a fair random source apart from slightly rarer repeats; a twin cannot predict them |
| 2026-12-23 | Differs lead locked (`data/lead_differs.json`) | 14,976 bets before 07:02 UTC | Repeats 1,400 (9.35%) against 10% for random digits; a random twin with Deriv's digit shares gave 9.5% to 10.5% | Locked for a test on the next 13,000 bets only. Even if it passes, profit needs repeats below 9.83% at payout 11.09 (8.00% at 10.87): under 1 cent per $1 at best |
| 2026-12-23 | Pause genomes retrained on all data (same design as the row below) and frozen in `data/pause_genomes.json` | All 14,840 collected digits up to 23 Dec 06:13 UTC | Training: 1 to 6 seven-runs per seed in 9,490 to 10,581 predictions (pooled 16 in 99,874, 1 in 6,242); 64% to 71% of chances predicted | Training numbers only; they mean nothing on their own (genomes bred on random digits did as well last time). Judged by `python -m ga_digits.pause` on later digits |
| 2026-12-23 | Big even/odd genome with pause, bred only to avoid 7 right or 7 wrong in a row (paper; 520 genes = last collected digit x parity of the 2 before x own run state, each even/odd/pause; overfitting allowed; at least 30% of chances predicted; a pause does not break a run) | Bred on all collected digits up to 22 Dec 18:06 UTC (about 12,700); judged on the 2,100 after it; 10 seeds, plus 10 seeds bred on random digits | Training: 5 seven-runs in 83,856 predictions (1 in 16,771), pausing about a third of the time. Genomes bred on random digits did the same (5 in 84,941, 1 in 16,988). New data: 112 in 13,990 predictions (1 in 125; chance 1 in 128); every seed between 1 in 80 and 1 in 203, longest runs 9 to 13. The same genomes on random digits: 1 in 101 to 1 in 193 | Pure memorising. The genome learns where the training streaks were and pauses there; it works just as well on random noise and not at all on new digits. Pausing cannot change the next digit, so the runs of the predictions it makes stay coin-flip runs |
| 2026-12-23 | Evolved trader B (the 8 frozen genomes in `data/trader_b.json`), paper, on new data only (fetch 05:55 UTC) | Collected digits after 22 Dec 12:16 UTC: 31 sessions of 100 per genome (holes at 16:49, 03:13 and 05:51 UTC split the stream); 20 of them after 18:06 UTC | All new: 248 genome-sessions, 93% in profit, total -$1,108 (-$4.47 per session). B3 (the $1 demo default): 30 of 31 in profit, one -$103.77, -$1.39 per session, the same as its random-digit average (-$1.39). B0: one session lost $567. Sessions cut from 18:06 instead: 96% in profit, +$1.01 per session, and B0's big loss falls outside them | No edge. Every genome behaves as on random digits: small wins, then a big loss that wipes them out. The total depends on where sessions are cut: the same digits gave B0 +$6 per session or a -$567 session |
| 2026-12-22 | Recheck of the most favourable paper results on new data only (fetch 18:06 UTC; scored on collected digits after 12:16:42 UTC, none used to build or pick them) | 10,488 new ticks, 1,106 collected digits, 65 new batches (a 1-tick hole at 16:49 UTC splits them in two) | Evolved trader B (8 genomes rebuilt with the same seeds): 78 of 80 sessions of 100 in profit, +$2.83 per session overall, but two sessions lost about $30 each, which is the rare big loss its design allows (old test: 92% in profit, -$5.23 per session). Differs on the last collected digit: repeats 92/1105 (8.3%); at $10.87 -$39, at $11.09 +$184 (z +1.7 against break-even 9.8%); since 15:06 alone 54/569 (9.5%). Demo picks on new batches: lead 7 of 25 traded batches failed (28%), vote 4 of 32 (12.5%), lead+vote 4 of 11 (36%); longest run of failures 2 in each. Locked lead 65/450: common 18/25 (72.0%) vs scarce 32/40 (80.0%), the wrong way so far. Watchlist 487 new batches: best z +1.06 (W2), none at 2. Streak genomes 5 to 10 seven-runs per 875 to 1,106 calls (chance about 7 to 9). Plain bets all negative | Nothing confirmed. Trader B wins small and often and loses big rarely; 80 sessions overlap (same digits, 8 genomes), so it is about 10 independent sessions. Differs is still positive only at the higher payout and not clearly above break-even. The vote's 12.5% failure rate is on 32 batches (chance of 4 or fewer at 20.6%: about 18%) |
| 2026-12-22 | Paper replay of the new demo picks (no account; same code path as the demo trader) | Ticks since the newest hole (21 Dec 12:16 to 22 Dec 15:05 UTC), first third used as warm-up | Traded batches with no 0: lead 14/91 (15.4%), longest run 2 (runs of 2+: 2, chance 1.8); vote 25/110 (22.7%), longest 5 (3+: 2 vs 1.0, 4+: 1 vs 0.2); lead+vote 6/31 (19.4%), longest 3 (3+: 1 vs 0.2) | A wiring check, not evidence: most of these batches are the ones the lead was found on. The vote's 5 failures in a row is rare for its rate but is one run. Only the demo run on new batches counts |
| 2026-12-22 | Lead: 0s follow 0s (`zero_rate_k4`, share of 0s in the last 4 batches, split at 0.105 as bred on training rows) | 739 samples | Batch had a 0 when 0s were common vs scarce: train 86.7% vs 77.6%, validation 88.1% vs 75.3%, test 85.0% vs 75.0%; all 86.6% (307 batches) vs 76.6% (432). Shuffle test of the correlation: train p 0.005, validation 0.024, test 0.093, all 0.002 | The best lead so far, same direction in all three parts, but the feature was picked from 19 by the GA and validation helped pick it, so only new batches can confirm it. The agreement pattern is probably the same effect: the "a 0" genomes agree when 0s are scarce. Share of 0s when common: 10.7%; DIGITMATCH 0 pays 7.15x, so it needs 14.0%. Not profitable even if real |
| 2026-12-22 | Retraining on the repaired data: experiments A, B, C, C walk-forward, D, D walk-forward, E; 10 seeds plus 10 random runs each | 739 samples (train 443, validation 148, test 148) | Beyond the random floor: A 3 of 10 above (all three use `zero_rate_k4`); B 0; C 0 (test 84.4% vs 79.4% chance over 462 overlapping calls, all 10 seeds chose `zero_rate_k4`); C walk-forward 0 of 10; D strong GO 1 above; D walk-forward strong GO 0; E 0 (decisions 56.6% vs 56.4%, each batch once) | No experiment clears its floor as a whole. The seeds agree on one feature, followed up in the row above. A mean test skill is below 0 (-0.030). The bounce-back after 2 wrong is not supported: 3 batches on the fixed split; walk-forward 38.6% vs 32.8% (z +1.59), below what random digits gave (z +2.56) |
| 2026-12-22 | Frozen watchlist and two leads: genome agreement (1-2 vs 5+ "a 0" genomes) and taking turns (right more often after a right call) | 421 batches since the freeze; 143 of them unseen when the leads were found | No genome beats chance (best z +0.79; random runs do better 79% of the time). Agreement: all 84/99 (85%) vs 57/76 (75%), p 0.046; unseen only 40/46 (87%) vs 18/24 (75%), p 0.11. Taking turns: all +11 points, p 0.022; unseen only -2 points, p 0.45 | Taking turns did not repeat on unseen batches. Agreement points the same way but is not confirmed |
| 2026-12-20 | Genome check: all 200 experiment E rules (10 libraries) scored on unseen batches 167 to 295, plus 200 rules from random-digit libraries; then the 10-genome watchlist frozen | 318 samples | Real: 3 rules clearly above chance (z >= 1.96), 0 clearly below; random digits: 0 above, 3 below; luck alone gives about 5 each way. The 3 above-chance rules on the 29 new batches: 1/8, 6/9 and 2/10 right (at or below chance) | No genome is reliably better than chance yet. Sunday sees edges in the above-chance genomes, so they and 7 others are frozen in the watchlist and tracked on new batches only, against chance and against always making the same bet |
| 2026-12-20 | Stage 3 experiment E (rules that take turns), 10 seeds plus 10 random runs, `--test-after 295` | 318 samples; library on batches 7 to 166, watched on the next 158 | Following on rules: 919 calls, 57.1% right vs 64.6% chance (6 of 10 runs below the floor |z| 1.73). Betting against reversed rules: 803 calls, 35.6% vs 42.3% (0 of 10 beyond the floor |z| 3.72). Decisions: 916 calls, 52.6% vs 57.6% (2 of 10 below). Each batch counted once: 208 batches, 54.8% vs 54.8% (z 0.00); new batches only: 52 batches, 50.0% vs 50.0%. 73 batches were bet both ways by different runs | No sign that following the rule in charge works. If anything the opposite: a rule that had been doing well tended to do worse next, and one doing badly tended to recover. That came mostly from batches 240 to 319 (the late few-0s stretch and after) and is shared by all 10 runs, so it is closer to one event than to 10 results. The random floors also moved a lot between two identical runs (on: 2.90 then 1.73), so 10 random runs make a rough floor. Libraries differ between seeds (73 batches bet both ways). Needs many more days |
| 2026-12-20 | Bounce-back lead tested on new batches only: experiment D, `--test-after 295`, pools bred on batches 136 to 295, judged on the 29 new batches 296 to 324; 10 seeds plus 10 random runs | 318 samples (29 new, 17% no 0) | After 2 wrong, each batch once: 9 separate batches, 4 right (44.4% vs 38.9% local chance, z +0.45); random 23.8% vs 23.3%. After 2 right: 11 batches, 54.5% vs 65.3%. Strong GO overall: 51.2% vs 49.3% chance, 1 above and 1 below the floor of 10 | The lead did not repeat on fresh batches. 9 batches is very few, so a small effect cannot be ruled out, but the 9-in-10 rate seen before is very unlikely to be real (4 or fewer right of 9 has about a 0.1% chance if the true rate were 90%). Status: no edge found; keep testing on each new fetch |
| 2026-12-20 | Recheck of the bounce-back lead: experiment D back-to-back, each batch counted once, against each block's own 0 rate; fixed split and walk-forward, 10 seeds plus 10 random runs each | 289 real samples | After 2 wrong, fixed split: 24 calls were 16 separate batches, 56.2% right vs 47.0% local chance (z +0.83). Walk-forward: 19 calls were 10 separate batches, 9 right (90.0% vs 52.6%, z +2.78). Random digits: 21.0% vs 21.4% and 23.5% vs 23.0%, so the local chance is fair. After 2 right: 55.6% vs 60.0% and 76.5% vs 72.0%, nothing | The lead shrinks but does not vanish: it fades on the fixed split and holds on 10 batches in walk-forward. It was found and rechecked on the same data, so only new batches can confirm it. Next check: the same count on batches from future fetches only |
| 2026-12-20 | Stage 3 experiment D walk-forward with selective pool and back-to-back check, 10 seeds plus 10 random walks | 289 real samples, 3 windows | Strong GO now on about a third of test batches (was 80%). Strong GO: 0 of 10 beyond the floor |z| 1.54; pooled 75.0% vs 74.1% chance; same window pattern as before (+, +, then - in window 2). Weak GO: 1 above, 1 below of 10. After 2 right: 186 calls, 76.9% vs 75.6% chance, nothing beyond the floor. After 2 wrong: 19 calls, 18 right (94.7% vs 63.9% chance, pooled z +3.32), 3 of 9 runs above the floor | The after-wrong result points the same way as the fixed split (a miss streak is followed by a hit: a bounce-back, not an "edge switched off"). But it rests on 1 to 3 calls per run, and all 10 runs judge the same test batches with similar pools, so the 19 calls are far from 19 independent cases. A lead to recheck as data grows, not a finding |
| 2026-12-20 | Stage 3 experiment D fixed split with selective pool and back-to-back check, 10 seeds plus 10 random runs | 289 real samples (test 58) | Strong GO now rare: 7 to 23 of 58 test batches. Strong GO: 1 of 10 above and 3 below the floor |z| 1.46; pooled 49.5% vs 51.3% chance. Weak GO: 0 of 10 beyond its floor. After 2 right: 20 calls, 50% vs 64.7% chance (z -1.63). After 2 wrong: 24 calls, 66.7% vs 47.5% chance (z +2.32), 4 of 8 runs above the floor | Selectivity worked. Stacking alone shows nothing beyond random. The back-to-back check hints at a bounce-back after 2 misses, with the same overlap caveat as the walk-forward row |
| 2026-12-20 | Stage 3 experiment D walk-forward (pool of 10 per window), 10 seeds plus 10 random walks | 289 real samples, 3 windows | Nothing beyond the two-sided floor for strong GO (0 of 10; floor |z| 1.31); weak GO 1 of 10 below. Real strong GO pooled: 959 calls, 79.8% right vs 79.3% chance. Consistency: real 0%, random 20% | A clear time pattern in all 10 real walks: strong GO above chance in windows 0 and 1 (z +0.5 to +1.7) and below in window 2 (z -1.6 to -2.1), cancelling out when pooled. Strong GO fired on about 80% of test batches, nearly always betting "a 0", so it mostly tracks how many 0s each window had (window 2 is the late stretch with few 0s). Design issue: pool rules fire too broadly, so votes stack into a near-constant bet rather than rare agreement |
| 2026-12-20 | Stage 3 experiment D fixed split, 10 seeds plus 10 random runs | 289 real samples (test 58) | Strong GO strayed further from chance than weak GO (average |z| 1.57 vs 0.62; random 0.91 vs 0.79), but always below chance: 4 of 10 beyond the floor |z| 1.60, all below; real strong GO pooled 69.6% right vs 79.3% chance. Weak GO: 0 of 10 beyond its floor | Stacking amplified the same single event as experiments C: betting "a 0" into the test block with few 0s (27.6% no-0 batches) |
| 2026-12-20 | Stage 3 experiment C walk-forward, two-sided and consistency | Same 289 samples and 3 windows; 10 real walks, 10 random walks | Different, pooled: 2 of 10 real walks beyond the |z| floor 1.38 (both above chance: seeds 4 and 5, 32 of 36 right). Different, single windows: 5 of 30 beyond the |z| floor 1.68 (2 above, 3 below), against about 5% by luck. Consistent: real 20% of walks one-sided, random 30%: no more consistent than random | A time pattern: in 8 of 10 real walks windows 0 and 1 were above chance and window 2 (samples 240-279) below. That is the same late stretch with few 0s as on the fixed split, so it is one event seen through many seeds, not many signals. 3 windows cannot tell a short-lived edge from a random swing |
| 2026-12-20 | Stage 3 experiment C fixed split, two-sided | Same 289 samples, 10 real runs, 10 random runs | 2 of 10 real runs beyond the |z| floor 1.64, both below chance (seeds 4 and 8: z -2.72, -2.50); 0 above | Both bet "a 0" into the test block with unusually few 0s (27.6% no-0 batches), the same single event as the one-sided run |
| 2026-12-20 | Stage 3 experiment C walk-forward: 3 windows, 10 seeds, plus 10 random walks | 289 real samples (windows: train 120, validation 40, test 40); random walks on 44,613 known-random ticks each | Weak hints, not evidence. Pooled GO calls over the test windows: real walks above the noise floor (z +1.01) 2 of 10 (best: 32 of 36 right, 88.9% vs 74.5% chance, z +2.13); single windows above their floor (z +1.40) 4 of 30, against about 5% by luck | The 10 real seeds reuse the same 3 test windows of 40 samples, so they are not 10 independent tries; 10 random walks give only a rough floor. Window 2 failed in seed 1 (6 of 13 right). Rerun when more snapshots add windows |
| 2026-12-20 | Stage 3 experiment C (GO/HOLD), fixed split, 10 seeds plus 10 random runs | 289 real samples (test 58), 19 features with zero_streak | No edge. Real runs above the noise floor (GO z +1.48): 0 of 10. Every real rule bet "a 0" and did worse than chance on test: 251 of 357 pooled GO calls right (70.3% vs 79.4%) | The test block had unusually few 0s: no-0 batches 27.6% in test against 15.5% in validation and 19.7% in training. A swing that size in 58 batches is within what random digits produce, and the rules bred on earlier rows did not see it coming |
| 2026-12-20 | Stage 3 first GA run: A and B, 10 seeds each, plus 10 random runs each | 289 real samples (train 173, validation 58, test 58) from 2 snapshots; random runs on 44,613 known-random ticks each | No edge. Real runs above the noise floor: A 0 of 10 (floor +0.064), B 0 of 10 (floor +0.017). Mean test log-loss skill real A -0.014, B -0.074 (random A -0.088, B -0.143). Mean test Brier skill real A -0.010, B -0.051; mean test ECE A 0.092, B 0.119 | The "no edge" pattern: chosen features change from run to run (ema_spread most often: 2 of 10 in A, 4 of 10 in B), the noise feature was picked in 3 real runs, and B mostly kept one condition. 58 test rows can only rule out a large edge; rerun as snapshots add data |
| 2026-12-20 | Stage 2 run on merged snapshots | 44,613 real ticks from 2 snapshots | 289 samples (train 173, validation 58, test 58); y = 1 in 20.4% (expected 20.6%) | Same look-alike pairs: zero_rate_k3 ~ zero_rate_k4 (0.90); gap_last0 ~ dry_streak (0.93); ema_spread ~ ema_zero_a2 (0.92), ~ ema_zero_a3 (0.98), ~ ema_zero_a5 (0.97) |
| 2026-12-20 | Stage 1 second snapshot and merge | 2 real snapshots (43,326 + 43,201 ticks, overlapping by about 23 hours) | All shared ticks agree; merged stream 44,613 ticks over 24.8 hours; 0 share 9.70%, chi-square 14.04 (uniform at 5%) | First test of write-once snapshots on real data |
| 2026-12-20 | Stage 2 first real run | Samples from the 43,326 real ticks above | 279 samples (train 167, validation 56, test 56); y = 1 in 20.1% (expected 20.6%) | Look-alikes above 0.9 on training rows: zero_rate_k3 ~ zero_rate_k4 (0.91, new); gap_last0 ~ dry_streak (0.93); ema_spread ~ ema_zero_a2 (0.92), ~ ema_zero_a3 (0.98), ~ ema_zero_a5 (0.97). Too few rows to settle feature choices |
| 2026-12-20 | Stage 1 first real fetch | 43,326 real R_100 ticks, about 24 hours (all the public endpoint keeps) | 0 share 9.70% of raw last digits, chi-square 13.65 (9 df, uniform at 5%); 4,301 stored digits, 0 share 9.93%, chi-square 2.75; 286 batches, y = 1 in 19.9% (expected 20.6%) | Old endpoint down; run with the new endpoint set at runtime, before the config fix. Only about 14% of the 300,000-tick target |
| 2026-12-20 | Stage 2 dry run | 300,000 generated random ticks | 1,992 samples; y = 1 in 21.7% (expected 20.6%) | Look-alikes above 0.9: gap_last0 ~ dry_streak (0.92); ema_spread ~ ema_zero_a3 (0.94), ~ ema_zero_a5 (0.95) |
| 2026-12-20 | Stage 1 dry run | 300,000 generated random ticks | 0 share 9.9% of raw last digits; chi-square 8.67 (uniform) | Confirms trailing-zero fix and filter on known data; real R_100 fetch still to run |

### Open decisions

- How to reach 300,000 ticks: Deriv's public endpoint keeps only about 24 hours (about 43,000 ticks, about 280 samples). Chosen: run `python -m ga_digits.fetch` at least once every 24 hours for about 7 days; each run adds a write-once snapshot to `data/raw` (kept in git). After a missed day, `filter` uses only the snapshots after the gap.
- Decided 2026-12-20: the GA keeps all 17 features, look-alikes included (`dry_streak` and every running-score speed stay).
- Clip p to [0.01, 0.99] everywhere: the fitness section still says [0.001, 0.999].

