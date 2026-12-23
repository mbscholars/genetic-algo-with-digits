"""Settings shared across the project."""
from pathlib import Path

# Deriv's public options WebSocket: market data such as ticks_history, no app id or login needed.
# The old wss://ws.derivws.com/websockets/v3 address stopped resolving in December 2026.
# This endpoint keeps only about the last 24 hours of R_100 ticks.
DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"

SYMBOL = "R_100"          # Volatility 100 Index
DEFAULT_PIP_SIZE = 2      # R_100 quotes have 2 decimal places; the API's pip_size overrides this
TICK_SECONDS = 2          # R_100 ticks arrive every 2 seconds; a longer step means ticks are missing
HISTORY_PAGE_SIZE = 5000  # most ticks Deriv returns per ticks_history request

BARRIER_DIGIT = 4         # a 4 triggers storage of the digit that follows it
BATCH_SIZE = 15           # stored digits per batch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # write-once tick snapshots, one per fetch, kept in git
MERGED_TICKS_CSV = DATA_DIR / "processed" / "r100_ticks_merged.csv"  # all snapshots joined by filter
STORED_DIGITS_CSV = DATA_DIR / "processed" / "dataset1_stored_digits.csv"
BATCHES_CSV = DATA_DIR / "processed" / "dataset1_batches.csv"

# Stage 2: features
RAW_WINDOW = 1000                        # raw ticks used by the raw-stream features
MAX_K = 4                                # most past batches a level feature looks at
EMA_ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)  # running-score speeds the genome can choose from
EMA_FAST, EMA_SLOW = 0.3, 0.05           # speeds used for ema_spread
STREAK_BREAKS = (0, 1)                   # batches without a 0 allowed inside a zero_streak
SPLIT = (0.6, 0.2, 0.2)                  # training, validation, test shares, in time order
NOISE_SEED = 12345                       # seed for the control feature
SAMPLES_CSV = DATA_DIR / "processed" / "dataset1_samples.csv"

# Stage 3: genetic algorithm (settings from the design doc)
POPULATION = 100          # genomes per generation
MAX_GENERATIONS = 200     # most generations per run
PATIENCE = 30             # stop after this many generations with no validation improvement
TOURNAMENT = 3            # genomes drawn per tournament; the fittest becomes a parent
CROSSOVER_RATE = 0.8      # share of children made by uniform crossover
MUTATION_RATE = 0.1       # chance each gene mutates
ELITES = 2                # best genomes copied unchanged into the next generation
CONDITION_PENALTY = 0.001 # fitness cost per active condition
RUNS = 10                 # seeds per experiment, on real data and on known-random ticks
GA_RUNS_CSV = DATA_DIR / "processed" / "ga_runs.csv"

# Experiment C: selective GO/HOLD rules
MIN_GO_RATE = 0.2         # a rule must say GO on at least this share of training batches
GO_CONDITION_PENALTY = 0.1  # fitness cost per active condition, in z-score units
WALK_TRAIN = 120           # walk-forward: samples a GO rule is bred on
WALK_VALIDATION = 40       # samples right after, used to pick the winner
WALK_TEST = 40             # samples right after that, used to judge it; windows slide by this

# Experiment D: weak GO signals combined by vote
POOL_SIZE = 10             # GO/HOLD rules (experiment C, one seed each) in the pool
STRONG_VOTES = 3           # net vote that makes a strong GO; 1 to STRONG_VOTES - 1 is a weak GO
POOL_MAX_GO_RATE = 0.4     # pool rules may say GO on at most this share of training batches,
                           # so a strong GO means rare agreement, not a near-constant bet
STREAK_K = 2               # back-to-back check: strong GOs right (or wrong) in a row before the next

# Experiment E: a fixed library of rules, watched over time (Sunday's regime view)
LIBRARY_BATCHES = 160      # the library is bred on the first 160 batches; everything later is watched
LIBRARY_TRAIN = 60         # each breeding stretch: 60 batches to breed on ...
LIBRARY_VALIDATION = 20    # ... and 20 to pick the winner on
LIBRARY_STEP = 20          # stretches start every 20 batches (5 stretches in 160)
LIBRARY_SEEDS = 4          # rules bred per stretch (up to 20 rules in the library)
RECORD_CALLS = 20          # a rule's recent record = its last 20 calls
MIN_RECORD = 10            # no state until a rule has made 10 calls
Z_ON = 1.0                 # record z >= 1: "on" (follow); z <= -1: "reversed" (bet against)
