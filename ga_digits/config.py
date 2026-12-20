"""Settings shared across the project."""
from pathlib import Path

# Deriv's public options WebSocket: market data such as ticks_history, no app id or login needed.
# The old wss://ws.derivws.com/websockets/v3 address stopped resolving in December 2026.
# This endpoint keeps only about the last 24 hours of R_100 ticks.
DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"

SYMBOL = "R_100"          # Volatility 100 Index
DEFAULT_PIP_SIZE = 2      # R_100 quotes have 2 decimal places; the API's pip_size overrides this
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
SPLIT = (0.6, 0.2, 0.2)                  # training, validation, test shares, in time order
NOISE_SEED = 12345                       # seed for the control feature
SAMPLES_CSV = DATA_DIR / "processed" / "dataset1_samples.csv"
