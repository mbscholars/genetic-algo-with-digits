"""Settings shared across the project."""
from pathlib import Path

# Deriv WebSocket API. 1089 is Deriv's public test app id; swap in your own registered id if you have one.
DERIV_APP_ID = 1089
DERIV_WS_URL = f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}"

SYMBOL = "R_100"          # Volatility 100 Index
DEFAULT_PIP_SIZE = 2      # R_100 quotes have 2 decimal places; the API's pip_size overrides this
HISTORY_PAGE_SIZE = 5000  # most ticks Deriv returns per ticks_history request

BARRIER_DIGIT = 4         # a 4 triggers storage of the digit that follows it
BATCH_SIZE = 15           # stored digits per batch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_TICKS_CSV = DATA_DIR / "raw" / "r100_ticks.csv"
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
