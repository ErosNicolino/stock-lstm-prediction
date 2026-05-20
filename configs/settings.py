from pathlib import Path

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = ARTIFACTS_DIR / "data"
MODEL_DIR = ARTIFACTS_DIR / "models"

# === Data Collection ===
SYMBOL: str = "AAPL"
START_DATE: str = "2018-01-01"
END_DATE: str = "2024-12-31"
TARGET_COLUMN: str = "Close"

# === Feature Engineering ===
SEQUENCE_LENGTH: int = 60  # janela de lookback (dias úteis ~3 meses)
TRAIN_RATIO: float = 0.8
VALIDATION_RATIO: float = 0.1  # test = 1 - train - val

# === Model ===
LSTM_HIDDEN_SIZE: int = 128
LSTM_NUM_LAYERS: int = 2
DROPOUT: float = 0.2
LEARNING_RATE: float = 1e-3
BATCH_SIZE: int = 32
EPOCHS: int = 100
EARLY_STOPPING_PATIENCE: int = 10

# === Ensure dirs exist ===
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
