import logging
import sys
from pathlib import Path

# Adiciona raiz do projeto ao path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import (
    DATA_DIR,
    END_DATE,
    SEQUENCE_LENGTH,
    START_DATE,
    SYMBOL,
    TARGET_COLUMN,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from src.data.pipeline import StockDataPipeline
from src.data.synthetic import generate_synthetic_ohlcv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    pipeline = StockDataPipeline(
        symbol=SYMBOL,
        start_date=START_DATE,
        end_date=END_DATE,
        target_column=TARGET_COLUMN,
        sequence_length=SEQUENCE_LENGTH,
        train_ratio=TRAIN_RATIO,
        val_ratio=VALIDATION_RATIO,
    )

    try:
        split = pipeline.run(artifacts_dir=DATA_DIR)
    except (ValueError, Exception) as e:
        logger.warning("yfinance indisponível (%s). Usando dados sintéticos.", e)
        synthetic_df = generate_synthetic_ohlcv(
            symbol=SYMBOL, start_date=START_DATE, end_date=END_DATE
        )
        split = pipeline.run(artifacts_dir=DATA_DIR, df_input=synthetic_df)

    # --- Relatório ---
    print("\n" + "=" * 60)
    print("ETAPA 1 — RELATÓRIO DE VALIDAÇÃO")
    print("=" * 60)
    print(f"Ativo:              {SYMBOL}")
    print(f"Período:            {START_DATE} → {END_DATE}")
    print(f"Sequence Length:     {SEQUENCE_LENGTH}")
    print(f"Features:           {split.X_train.shape[2]}")
    print(f"Train samples:      {len(split.X_train)}")
    print(f"Validation samples: {len(split.X_val)}")
    print(f"Test samples:       {len(split.X_test)}")
    print(f"X shape:            {split.X_train.shape}")
    print(f"Scaler salvo:       {DATA_DIR / 'scaler.joblib'}")
    print(f"Feature meta salvo: {DATA_DIR / 'feature_meta.joblib'}")
    print("=" * 60)

    assert split.X_train.shape[1] == SEQUENCE_LENGTH, "Sequence length mismatch"
    assert split.X_train.shape[2] == split.X_val.shape[2] == split.X_test.shape[2], "Feature mismatch"
    assert len(split.X_train) > len(split.X_val), "Train deve ser maior que val"
    assert not any(
        v is None for v in [split.X_train, split.y_train, split.X_val, split.y_val, split.X_test, split.y_test]
    ), "Splits contêm None"
    print("\nTodos os sanity checks passaram.")


if __name__ == "__main__":
    main()
