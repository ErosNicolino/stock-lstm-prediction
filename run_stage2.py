import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import (
    BATCH_SIZE,
    DATA_DIR,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    END_DATE,
    EPOCHS,
    LEARNING_RATE,
    LSTM_HIDDEN_SIZE,
    LSTM_NUM_LAYERS,
    MODEL_DIR,
    SEQUENCE_LENGTH,
    START_DATE,
    SYMBOL,
    TARGET_COLUMN,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from src.data.pipeline import StockDataPipeline
from src.data.synthetic import generate_synthetic_ohlcv
from src.model.evaluator import ModelEvaluator
from src.model.lstm import StockLSTM
from src.model.trainer import ModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    # 1. Carregar dados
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
    except Exception as e:
        logger.warning("yfinance indisponível (%s). Usando dados sintéticos.", e)
        synthetic_df = generate_synthetic_ohlcv(
            symbol=SYMBOL, start_date=START_DATE, end_date=END_DATE
        )
        split = pipeline.run(artifacts_dir=DATA_DIR, df_input=synthetic_df)

    n_features = split.X_train.shape[2]
    logger.info("Features de entrada: %d", n_features)

    # 2. Instanciar e treinar o modelo
    model = StockLSTM(
        input_size=n_features,
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        dropout=DROPOUT,
    )

    trainer = ModelTrainer(
        model=model,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        patience=EARLY_STOPPING_PATIENCE,
    )

    history = trainer.train(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        model_dir=MODEL_DIR,
        sequence_length=SEQUENCE_LENGTH,
    )

    # 3. Avaliação no conjunto de teste
    evaluator = ModelEvaluator(
        scaler_path=DATA_DIR / "scaler.joblib",
        feature_meta_path=DATA_DIR / "feature_meta.joblib",
    )

    y_pred_test = trainer.predict(split.X_test)
    metrics = evaluator.compute_metrics(split.y_test, y_pred_test)

    # Avaliação no conjunto de validação (para referência)
    y_pred_val = trainer.predict(split.X_val)
    metrics_val = evaluator.compute_metrics(split.y_val, y_pred_val)

    # 4. Gráficos
    plots_dir = MODEL_DIR / "plots"
    evaluator.plot_predictions(
        split.y_test,
        y_pred_test,
        dates=split.dates_test,
        save_path=plots_dir / "test_predictions.png",
        title=f"{SYMBOL} — LSTM Previsão vs Real (Teste)",
    )
    evaluator.plot_loss(
        history.train_losses,
        history.val_losses,
        save_path=plots_dir / "loss_curve.png",
    )

    # 5. Relatório final
    print("\n" + "=" * 60)
    print("ETAPA 2 — RELATÓRIO DE AVALIAÇÃO")
    print("=" * 60)
    print(f"Ativo:              {SYMBOL}")
    print(f"Período:            {START_DATE} → {END_DATE}")
    print(f"Arquitetura:        LSTM({LSTM_HIDDEN_SIZE}h x {LSTM_NUM_LAYERS}L) + Dropout({DROPOUT})")
    print(f"Épocas treinadas:   {len(history.train_losses)}")
    print(f"Melhor época:       {history.best_epoch}")
    print(f"Melhor val_loss:    {history.best_val_loss:.6f}")
    print()
    print("--- Validação ---")
    print(metrics_val)
    print()
    print("--- Teste ---")
    print(metrics)
    print()
    print(f"Modelo salvo em:    {MODEL_DIR / 'lstm_best.pt'}")
    print(f"Gráficos salvos em: {plots_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
