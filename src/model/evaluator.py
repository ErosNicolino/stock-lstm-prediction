# métricas calculadas na escala original (após inverse_transform)
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    mae: float
    rmse: float
    mape: float

    def __str__(self) -> str:
        return (
            f"MAE:  {self.mae:.4f}\n"
            f"RMSE: {self.rmse:.4f}\n"
            f"MAPE: {self.mape:.2f}%"
        )


class ModelEvaluator:
    def __init__(self, scaler_path: Path, feature_meta_path: Path) -> None:
        self.scaler = joblib.load(scaler_path)
        meta = joblib.load(feature_meta_path)
        self.feature_cols: list[str] = meta["feature_cols"]
        self.target_idx: int = meta["target_idx"]

    # ------------------------------------------------------------------
    def _inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        """Reverte normalização somente da coluna target."""
        dummy = np.zeros((len(scaled), len(self.feature_cols)), dtype=np.float32)
        dummy[:, self.target_idx] = scaled.flatten()
        return self.scaler.inverse_transform(dummy)[:, self.target_idx]

    # ------------------------------------------------------------------
    def compute_metrics(
        self,
        y_true_scaled: np.ndarray,
        y_pred_scaled: np.ndarray,
    ) -> EvalMetrics:
        y_true = self._inverse_transform(y_true_scaled)
        y_pred = self._inverse_transform(y_pred_scaled)

        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        # MAPE: ignora pontos onde true ≈ 0
        mask = np.abs(y_true) > 1e-8
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

        return EvalMetrics(mae=mae, rmse=rmse, mape=mape)

    # ------------------------------------------------------------------
    def plot_predictions(
        self,
        y_true_scaled: np.ndarray,
        y_pred_scaled: np.ndarray,
        dates: np.ndarray | None = None,
        save_path: Path | None = None,
        title: str = "LSTM — Previsão vs Real",
    ) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib não instalado; gráfico não gerado.")
            return

        y_true = self._inverse_transform(y_true_scaled)
        y_pred = self._inverse_transform(y_pred_scaled)

        x = dates if dates is not None else np.arange(len(y_true))

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(x, y_true, label="Real", linewidth=1.2)
        ax.plot(x, y_pred, label="Previsão", linewidth=1.2, linestyle="--", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Data")
        ax.set_ylabel("Preço de Fechamento (USD)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
            logger.info("Gráfico salvo em %s", save_path)

        plt.close(fig)

    # ------------------------------------------------------------------
    def plot_loss(
        self,
        train_losses: list[float],
        val_losses: list[float],
        save_path: Path | None = None,
    ) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(train_losses, label="Train Loss")
        ax.plot(val_losses, label="Val Loss")
        ax.set_title("Curva de Perda (MSE)")
        ax.set_xlabel("Época")
        ax.set_ylabel("MSE Loss")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
            logger.info("Curva de perda salva em %s", save_path)

        plt.close(fig)
