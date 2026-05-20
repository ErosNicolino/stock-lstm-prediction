# reproduz o mesmo feature engineering do pipeline de treino
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.model.lstm import StockLSTM

logger = logging.getLogger(__name__)


class StockPredictor:
    """Singleton-friendly: instancie uma vez e reutilize."""

    def __init__(self, model_path: Path, scaler_path: Path, feature_meta_path: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Carrega metadados
        self.scaler = joblib.load(scaler_path)
        meta = joblib.load(feature_meta_path)
        self.feature_cols: list[str] = meta["feature_cols"]
        self.target_idx: int = meta["target_idx"]

        # Carrega modelo
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        cfg = checkpoint["model_config"]
        self.model = StockLSTM(
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.sequence_length: int = cfg.get("sequence_length", 60)
        self.model_config: dict = cfg
        logger.info("Modelo carregado — device: %s | features: %d", self.device, cfg["input_size"])

    # ------------------------------------------------------------------
    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reproduz o feature engineering do pipeline de treino."""
        df = df.copy()
        df["SMA_7"] = df["Close"].rolling(window=7).mean()
        df["SMA_21"] = df["Close"].rolling(window=21).mean()
        df["EMA_14"] = df["Close"].ewm(span=14, adjust=False).mean()
        df["Return_1d"] = df["Close"].pct_change()
        df["Volatility_21d"] = df["Return_1d"].rolling(window=21).std()
        df = df.dropna()
        return df

    # ------------------------------------------------------------------
    def predict_from_df(self, df: pd.DataFrame) -> tuple[float, float]:
        """
        Recebe DataFrame com colunas Open/High/Low/Close/Volume e DatetimeIndex.
        Retorna (predicted_close, last_close) na escala original.
        """
        df = self._build_features(df)

        if len(df) < self.sequence_length:
            raise ValueError(
                f"Após feature engineering restaram {len(df)} linhas; "
                f"são necessárias {self.sequence_length}."
            )

        # Usa as últimas `sequence_length` linhas
        window = df[self.feature_cols].values[-self.sequence_length:].astype(np.float32)
        scaled = self.scaler.transform(window)

        X = torch.tensor(scaled[np.newaxis], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            pred_scaled = self.model(X).cpu().numpy().flatten()[0]

        # Inverse transform
        dummy = np.zeros((1, len(self.feature_cols)), dtype=np.float32)
        dummy[0, self.target_idx] = pred_scaled
        predicted_close = float(self.scaler.inverse_transform(dummy)[0, self.target_idx])
        last_close = float(df["Close"].iloc[-1])

        return predicted_close, last_close

    # ------------------------------------------------------------------
    def predict_from_records(self, records: list[dict]) -> tuple[float, float]:
        """
        Recebe lista de dicts com keys: date, open, high, low, close, volume.
        Retorna (predicted_close, last_close).
        """
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        df.columns = [c.capitalize() for c in df.columns]
        return self.predict_from_df(df)

    # ------------------------------------------------------------------
    def predict_live(self, symbol: str, days_back: int = 120) -> tuple[float, float, pd.DataFrame]:
        """Busca dados reais do yfinance e retorna previsão."""
        import yfinance as yf
        from datetime import date, timedelta

        end = date.today()
        start = end - timedelta(days=days_back + 60)
        df = yf.download(symbol, start=str(start), end=str(end), progress=False, auto_adjust=True)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty:
            raise ValueError(f"Nenhum dado retornado para {symbol}")

        predicted, last_close = self.predict_from_df(df)
        return predicted, last_close, df
