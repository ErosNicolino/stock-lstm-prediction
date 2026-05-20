from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeSeriesSplit:
    """Container imutável para os splits de dados."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    dates_train: np.ndarray
    dates_val: np.ndarray
    dates_test: np.ndarray


class StockDataPipeline:
    """Pipeline end-to-end: coleta → pré-processamento → sequências."""

    def __init__(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        target_column: str = "Close",
        sequence_length: int = 60,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> None:
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.target_column = target_column
        self.sequence_length = sequence_length
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._raw_df: pd.DataFrame | None = None
        self._processed_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # 1. Coleta
    # ------------------------------------------------------------------
    def fetch_data(self, csv_path: Path | None = None) -> pd.DataFrame:
        """
        Baixa dados do Yahoo Finance.
        Fallback: carrega de CSV local ou aceita DataFrame via load_dataframe().
        """
        if csv_path and csv_path.exists():
            logger.info("Carregando dados de CSV: %s", csv_path)
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        else:
            logger.info("Baixando dados de %s (%s → %s)", self.symbol, self.start_date, self.end_date)
            df = yf.download(
                self.symbol,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=True,
            )

        if df.empty:
            raise ValueError(f"Nenhum dado retornado para {self.symbol}")

        # yfinance pode retornar MultiIndex quando auto_adjust=True em versões recentes
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        return self._validate_and_store(df)

    def load_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Carrega dados a partir de um DataFrame externo (ex: gerado sinteticamente)."""
        return self._validate_and_store(df)

    def _validate_and_store(self, df: pd.DataFrame) -> pd.DataFrame:
        """Valida colunas obrigatórias e armazena cópia raw."""
        required_cols = {"Open", "High", "Low", "Close", "Volume"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Colunas ausentes: {missing}")

        df = df.sort_index()
        self._raw_df = df.copy()
        logger.info("Dados coletados: %d registros, %s → %s", len(df), df.index.min().date(), df.index.max().date())
        return df

    # ------------------------------------------------------------------
    # 2. Limpeza & Feature Engineering
    # ------------------------------------------------------------------
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Limpeza + features técnicas básicas."""
        df = df.copy()

        # Forward-fill para gaps pontuais; drop residual NaNs
        null_count = df.isnull().sum().sum()
        if null_count > 0:
            logger.warning("Preenchendo %d valores nulos via forward-fill", null_count)
            df = df.ffill().bfill()

        # Features de suporte — médias móveis e retornos
        df["SMA_7"] = df[self.target_column].rolling(window=7).mean()
        df["SMA_21"] = df[self.target_column].rolling(window=21).mean()
        df["EMA_14"] = df[self.target_column].ewm(span=14, adjust=False).mean()
        df["Return_1d"] = df[self.target_column].pct_change()
        df["Volatility_21d"] = df["Return_1d"].rolling(window=21).std()

        # Remove NaN iniciais gerados pelas janelas
        df = df.dropna().reset_index(drop=False)
        df = df.rename(columns={"index": "Date"}) if "Date" not in df.columns else df

        self._processed_df = df.copy()
        logger.info("Pré-processamento concluído: %d registros, %d features", len(df), len(df.columns) - 1)
        return df

    # ------------------------------------------------------------------
    # 3. Normalização + Criação de Sequências
    # ------------------------------------------------------------------
    def build_sequences(
        self,
        df: pd.DataFrame,
        artifacts_dir: Path | None = None,
    ) -> TimeSeriesSplit:
        """
        Normaliza features, cria sliding windows e faz split cronológico.
        Persiste o scaler em disco para uso na inferência.
        """
        dates = df["Date"].values if "Date" in df.columns else np.arange(len(df))

        # Seleciona features numéricas (exclui Date)
        feature_cols = [c for c in df.columns if c != "Date"]
        target_idx = feature_cols.index(self.target_column)

        data = df[feature_cols].values.astype(np.float32)

        # Fit scaler apenas no trecho de treino (evita data leakage)
        n = len(data)
        train_end = int(n * self.train_ratio)

        self.scaler.fit(data[:train_end])
        scaled = self.scaler.transform(data)

        # Persiste scaler
        if artifacts_dir:
            scaler_path = artifacts_dir / "scaler.joblib"
            joblib.dump(self.scaler, scaler_path)
            # Persiste metadata das features
            meta = {"feature_cols": feature_cols, "target_idx": target_idx}
            joblib.dump(meta, artifacts_dir / "feature_meta.joblib")
            logger.info("Scaler e metadata salvos em %s", artifacts_dir)

        # Sliding window
        X, y, seq_dates = [], [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length : i])
            y.append(scaled[i, target_idx])
            seq_dates.append(dates[i])

        X = np.array(X, dtype=np.float32)   # (samples, seq_len, features)
        y = np.array(y, dtype=np.float32)    # (samples,)
        seq_dates = np.array(seq_dates)

        # Split cronológico
        n_seq = len(X)
        # Ajusta índices considerando que os primeiros sequence_length pontos já foram consumidos
        adj_train_end = int(n_seq * self.train_ratio)
        adj_val_end = int(n_seq * (self.train_ratio + self.val_ratio))

        split = TimeSeriesSplit(
            X_train=X[:adj_train_end],
            y_train=y[:adj_train_end],
            X_val=X[adj_train_end:adj_val_end],
            y_val=y[adj_train_end:adj_val_end],
            X_test=X[adj_val_end:],
            y_test=y[adj_val_end:],
            dates_train=seq_dates[:adj_train_end],
            dates_val=seq_dates[adj_train_end:adj_val_end],
            dates_test=seq_dates[adj_val_end:],
        )

        logger.info(
            "Sequências criadas — Train: %d | Val: %d | Test: %d | Shape: %s",
            len(split.X_train), len(split.X_val), len(split.X_test), X.shape[1:],
        )
        return split

    # ------------------------------------------------------------------
    # Convenience: executa pipeline completo
    # ------------------------------------------------------------------
    def run(
        self,
        artifacts_dir: Path | None = None,
        csv_path: Path | None = None,
        df_input: pd.DataFrame | None = None,
    ) -> TimeSeriesSplit:
        """Executa coleta → pré-processamento → sequências."""
        if df_input is not None:
            df = self.load_dataframe(df_input)
        else:
            df = self.fetch_data(csv_path=csv_path)
        df = self.preprocess(df)
        return self.build_sequences(df, artifacts_dir=artifacts_dir)

