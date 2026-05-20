# GBM (Geometric Brownian Motion) para simular preços quando yfinance não está disponível
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(
    symbol: str = "AAPL",
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    initial_price: float = 170.0,
    annual_drift: float = 0.15,
    annual_volatility: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Gera dados OHLCV sintéticos usando Geometric Brownian Motion.
    Retorna DataFrame com DatetimeIndex e colunas: Open, High, Low, Close, Volume.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)

    # GBM para preço de fechamento
    dt = 1 / 252
    daily_drift = (annual_drift - 0.5 * annual_volatility**2) * dt
    daily_vol = annual_volatility * np.sqrt(dt)
    log_returns = daily_drift + daily_vol * rng.standard_normal(n)
    log_returns[0] = 0.0
    close = initial_price * np.exp(np.cumsum(log_returns))

    # Derivar OHLV a partir do Close
    intraday_range = rng.uniform(0.005, 0.025, size=n)
    high = close * (1 + intraday_range * rng.uniform(0.3, 1.0, size=n))
    low = close * (1 - intraday_range * rng.uniform(0.3, 1.0, size=n))
    open_offset = rng.uniform(-0.01, 0.01, size=n)
    open_price = close * (1 + open_offset)

    # Volume correlacionado com volatilidade
    base_volume = 5e7
    volume = base_volume * (1 + 3 * np.abs(log_returns)) * rng.uniform(0.7, 1.3, size=n)
    volume = volume.astype(np.int64)

    df = pd.DataFrame(
        {"Open": open_price, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df
