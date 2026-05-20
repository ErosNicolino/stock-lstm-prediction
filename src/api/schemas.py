from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class OHLCVRow(BaseModel):
    date: date
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)

    @field_validator("high")
    @classmethod
    def high_gte_low(cls, v: float, info) -> float:
        low = info.data.get("low")
        if low is not None and v < low:
            raise ValueError("high deve ser >= low")
        return v


class PredictRequest(BaseModel):
    symbol: str = Field(default="AAPL", description="Ticker da ação (informativo)")
    data: list[OHLCVRow] = Field(
        description="Histórico OHLCV — mínimo de 81 registros (60 seq + 21 janela máx)"
    )

    @field_validator("data")
    @classmethod
    def min_rows(cls, v: list[OHLCVRow]) -> list[OHLCVRow]:
        if len(v) < 81:
            raise ValueError(
                f"São necessários ao menos 81 registros (recebidos: {len(v)}). "
                "Use o endpoint /predict/live/{symbol} para busca automática."
            )
        return v


class PredictLiveRequest(BaseModel):
    days_back: int = Field(default=120, ge=81, le=500, description="Dias históricos a buscar")


class PredictionResponse(BaseModel):
    symbol: str
    predicted_close: float = Field(description="Preço de fechamento previsto (USD)")
    prediction_for: str = Field(description="Data estimada da previsão (próximo dia útil)")
    last_close: float = Field(description="Último fechamento real usado como base")
    model_info: dict
    response_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    symbol: str
    sequence_length: int


class MetricsResponse(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_response_time_ms: float
    min_response_time_ms: Optional[float]
    max_response_time_ms: Optional[float]
