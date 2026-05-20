from __future__ import annotations

import logging
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import DATA_DIR, MODEL_DIR, SYMBOL
from src.api.predictor import StockPredictor
from src.api.schemas import (
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

# Estado global (monitoramento em memória)
_state: dict[str, Any] = {
    "predictor": None,
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "response_times": deque(maxlen=1000),  # ring buffer — evita memory leak em produção
}


def _get_predictor() -> StockPredictor:
    if _state["predictor"] is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado. Tente novamente em instantes.")
    return _state["predictor"]


def _next_business_day() -> str:
    d = date.today() + timedelta(days=1)
    while d.weekday() >= 5:  # sáb=5, dom=6
        d += timedelta(days=1)
    return str(d)


# Lifespan: carrega modelo na inicialização
@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODEL_DIR / "lstm_best.pt"
    scaler_path = DATA_DIR / "scaler.joblib"
    meta_path = DATA_DIR / "feature_meta.joblib"

    if not model_path.exists():
        logger.error("Modelo não encontrado em %s. Execute run_stage2.py primeiro.", model_path)
    else:
        try:
            _state["predictor"] = StockPredictor(
                model_path=model_path,
                scaler_path=scaler_path,
                feature_meta_path=meta_path,
            )
            logger.info("Modelo carregado com sucesso.")
        except Exception as exc:
            logger.error("Falha ao carregar modelo: %s", exc)

    yield

    _state["predictor"] = None
    logger.info("API encerrada.")


# App
app = FastAPI(
    title="Stock Price Prediction API",
    description="API de previsão de preço de fechamento de ações usando LSTM.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Middleware de monitoramento
@app.middleware("http")
async def monitoring_middleware(request, call_next):
    start = time.perf_counter()
    _state["total_requests"] += 1
    try:
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        _state["response_times"].append(elapsed_ms)
        if response.status_code < 400:
            _state["successful_requests"] += 1
        else:
            _state["failed_requests"] += 1
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response
    except Exception:
        _state["failed_requests"] += 1
        raise


# Rotas
@app.get("/", tags=["Info"])
def root():
    return {
        "name": "Stock Price Prediction API",
        "version": "1.0.0",
        "model": "LSTM",
        "endpoints": {
            "health": "/health",
            "predict_custom": "POST /predict",
            "predict_live": "GET /predict/live/{symbol}",
            "metrics": "/metrics",
            "docs": "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    predictor = _state["predictor"]
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        symbol=SYMBOL,
        sequence_length=predictor.sequence_length if predictor else 0,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(body: PredictRequest):
    """
    Recebe histórico OHLCV (mínimo 81 registros) e retorna a previsão
    do próximo preço de fechamento.
    """
    predictor = _get_predictor()
    t0 = time.perf_counter()

    try:
        records = [
            {
                "date": str(row.date),
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "volume": row.volume,
            }
            for row in body.data
        ]
        predicted_close, last_close = predictor.predict_from_records(records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Erro na inferência: %s", exc)
        raise HTTPException(status_code=500, detail="Erro interno durante a previsão.")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return PredictionResponse(
        symbol=body.symbol,
        predicted_close=round(predicted_close, 4),
        prediction_for=_next_business_day(),
        last_close=round(last_close, 4),
        model_info=predictor.model_config,
        response_time_ms=round(elapsed_ms, 2),
    )


@app.get("/predict/live/{symbol}", response_model=PredictionResponse, tags=["Prediction"])
def predict_live(
    symbol: str,
    days_back: int = Query(default=120, ge=81, le=500, description="Dias históricos a buscar"),
):
    """
    Busca dados históricos do Yahoo Finance automaticamente e retorna previsão.
    """
    predictor = _get_predictor()
    t0 = time.perf_counter()

    try:
        predicted_close, last_close, _ = predictor.predict_live(symbol.upper(), days_back=days_back)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Erro ao buscar dados para %s: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=f"Erro ao processar símbolo '{symbol}'.")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return PredictionResponse(
        symbol=symbol.upper(),
        predicted_close=round(predicted_close, 4),
        prediction_for=_next_business_day(),
        last_close=round(last_close, 4),
        model_info=predictor.model_config,
        response_time_ms=round(elapsed_ms, 2),
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
def metrics():
    """Retorna métricas de desempenho e uso da API."""
    times = _state["response_times"]
    return MetricsResponse(
        total_requests=_state["total_requests"],
        successful_requests=_state["successful_requests"],
        failed_requests=_state["failed_requests"],
        avg_response_time_ms=round(sum(times) / len(times), 2) if times else 0.0,
        min_response_time_ms=round(min(times), 2) if times else None,
        max_response_time_ms=round(max(times), 2) if times else None,
    )
