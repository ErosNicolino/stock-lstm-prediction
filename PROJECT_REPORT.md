# Project Report — Stock Price Prediction LSTM

_Gerado em 2026-05-19 21:53:24_


---

# Stock Price Prediction com LSTM

Modelo de redes neurais LSTM treinado para prever o preço de fechamento de ações, com API REST para consumo em produção.

Desenvolvido como Tech Challenge da Fase 4 — Pós Tech FIAP (Machine Learning Engineering).

---

## Como funciona

Os dados históricos da AAPL (2018–2024) são coletados via yfinance e passam por um pré-processamento que gera features técnicas: médias móveis (SMA 7 e 21, EMA 14), retorno diário e volatilidade de 21 dias. A normalização é feita com MinMaxScaler ajustado apenas no treino, e as sequências de 60 dias são usadas como entrada para a LSTM.

O modelo tem duas camadas LSTM com 128 unidades cada, dropout de 0.2 e uma camada linear na saída. O treino usa Adam com early stopping e ReduceLROnPlateau.

---

## Estrutura

```
├── configs/settings.py       # todos os hiperparâmetros em um lugar só
├── src/
│   ├── data/
│   │   ├── pipeline.py       # coleta, features, normalização, sequências
│   │   └── synthetic.py      # dados sintéticos via GBM (fallback para testes)
│   ├── model/
│   │   ├── lstm.py           # arquitetura PyTorch
│   │   ├── trainer.py        # treino, early stopping, checkpoint
│   │   └── evaluator.py      # métricas e gráficos
│   └── api/
│       ├── app.py            # rotas FastAPI
│       ├── predictor.py      # carrega o modelo e faz inferência
│       └── schemas.py        # validação Pydantic
├── artifacts/
│   ├── data/                 # scaler.joblib, feature_meta.joblib
│   └── models/               # lstm_best.pt, plots/
├── run_stage1.py             # pipeline de dados
├── run_stage2.py             # treino e avaliação
├── run_api.py                # sobe a API
├── Dockerfile
└── docker-compose.yml
```

---

## Rodando localmente

Python 3.12 e pip são os únicos pré-requisitos.

```bash
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1
# Linux / Mac
source venv/bin/activate

pip install -r requirements.txt
```

Depois rode em sequência:

```bash
python run_stage1.py   # baixa e processa os dados
python run_stage2.py   # treina o modelo (leva alguns minutos na CPU)
python run_api.py      # sobe a API em http://127.0.0.1:8000
```

O Swagger fica em `http://127.0.0.1:8000/docs`.

---

## Docker

O modelo precisa estar treinado antes do build (`run_stage2.py`), pois o arquivo `lstm_best.pt` é copiado para dentro da imagem.

```bash
docker compose up --build
```

A API sobe em `http://localhost:8000`. Para rodar em background: `docker compose up -d`.

---

## API

| Método | Rota | Descrição |
|--------|------|-----------|
| GET | `/health` | status do serviço |
| POST | `/predict` | previsão a partir de OHLCV enviado no body |
| GET | `/predict/live/{symbol}` | busca dados do Yahoo Finance e retorna previsão |
| GET | `/metrics` | total de requests, latência média/min/max |
| GET | `/docs` | Swagger UI |

**Previsão ao vivo** (jeito mais fácil de testar):

```bash
curl http://127.0.0.1:8000/predict/live/AAPL
```

```json
{
  "symbol": "AAPL",
  "predicted_close": 273.12,
  "prediction_for": "2026-05-20",
  "last_close": 297.84,
  "model_info": {
    "input_size": 10,
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2
  },
  "response_time_ms": 3938.61
}
```

O tempo de resposta do endpoint `/live` inclui o download dos dados via yfinance. A inferência em si é praticamente instantânea.

**Previsão com dados próprios** — envie pelo menos 81 registros OHLCV (60 de sequência + 21 de janela máxima para as features):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"symbol": "AAPL", "data": [...]}'
```

---

## Configurações

Tudo fica em `configs/settings.py`. Para treinar com outro ativo é só mudar `SYMBOL` e `START_DATE`/`END_DATE`.

| Parâmetro | Padrão | |
|-----------|--------|-|
| `SYMBOL` | `AAPL` | ticker do ativo |
| `START_DATE` | `2018-01-01` | início do histórico |
| `END_DATE` | `2024-12-31` | fim do histórico |
| `SEQUENCE_LENGTH` | `60` | dias de lookback |
| `LSTM_HIDDEN_SIZE` | `128` | unidades por camada |
| `LSTM_NUM_LAYERS` | `2` | camadas LSTM |
| `DROPOUT` | `0.2` | dropout |
| `EPOCHS` | `100` | épocas máximas |
| `EARLY_STOPPING_PATIENCE` | `10` | paciência do early stopping |

---

## Stack

PyTorch · FastAPI · yfinance · scikit-learn · Docker


---

## Árvore do Projeto

```
└── stock-lstm-stage1/
    ├── artifacts/
    │   ├── data/
    │   │   ├── feature_meta.joblib
    │   │   └── scaler.joblib
    │   └── models/
    │       ├── plots/
    │       │   ├── loss_curve.png
    │       │   └── test_predictions.png
    │       └── lstm_best.pt
    ├── configs/
    │   ├── __init__.py
    │   └── settings.py
    ├── src/
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── app.py
    │   │   ├── predictor.py
    │   │   └── schemas.py
    │   ├── data/
    │   │   ├── __init__.py
    │   │   ├── pipeline.py
    │   │   └── synthetic.py
    │   ├── model/
    │   │   ├── __init__.py
    │   │   ├── evaluator.py
    │   │   ├── lstm.py
    │   │   └── trainer.py
    │   ├── monitoring/
    │   │   └── __init__.py
    │   └── __init__.py
    ├── tests/
    │   ├── __init__.py
    │   ├── test_api.py
    │   └── test_pipeline.py
    ├── .dockerignore
    ├── .gitignore
    ├── docker-compose.yml
    ├── Dockerfile
    ├── generate_docs.py
    ├── PROJECT_REPORT.md
    ├── README.md
    ├── requirements.txt
    ├── run_api.py
    ├── run_stage1.py
    └── run_stage2.py
```


---

## Resultados do Modelo

### Arquitetura

| Parâmetro | Valor |
|-----------|-------|
| Camadas LSTM | 2 |
| Unidades ocultas | 128 |
| Dropout | 0.2 |
| Features de entrada | 10 |
| Sequence length | 60 dias |
| Arquivo | `lstm_best.pt` (800 KB) |

### Splits de Dados

| Conjunto | Amostras |
|----------|----------|
| Treino | 1343 |
| Validação | 168 |
| Teste | 168 |
| Shape (seq, features) | (60, 10) |

### Métricas de Avaliação

| Métrica | Validação | Teste |
|---------|-----------|-------|
| MAE | $2.1966 | $6.4863 |
| RMSE | $2.7600 | $7.4516 |
| MAPE | 1.23% | 2.90% |

### Análise de Concept Drift

O gap entre validação e teste (MAPE +1.67 p.p., MAE +$4.29) é esperado em séries financeiras: o conjunto de teste cobre um regime de mercado diferente do período de treino, com volatilidade e nível de preço distintos. Como o MinMaxScaler é ajustado apenas no treino, preços fora do intervalo histórico produzem valores escalados > 1, o que o modelo nunca viu durante o treino — essa é a principal fonte de degradação. Em produção, o modelo deveria ser retreinado periodicamente (ex: a cada trimestre) com a janela deslizando para incorporar dados recentes e manter o scaler atualizado.

### Nota sobre CORS e Produção

A API está configurada com `allow_origins=["*"]` — adequado para demonstração, mas inseguro para produção. Em ambiente real, substitua por origens específicas e adicione autenticação (API key ou OAuth). O monitoramento atual usa um ring buffer em memória (`deque(maxlen=1000)`); para produção, substitua por Prometheus + Grafana.


---

## Testes

Execute com `pytest tests/ -v`. Cobertura atual: 9 testes (4 de API, 5 de pipeline).


---

## Código-fonte

### `run_api.py`

```python
import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "lstm_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock LSTM Prediction API")
    parser.add_argument("--host", default="127.0.0.1", help="Host (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Porta (padrão: 8000)")
    parser.add_argument("--reload", action="store_true", help="Hot-reload (dev mode)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(f"ERRO: Modelo não encontrado em {MODEL_PATH}")
        print("Execute primeiro: python run_stage2.py")
        sys.exit(1)

    import uvicorn

    print(f"\n{'='*55}")
    print("  Stock Price Prediction API")
    print(f"  URL:  http://{args.host}:{args.port}")
    print(f"  Docs: http://{args.host}:{args.port}/docs")
    print(f"{'='*55}\n")

    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
```

### `run_stage1.py`

```python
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
```

### `run_stage2.py`

```python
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
```

### `.dockerignore`

```
venv/
__pycache__/
*.pyc
*.pyo
*.pyd
.git/
.vscode/
*.egg-info/
dist/
build/
.env
*.log
tests/
artifacts/models/plots/
```

### `.gitignore`

```
# ambiente virtual
venv/
.venv/
env/

# python
__pycache__/
*.pyc
*.pyo
*.pyd
*.pdb
*.egg-info/
dist/
build/
.eggs/

# jupyter
.ipynb_checkpoints/
*.ipynb

# variáveis de ambiente
.env
.env.*

# IDE
.vscode/
.idea/
*.code-workspace

# sistema
.DS_Store
Thumbs.db

# plots gerados (binários grandes, regenerados pelo run_stage2.py)
artifacts/models/plots/

# logs
*.log
```

### `Dockerfile`

```dockerfile
FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim AS runtime

WORKDIR /app

COPY --from=builder /install /usr/local

COPY configs/   configs/
COPY src/       src/
COPY run_api.py .

COPY artifacts/ artifacts/

RUN useradd -m appuser
USER appuser

EXPOSE 8000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000"]
```

### `docker-compose.yml`

```yaml
services:
  api:
    build:
      context: .
      dockerfile: Dockerfile
      target: runtime
    image: stock-lstm-api:latest
    container_name: stock-lstm-api
    ports:
      - "8000:8000"
    environment:
      - PYTHONUNBUFFERED=1
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c",
             "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 15s
```

### `requirements.txt`

```
torch==2.12.0
fastapi==0.136.1
uvicorn[standard]==0.47.0
pydantic==2.13.4
joblib==1.5.3
scikit-learn==1.8.0
yfinance==1.3.0
pandas==3.0.3
numpy>=1.26.0
matplotlib==3.10.9
```

### `configs/settings.py`

```python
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
```

### `src/api/app.py`

```python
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
```

### `src/api/predictor.py`

```python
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
```

### `src/api/schemas.py`

```python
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
```

### `src/data/pipeline.py`

```python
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
```

### `src/data/synthetic.py`

```python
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
```

### `src/model/evaluator.py`

```python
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
```

### `src/model/lstm.py`

```python
# input: (batch, seq_len, n_features)  →  output: (batch,)
from __future__ import annotations

import torch
import torch.nn as nn


class StockLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])   # último passo temporal
        return self.fc(out).squeeze(-1)     # (batch,)
```

### `src/model/trainer.py`

```python
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model.lstm import StockLSTM

logger = logging.getLogger(__name__)


@dataclass
class TrainHistory:
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-5) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._counter = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self._counter = 0
            return False
        self._counter += 1
        return self._counter >= self.patience


class ModelTrainer:
    def __init__(
        self,
        model: StockLSTM,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int = 10,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5
        )
        self.early_stopping = EarlyStopping(patience=patience)

    # ------------------------------------------------------------------
    def _make_loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=shuffle)

    # ------------------------------------------------------------------
    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total_loss = 0.0
        with torch.set_grad_enabled(train):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                total_loss += loss.item() * len(X_batch)
        return total_loss / len(loader.dataset)

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_dir: Path | None = None,
        sequence_length: int | None = None,
    ) -> TrainHistory:
        train_loader = self._make_loader(X_train, y_train, shuffle=True)
        val_loader = self._make_loader(X_val, y_val, shuffle=False)

        history = TrainHistory()
        best_state: dict | None = None

        logger.info("Treinando na device: %s", self.device)
        logger.info("Amostras — treino: %d | val: %d", len(X_train), len(X_val))

        for epoch in range(1, self.epochs + 1):
            train_loss = self._run_epoch(train_loader, train=True)
            val_loss = self._run_epoch(val_loader, train=False)
            self.scheduler.step(val_loss)

            history.train_losses.append(train_loss)
            history.val_losses.append(val_loss)

            if val_loss < history.best_val_loss:
                history.best_val_loss = val_loss
                history.best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if epoch % 10 == 0 or epoch == 1:
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    "Epoch %3d/%d | train_loss=%.6f | val_loss=%.6f | lr=%.2e",
                    epoch, self.epochs, train_loss, val_loss, lr,
                )

            if self.early_stopping(val_loss):
                logger.info("Early stopping na epoch %d (melhor: %d)", epoch, history.best_epoch)
                break

        # Restaura melhor estado
        if best_state:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        # Salva checkpoint
        if model_dir:
            self.save(model_dir, sequence_length=sequence_length)

        logger.info(
            "Treino concluído — melhor epoch: %d | melhor val_loss: %.6f",
            history.best_epoch, history.best_val_loss,
        )
        return history

    # ------------------------------------------------------------------
    def save(self, model_dir: Path, sequence_length: int | None = None) -> Path:
        from configs.settings import SEQUENCE_LENGTH
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / "lstm_best.pt"
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config": {
                    "input_size": self.model.lstm.input_size,
                    "hidden_size": self.model.hidden_size,
                    "num_layers": self.model.num_layers,
                    "dropout": self.model.dropout.p,
                    "sequence_length": sequence_length if sequence_length is not None else SEQUENCE_LENGTH,
                },
            },
            path,
        )
        logger.info("Modelo salvo em %s", path)
        return path

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = DataLoader(
            TensorDataset(torch.tensor(X, dtype=torch.float32)),
            batch_size=self.batch_size,
            shuffle=False,
        )
        preds = []
        with torch.no_grad():
            for (X_batch,) in loader:
                preds.append(self.model(X_batch.to(self.device)).cpu().numpy())
        return np.concatenate(preds)
```

### `tests/test_api.py`

```python
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient


@pytest.fixture
def client():
    mock_predictor = MagicMock()
    mock_predictor.sequence_length = 60
    mock_predictor.model_config = {"input_size": 10, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}

    with patch("src.api.app._state", {
        "predictor": mock_predictor,
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "response_times": [],
    }):
        from src.api.app import app
        yield TestClient(app)


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["model_loaded"] is True
    assert data["status"] == "ok"
    assert data["sequence_length"] == 60


def test_root_returns_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "total_requests" in data
    assert "avg_response_time_ms" in data


def test_predict_rejects_too_few_rows(client):
    payload = {
        "symbol": "AAPL",
        "data": [
            {"date": "2024-01-01", "open": 150.0, "high": 151.0, "low": 149.0, "close": 150.5, "volume": 1000000}
        ],
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
```

### `tests/test_pipeline.py`

```python
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import StockDataPipeline
from src.data.synthetic import generate_synthetic_ohlcv


@pytest.fixture
def split():
    pipeline = StockDataPipeline(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2023-12-31",
        sequence_length=60,
        train_ratio=0.8,
        val_ratio=0.1,
    )
    df = generate_synthetic_ohlcv(start_date="2020-01-01", end_date="2023-12-31")
    return pipeline.run(df_input=df)


def test_split_shapes_consistent(split):
    assert split.X_train.shape[1] == 60
    assert split.X_train.shape[2] == split.X_val.shape[2] == split.X_test.shape[2]


def test_train_larger_than_val(split):
    assert len(split.X_train) > len(split.X_val)


def test_no_none_splits(split):
    for arr in [split.X_train, split.y_train, split.X_val, split.y_val, split.X_test, split.y_test]:
        assert arr is not None


def test_values_normalized(split):
    # scaler é fit só no treino; val/test podem ter valores fora de [0,1] por design
    # só garantimos que o treino não tem NaN e está em escala razoável
    assert not np.isnan(split.X_train).any()
    assert split.X_train.min() > -10
    assert split.X_train.max() < 10


def test_dates_chronological(split):
    if len(split.dates_train) > 1:
        assert split.dates_train[0] < split.dates_train[-1]
    assert split.dates_train[-1] < split.dates_val[0]
    assert split.dates_val[-1] < split.dates_test[0]
```
