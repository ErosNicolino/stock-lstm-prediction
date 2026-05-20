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
