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
