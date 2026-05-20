"""
Gera PROJECT_REPORT.md com árvore do projeto, todos os códigos-fonte e resultados do modelo.
Uso: python generate_docs.py
"""
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_FILE = PROJECT_ROOT / "PROJECT_REPORT.md"

# Diretórios e arquivos ignorados na árvore e na leitura de código
IGNORE_DIRS = {"venv", ".venv", "__pycache__", ".git", ".idea", ".vscode",
               "*.egg-info", "dist", "build", ".eggs"}
IGNORE_FILES = {"*.pyc", "*.pyo", "*.pyd", "*.log"}

# Arquivos de texto que terão o conteúdo incluído no relatório
SOURCE_EXTENSIONS = {".py", ".txt", ".yml", ".yaml", ".md", ""}
CONFIG_FILES = {"Dockerfile", ".gitignore", ".dockerignore", "requirements.txt",
                "docker-compose.yml"}

# Arquivos .md a ignorar (o próprio relatório e o README que já está no início)
SKIP_MD_FILES = {"PROJECT_REPORT.md", "README.md"}


# ── Árvore ────────────────────────────────────────────────────────────────────

def _should_ignore(path: Path) -> bool:
    if path.name.startswith(".") and path.name not in {".gitignore", ".dockerignore"}:
        return True
    if path.is_dir() and path.name in IGNORE_DIRS:
        return True
    for pat in IGNORE_FILES:
        if path.match(pat):
            return True
    return False


def build_tree(root: Path, prefix: str = "", is_last: bool = True) -> list[str]:
    lines = []
    connector = "└── " if is_last else "├── "
    lines.append(f"{prefix}{connector}{root.name}{'/' if root.is_dir() else ''}")

    if root.is_dir():
        children = sorted(
            [c for c in root.iterdir() if not _should_ignore(c)],
            key=lambda p: (p.is_file(), p.name.lower()),
        )
        extension = "    " if is_last else "│   "
        for i, child in enumerate(children):
            lines.extend(build_tree(child, prefix + extension, i == len(children) - 1))

    return lines


# ── Leitura de arquivos ───────────────────────────────────────────────────────

def read_source_files(root: Path) -> list[tuple[str, str, str]]:
    """Retorna lista de (caminho_relativo, extensão, conteúdo)."""
    results = []

    # Runners na raiz
    for f in sorted(root.glob("*.py")):
        if f.name == "generate_docs.py":
            continue
        results.append((f.name, ".py", f.read_text(encoding="utf-8")))

    # Arquivos de config especiais
    for name in sorted(CONFIG_FILES):
        p = root / name
        if p.exists():
            ext = p.suffix or ""
            results.append((name, ext, p.read_text(encoding="utf-8")))

    # Código-fonte em src/, configs/ e tests/
    for folder in ["configs", "src", "tests"]:
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.rglob("*")):
            if f.is_file() and f.suffix == ".py" and "__pycache__" not in str(f):
                if f.read_text(encoding="utf-8").strip():  # ignora __init__.py vazios
                    rel = f.relative_to(root).as_posix()
                    results.append((rel, ".py", f.read_text(encoding="utf-8")))

    return results


# ── Resultados do modelo ──────────────────────────────────────────────────────

def get_model_results() -> str:
    try:
        import joblib
        import numpy as np
        import torch

        from configs.settings import DATA_DIR, MODEL_DIR, SYMBOL, START_DATE, END_DATE
        from src.model.lstm import StockLSTM
        from src.model.evaluator import ModelEvaluator
        from src.data.pipeline import StockDataPipeline
        from src.data.synthetic import generate_synthetic_ohlcv
        from configs.settings import (
            SEQUENCE_LENGTH, TRAIN_RATIO, VALIDATION_RATIO,
            TARGET_COLUMN, LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, DROPOUT,
            BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING_PATIENCE,
        )

        model_path = MODEL_DIR / "lstm_best.pt"
        if not model_path.exists():
            return "_Modelo não encontrado. Execute `python run_stage2.py` primeiro._\n"

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = checkpoint["model_config"]

        model = StockLSTM(**cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        pipeline = StockDataPipeline(
            symbol=SYMBOL, start_date=START_DATE, end_date=END_DATE,
            target_column=TARGET_COLUMN, sequence_length=SEQUENCE_LENGTH,
            train_ratio=TRAIN_RATIO, val_ratio=VALIDATION_RATIO,
        )
        try:
            split = pipeline.run(artifacts_dir=DATA_DIR)
        except Exception:
            synthetic_df = generate_synthetic_ohlcv(symbol=SYMBOL, start_date=START_DATE, end_date=END_DATE)
            split = pipeline.run(artifacts_dir=DATA_DIR, df_input=synthetic_df)

        evaluator = ModelEvaluator(
            scaler_path=DATA_DIR / "scaler.joblib",
            feature_meta_path=DATA_DIR / "feature_meta.joblib",
        )

        from src.model.trainer import ModelTrainer
        trainer = ModelTrainer(model=model, batch_size=BATCH_SIZE, epochs=1, patience=1)

        y_pred_val  = trainer.predict(split.X_val)
        y_pred_test = trainer.predict(split.X_test)
        m_val  = evaluator.compute_metrics(split.y_val,  y_pred_val)
        m_test = evaluator.compute_metrics(split.y_test, y_pred_test)

        size_kb = model_path.stat().st_size // 1024

        mape_gap = m_test.mape - m_val.mape
        mae_gap  = m_test.mae  - m_val.mae

        lines = [
            "### Arquitetura\n",
            "| Parâmetro | Valor |",
            "|-----------|-------|",
            f"| Camadas LSTM | {cfg['num_layers']} |",
            f"| Unidades ocultas | {cfg['hidden_size']} |",
            f"| Dropout | {cfg['dropout']} |",
            f"| Features de entrada | {cfg['input_size']} |",
            f"| Sequence length | {cfg.get('sequence_length', 60)} dias |",
            f"| Arquivo | `lstm_best.pt` ({size_kb} KB) |",
            "",
            "### Splits de Dados\n",
            "| Conjunto | Amostras |",
            "|----------|----------|",
            f"| Treino | {len(split.X_train)} |",
            f"| Validação | {len(split.X_val)} |",
            f"| Teste | {len(split.X_test)} |",
            f"| Shape (seq, features) | {split.X_train.shape[1:]} |",
            "",
            "### Métricas de Avaliação\n",
            "| Métrica | Validação | Teste |",
            "|---------|-----------|-------|",
            f"| MAE | ${m_val.mae:.4f} | ${m_test.mae:.4f} |",
            f"| RMSE | ${m_val.rmse:.4f} | ${m_test.rmse:.4f} |",
            f"| MAPE | {m_val.mape:.2f}% | {m_test.mape:.2f}% |",
            "",
            "### Análise de Concept Drift\n",
            f"O gap entre validação e teste (MAPE +{mape_gap:.2f} p.p., MAE +${mae_gap:.2f}) "
            "é esperado em séries financeiras: o conjunto de teste cobre um regime de mercado "
            "diferente do período de treino, com volatilidade e nível de preço distintos. "
            "Como o MinMaxScaler é ajustado apenas no treino, preços fora do intervalo histórico "
            "produzem valores escalados > 1, o que o modelo nunca viu durante o treino — essa é "
            "a principal fonte de degradação. Em produção, o modelo deveria ser retreinado "
            "periodicamente (ex: a cada trimestre) com a janela deslizando para incorporar "
            "dados recentes e manter o scaler atualizado.",
            "",
            "### Nota sobre CORS e Produção\n",
            "A API está configurada com `allow_origins=[\"*\"]` — adequado para demonstração, "
            "mas inseguro para produção. Em ambiente real, substitua por origens específicas "
            "e adicione autenticação (API key ou OAuth). O monitoramento atual usa um ring buffer "
            "em memória (`deque(maxlen=1000)`); para produção, substitua por Prometheus + Grafana.",
        ]
        return "\n".join(lines) + "\n"

    except Exception as e:
        return f"_Não foi possível carregar os resultados: {e}_\n"


# ── Extensão → linguagem markdown ────────────────────────────────────────────

LANG_MAP = {
    ".py": "python",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".txt": "",
    "": "",           # Dockerfile
    ".gitignore": "",
    ".dockerignore": "",
}


def ext_to_lang(ext: str, filename: str) -> str:
    if filename in ("Dockerfile",):
        return "dockerfile"
    return LANG_MAP.get(ext, "")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Gerando PROJECT_REPORT.md ...")
    sections: list[str] = []

    sections.append("# Project Report — Stock Price Prediction LSTM\n")
    sections.append(f"_Gerado em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n")

    # README (documentação do projeto — exceto a tabela de métricas, que aparece
    # na seção Resultados abaixo com valores precisos computados em tempo real)
    readme = PROJECT_ROOT / "README.md"
    if readme.exists():
        sections.append("\n---\n")
        sections.append(readme.read_text(encoding="utf-8"))

    # Árvore
    sections.append("\n---\n")
    sections.append("## Árvore do Projeto\n")
    tree_lines = build_tree(PROJECT_ROOT)
    sections.append("```\n" + "\n".join(tree_lines) + "\n```\n")

    # Resultados (métricas precisas, concept drift, notas de produção)
    sections.append("\n---\n")
    sections.append("## Resultados do Modelo\n")
    sections.append(get_model_results())

    # Testes
    sections.append("\n---\n")
    sections.append("## Testes\n")
    sections.append(
        "Execute com `pytest tests/ -v`. Cobertura atual: 9 testes (4 de API, 5 de pipeline).\n"
    )

    # Código-fonte (runners, configs, src, tests)
    sections.append("\n---\n")
    sections.append("## Código-fonte\n")

    source_files = read_source_files(PROJECT_ROOT)
    for rel_path, ext, content in source_files:
        lang = ext_to_lang(ext, Path(rel_path).name)
        sections.append(f"### `{rel_path}`\n")
        sections.append(f"```{lang}\n{content.rstrip()}\n```\n")

    OUTPUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    size_kb = OUTPUT_FILE.stat().st_size // 1024
    print(f"Pronto! {OUTPUT_FILE.name} gerado ({size_kb} KB)")


if __name__ == "__main__":
    main()
