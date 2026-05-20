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
