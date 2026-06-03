"""2 katmanlı LSTM + linear head (FAZ 3).

Girdi (batch, seq_len, features) → LSTM → son zaman adımı → dropout → linear →
(batch, n_classes). Hyperparam'lar config/model/lstm.yaml'dan (hard-coded yasak).
"""
from __future__ import annotations

from typing import Mapping, Optional

import torch.nn as nn

from .base import TorchSequenceClassifier


class LSTMClassifier(TorchSequenceClassifier):
    def __init__(
        self,
        *,
        n_features: int,
        n_classes: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        seq_len: int = 4,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        early_stopping_patience: int = 5,
        optimizer: str = "adamw",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            n_features=n_features, n_classes=n_classes, seq_len=seq_len,
            learning_rate=learning_rate, weight_decay=weight_decay, epochs=epochs,
            early_stopping_patience=early_stopping_patience, optimizer=optimizer, seed=seed,
        )
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        # PyTorch: dropout yalnızca num_layers>1 için anlamlı (aksi halde uyarı verir).
        lstm_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=self.bidirectional,
        )
        head_in = self.hidden_size * (2 if self.bidirectional else 1)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(head_in, self.n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)        # (B, seq_len, hidden*dir)
        last = out[:, -1, :]         # son zaman adımı
        return self.head(self.dropout(last))

    @classmethod
    def from_config(cls, cfg: Mapping, *, n_features: int, n_classes: int = 2,
                    seed: Optional[int] = None) -> "LSTMClassifier":
        return cls(
            n_features=n_features, n_classes=n_classes,
            hidden_size=cfg.get("hidden_size", 64),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.2),
            bidirectional=cfg.get("bidirectional", False),
            seq_len=cfg.get("seq_len", 4),
            learning_rate=cfg.get("learning_rate", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-4),
            epochs=cfg.get("epochs", 50),
            early_stopping_patience=cfg.get("early_stopping_patience", 5),
            optimizer=cfg.get("optimizer", "adamw"),
            seed=seed,
        )
