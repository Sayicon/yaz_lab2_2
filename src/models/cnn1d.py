"""1D-CNN: Conv1D + BatchNorm + ReLU + MaxPool blokları + linear head (FAZ 3).

Girdi (batch, seq_len, features) → (batch, features, seq_len) → conv blokları →
global max pool → dropout → linear → (batch, n_classes). MaxPool `ceil_mode=True`
ile küçük seq_len'de uzunluğu 0'a düşürmez. Hyperparam'lar config'ten.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch.nn as nn

from .base import TorchSequenceClassifier


class CNN1DClassifier(TorchSequenceClassifier):
    def __init__(
        self,
        *,
        n_features: int,
        n_classes: int = 2,
        channels: Sequence[int] = (32, 64),
        kernel_size: int = 3,
        pool_size: int = 2,
        dropout: float = 0.2,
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
        chans = list(channels)
        kernel_size = int(kernel_size)
        pool_size = int(pool_size)
        pad = kernel_size // 2

        blocks = []
        in_c = self.n_features
        for out_c in chans:
            blocks += [
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, padding=pad),
                nn.BatchNorm1d(out_c),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=pool_size, ceil_mode=True),
            ]
            in_c = out_c
        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveMaxPool1d(1)  # seq_len'den bağımsız sabit vektör
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(chans[-1], self.n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)            # (B, seq_len, features) → (B, features, seq_len)
        h = self.features(x)            # (B, C, L')
        h = self.global_pool(h).squeeze(-1)  # (B, C)
        return self.head(self.dropout(h))

    @classmethod
    def from_config(cls, cfg: Mapping, *, n_features: int, n_classes: int = 2,
                    seed: Optional[int] = None) -> "CNN1DClassifier":
        return cls(
            n_features=n_features, n_classes=n_classes,
            channels=cfg.get("channels", (32, 64)),
            kernel_size=cfg.get("kernel_size", 3),
            pool_size=cfg.get("pool_size", 2),
            dropout=cfg.get("dropout", 0.2),
            seq_len=cfg.get("seq_len", 4),
            learning_rate=cfg.get("learning_rate", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-4),
            epochs=cfg.get("epochs", 50),
            early_stopping_patience=cfg.get("early_stopping_patience", 5),
            optimizer=cfg.get("optimizer", "adamw"),
            seed=seed,
        )
