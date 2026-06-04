"""Model arayüzü ve PyTorch dizisel sınıflandırıcılar için ortak taban.

`BaseModel`: tüm modellerin (DL + otomata) uyduğu strategy-pattern arayüzü
(fit/predict/predict_proba/save/load). `TorchSequenceClassifier`: LSTM/CNN/GRU
ortak tabanı — alt sınıflar yalnızca katmanları ve `forward`'ı tanımlar; eğitim
(dl_trainer.train'e delege), tahmin ve disk i/o burada ortaktır. Girdi şekli
(batch, seq_len, features). Bkz. docs/mimari-ilkeleri.md (OOP+SOLID, reproducibility).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dl_trainer import set_seed, train


class BaseModel(ABC):
    """Modellerin ortak arayüzü (LSTM/CNN/GRU ve otomata bunu sağlar)."""

    @abstractmethod
    def fit(self, *args, **kwargs):
        ...

    @abstractmethod
    def predict(self, X):
        ...

    @abstractmethod
    def predict_proba(self, X):
        ...

    @abstractmethod
    def save(self, path):
        ...

    @abstractmethod
    def load(self, path):
        ...


class TorchSequenceClassifier(nn.Module):
    """PyTorch dizisel sınıflandırıcılar için ortak taban (girdi: B×seq_len×features)."""

    def __init__(
        self,
        *,
        n_features: int,
        n_classes: int = 2,
        seq_len: int = 4,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        early_stopping_patience: int = 5,
        optimizer: str = "adamw",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if seed is not None:
            set_seed(seed)  # ağırlık init'i tekrarlanabilir olsun
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.seq_len = int(seq_len)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.early_stopping_patience = int(early_stopping_patience)
        self.optimizer = optimizer
        self.seed = seed

    def forward(self, x):  # alt sınıf doldurur
        raise NotImplementedError

    # --------------------------------------------------------- BaseModel arayüzü
    def fit(
        self,
        train_loader,
        val_loader=None,
        *,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        weight_decay: Optional[float] = None,
        patience: Optional[int] = None,
        device: str = "cpu",
        seed: Optional[int] = None,
        class_weight=None,
    ) -> dict:
        """Ortak training loop'a (dl_trainer.train) delege eder, history döndürür."""
        return train(
            self,
            train_loader,
            val_loader,
            epochs=self.epochs if epochs is None else epochs,
            learning_rate=self.learning_rate if learning_rate is None else learning_rate,
            weight_decay=self.weight_decay if weight_decay is None else weight_decay,
            patience=self.early_stopping_patience if patience is None else patience,
            device=device,
            seed=self.seed if seed is None else seed,
            optimizer=self.optimizer,
            class_weight=class_weight,
        )

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        logits = self.forward(x)
        return F.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path) -> None:
        torch.save(self.state_dict(), str(path))

    def load(self, path) -> "TorchSequenceClassifier":
        device = next(self.parameters()).device
        self.load_state_dict(torch.load(str(path), map_location=device, weights_only=True))
        return self


# DL modelleri BaseModel arayüzünü (sanal) sağlar → isinstance(model, BaseModel) True.
BaseModel.register(TorchSequenceClassifier)
