"""Ortak training loop ve yardımcıları (FAZ 3).

`set_seed`: reproducibility (random/numpy/torch + cudnn deterministic flag'leri).
`train`: epoch döngüsü — AdamW, **NaN/Inf guard** (loss sonlu değilse raise),
early stopping (patience), ve **checkpoint** (en iyi val loss state'ini bellekte
tutup sonunda geri yükler). Bkz. docs/mimari-ilkeleri.md (reproducibility).
"""
from __future__ import annotations

import copy
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    """Tüm RNG'leri sabitler + cudnn'i deterministik yapar (bkz. mimari-ilkeleri)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """'auto' → CUDA varsa cuda, yoksa cpu. Aksi halde verilen aygıt."""
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def balanced_class_weight(y, n_classes: int = 2) -> np.ndarray:
    """sklearn 'balanced' formülü: w_c = n / (n_classes × count_c).

    Dengesiz veride (ör. BATADAL %5 anomali) azınlık sınıfa daha çok ağırlık verir,
    böylece CrossEntropy modeli "hep çoğunluk" diyerek çökmez. count=0 → 1'e çekilir.
    """
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    return len(y) / (n_classes * counts)


def arrays_to_loader(X, y, batch_size: int = 64, shuffle: bool = False,
                     seed: Optional[int] = None) -> DataLoader:
    """(X, y) dizilerinden DataLoader. Shuffle deterministik (seed'li generator)."""
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _make_optimizer(model, name: str, lr: float, weight_decay: float):
    name = (name or "adamw").lower()
    params = model.parameters()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Bilinmeyen optimizer: {name!r} (adamw/adam/sgd).")


def _run_epoch(model, loader, criterion, optimizer, device, train_mode: bool) -> float:
    model.train(train_mode)
    total_loss, total_n = 0.0, 0
    with torch.set_grad_enabled(train_mode):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise ValueError(
                    "Eğitim durduruldu: loss NaN/Inf (sonlu değil). "
                    "Girdi verisini veya öğrenme oranını kontrol edin."
                )
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_n += bs
    return total_loss / max(total_n, 1)


def train(
    model,
    train_loader,
    val_loader=None,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float = 0.0,
    patience: Optional[int] = None,
    device: str = "cpu",
    seed: Optional[int] = None,
    optimizer: str = "adamw",
    class_weight=None,
) -> dict:
    """Modeli eğitir, {'train_loss': [...], 'val_loss': [...]} history döndürür.

    val_loader verilirse: en iyi val loss state'i saklanır (checkpoint) ve eğitim
    sonunda geri yüklenir; patience verilmişse early stopping uygulanır.
    `class_weight` verilirse (sınıf başına ağırlık) CrossEntropy dengelenir (dengesiz veri).
    """
    if seed is not None:
        set_seed(seed)
    dev = resolve_device(device)
    model.to(dev)
    weight_tensor = (
        torch.as_tensor(np.asarray(class_weight), dtype=torch.float32, device=dev)
        if class_weight is not None else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    opt = _make_optimizer(model, optimizer, learning_rate, weight_decay)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    no_improve = 0

    for _epoch in range(int(epochs)):
        train_loss = _run_epoch(model, train_loader, criterion, opt, dev, train_mode=True)
        history["train_loss"].append(train_loss)

        if val_loader is not None:
            val_loss = _run_epoch(model, val_loader, criterion, opt, dev, train_mode=False)
            history["val_loss"].append(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if patience is not None and no_improve >= patience:
                    break  # early stopping

    if best_state is not None:
        model.load_state_dict(best_state)  # en iyi val checkpoint'ini geri yükle
    return history
