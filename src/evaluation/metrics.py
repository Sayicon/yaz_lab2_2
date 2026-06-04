"""Sınıflandırma metrikleri — tek arayüz, anomali pozitif sınıf (1).

scikit-learn referansıyla birebir; `zero_division=0` (hiç pozitif tahmin yoksa
precision NaN yerine 0). NaN'ler 0'a çekilir + uyarı (sağlamlık).
"""
from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def classification_metrics(
    y_true,
    y_pred,
    *,
    pos_label: int = 1,
    average: str = "binary",
    zero_division: int = 0,
) -> Dict[str, float]:
    """{accuracy, precision, recall, f1} döndürür (pozitif sınıf = anomali)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    kw = dict(pos_label=pos_label, average=average, zero_division=zero_division)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kw)),
        "recall": float(recall_score(y_true, y_pred, **kw)),
        "f1": float(f1_score(y_true, y_pred, **kw)),
    }
    for name, value in metrics.items():
        if not np.isfinite(value):
            warnings.warn(f"Metrik '{name}' NaN/Inf → 0'a çekildi.", RuntimeWarning)
            metrics[name] = 0.0
    return metrics
