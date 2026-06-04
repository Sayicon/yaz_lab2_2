"""Değerlendirme görselleri — confusion matrix, PR eğrisi, ROC eğrisi.

Anomali = pozitif sınıf (1). Sınıf dengesizliği olduğundan PR eğrisi ROC'tan daha
bilgilendirici (anomali oranı düşük); ikisi de üretilir. Tüm fonksiyonlar başsız
(Agg) backend ile çalışır; `save_path` verilirse PNG kaydeder.
Bkz. AGENTS.md FAZ 6 B (confusion/PR/ROC, results/figures).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def confusion_counts(y_true, y_pred) -> Dict[str, int]:
    """{tn, fp, fn, tp} (anomali = pozitif sınıf 1)."""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _finish(fig, save_path: Optional[Path], show: bool):
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion matrix",
                          save_path: Optional[Path] = None, show: bool = False) -> plt.Figure:
    """2×2 confusion matrix heatmap (normal/anomali)."""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["normal (0)", "anomali (1)"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _finish(fig, save_path, show)
    return fig


def plot_pr_curve(y_true, scores, title: str = "Precision-Recall",
                  save_path: Optional[Path] = None, show: bool = False) -> Dict:
    """PR eğrisi → {precision, recall, thresholds, average_precision, figure}."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    ap = float(average_precision_score(y_true, scores)) if y_true.max() > 0 else 0.0

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color="steelblue", lw=1.5, label=f"AP={ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(-0.02, 1.02)
    ax.set_title(title); ax.legend(loc="lower left")
    _finish(fig, save_path, show)
    return {"precision": precision, "recall": recall, "thresholds": thresholds,
            "average_precision": ap, "figure": fig}


def plot_roc_curve(y_true, scores, title: str = "ROC",
                   save_path: Optional[Path] = None, show: bool = False) -> Dict:
    """ROC eğrisi → {fpr, tpr, thresholds, auc, figure}."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    roc_auc = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=1.5, label=f"AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, linestyle="--")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(-0.02, 1.02)
    ax.set_title(title); ax.legend(loc="lower right")
    _finish(fig, save_path, show)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "auc": roc_auc, "figure": fig}
