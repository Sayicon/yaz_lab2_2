"""FAZ 5 — Metrik testleri.

Accuracy/Precision/Recall/F1 scikit-learn referansıyla eşleşmeli; pozitif sınıf
anomali (1). `zero_division=0` → hiç pozitif tahmin yoksa precision NaN değil 0.
"""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.evaluation.metrics import classification_metrics


def test_metrics_match_sklearn_reference():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_pred = rng.integers(0, 2, size=200)
    m = classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert m["precision"] == pytest.approx(precision_score(y_true, y_pred, zero_division=0))
    assert m["recall"] == pytest.approx(recall_score(y_true, y_pred, zero_division=0))
    assert m["f1"] == pytest.approx(f1_score(y_true, y_pred, zero_division=0))


def test_zero_division_returns_zero_not_nan():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 0, 0, 0])  # hiç pozitif tahmin yok
    m = classification_metrics(y_true, y_pred)
    assert m["precision"] == 0.0
    assert not np.isnan(np.array(list(m.values()))).any()


def test_perfect_prediction_all_ones():
    y_true = np.array([0, 1, 1, 0, 1])
    m = classification_metrics(y_true, y_true)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
